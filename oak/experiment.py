"""The experiment driver: one (method, task, backbone, seed) run.

The whole pipeline in order:

    1. draw the few-shot finetuning subset and the evaluation subset
    2. load the backbone; snapshot theta_0 and split trainable / frozen
    3. record f_0, the model's predictions before any adaptation
    4. estimate the preconditioner (only if the kernel asks for it)
    5. build the transform T for the requested kernel
    6. build K(train, train) and K(eval, train)
    7. kernel-ridge-regress and score

Steps 1-3, 6 and 7 are identical for every method.  Steps 4-5 are the only
place the choice of optimizer enters.
"""

from __future__ import annotations

import gc
import random
from dataclasses import dataclass

import numpy as np
import torch

from oak import data as data_mod
from oak import jacobian, models, regression
from oak.kernels import KernelContext, get_kernel
from oak.preconditioner import estimate_moments

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def set_seed(seed: int) -> None:
    """Seed every source of randomness that affects a run.

    This matters more than usual here: the seed picks the n finetuning
    examples, and at n=8 that choice dominates the variance you see across
    seeds.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class RunResult:
    accuracy: float
    num_trainable: int


def run_single_seed(args, seed: int) -> RunResult:
    """Run one seed end to end and return its evaluation accuracy."""
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[args.amp_dtype]
    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)

    spec = get_kernel(args.method)

    # Tokenize first: the label count comes from the dataset and decides the
    # shape of the classification head, so the model is loaded afterwards.
    print("Loading tokenizer...")
    tokenizer = models.load_tokenizer(args.model_name)

    print(f"Loading GLUE/{args.task_name}...")
    train_split, eval_split, num_labels, collator = data_mod.get_data(args.task_name, tokenizer)
    train_loader, _, train_subset, eval_subset = data_mod.build_subsets(
        train_split, eval_split, args, collator, num_labels
    )

    # The classification head is randomly initialized, so the RNG state here
    # is part of the experiment. See models.align_head_init_rng.
    if args.head_init == "paper":
        models.align_head_init_rng(args.model_name, tokenizer)
    else:
        set_seed(seed)

    print(f"Loading {args.model_name} with {num_labels} labels...")
    model = models.load_model(args.model_name, num_labels, device, tokenizer)
    model.eval()

    trainable, frozen = models.split_parameters(model, args.model_name)
    all_params = {**frozen, **trainable}
    num_trainable = sum(p.numel() for p in trainable.values())
    print(f"Jacobian is taken over {num_trainable:,} parameters.")

    y_train = torch.tensor([train_subset[i]["labels"] for i in range(len(train_subset))])
    y_eval = torch.tensor([eval_subset[i]["labels"] for i in range(len(eval_subset))])

    print("Computing f_0...")
    f0_train = jacobian.initial_predictions(
        model, all_params, train_subset, collator, device, dtype, use_autocast, args.batch_size
    )
    f0_eval = jacobian.initial_predictions(
        model, all_params, eval_subset, collator, device, dtype, use_autocast, args.batch_size
    )

    ctx = KernelContext(
        num_labels=num_labels,
        param_info=[(name, tuple(p.shape), p.numel()) for name, p in trainable.items()],
        theta0=trainable,
    )

    if spec.needs_moments:
        moments = estimate_moments(
            model,
            trainable,
            frozen,
            train_loader,
            device,
            dtype,
            use_autocast,
            keep_per_param=spec.per_param_moments,
        )
        ctx.m_flat, ctx.v_flat, ctx.m_per_param = moments.as_tuple()

    print(f"Building kernel: {spec.name} — {spec.summary}")
    transform = spec.build(ctx, args)

    kernel_kwargs = dict(
        model=model,
        trainable_params=trainable,
        frozen_params=frozen,
        data_collator=collator,
        device=device,
        dtype=dtype,
        use_autocast=use_autocast,
        chunk_size=args.kernel_chunk_size,
        transform_right=transform,
    )
    K_train_train = jacobian.compute_kernel(
        dataset_left=train_subset, dataset_right=train_subset, **kernel_kwargs
    )
    K_eval_train = jacobian.compute_kernel(
        dataset_left=eval_subset, dataset_right=train_subset, **kernel_kwargs
    )

    # Release the preconditioner state before the regression. Clearing the
    # context alone is not enough: the transform closes over the tiled
    # moments, and both the kwargs dict and `moments` still reference them.
    ctx.m_flat = ctx.v_flat = ctx.m_per_param = None
    moments = None
    kernel_kwargs.clear()
    del transform

    predictions = regression.kernel_regression(
        K_eval_train, K_train_train, f0_eval, f0_train, y_train, device, dtype, use_autocast
    )
    acc = regression.accuracy(predictions, y_eval)
    print(f"Kernel regression accuracy: {acc:.4f}")

    del K_train_train, K_eval_train, f0_train, f0_eval, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return RunResult(accuracy=acc, num_trainable=num_trainable)


def run(args) -> float:
    """Run every seed and report mean +/- std, the format used in the tables."""
    accuracies = []
    for i, seed in enumerate(args.seed, start=1):
        print(f"\n--- Run {i}/{len(args.seed)}: {args.method} on {args.task_name}, seed {seed} ---")
        accuracies.append(run_single_seed(args, seed).accuracy)

    mean, std = float(np.mean(accuracies)), float(np.std(accuracies))

    print("\n" + "=" * 52)
    print(" " * 19 + "FINAL RESULTS")
    print("=" * 52)
    print(f"Model          : {args.model_name}")
    print(f"Dataset        : GLUE/{args.task_name.upper()}")
    print(f"Method         : {args.method}")
    print(f"Train set size : {args.train_set_size}")
    print(f"Runs (seeds)   : {len(args.seed)}  {args.seed}")
    print("-" * 52)
    print(f"Accuracy       : {mean:.4f} ± {std:.4f}   ({mean * 100:.2f} ± {std * 100:.2f})")
    print("=" * 52)
    # Stable, greppable line for scripts that harvest many runs into a table.
    print(f"FINAL_ACCURACY {mean:.4f} {std:.4f}")

    return mean
