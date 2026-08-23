"""Per-sample Jacobians and the kernel matrix.

This module is deliberately optimizer-agnostic: it knows how to get the
Jacobian of the model output with respect to the trainable parameters, and
how to contract two sets of them into a kernel matrix.  *Which* transform
is applied on the way is decided in ``oak.kernels``.

    K[i, j] = < J(a_i) , T( J(b_j) ) >        a in `dataset_left`
                                              b in `dataset_right`

Only one side is transformed, and that asymmetry is the substance of the
method: one side carries the original gradient features, the other carries
the direction the optimizer would actually move in, and their inner product
is what predicts the change in the model's output (Section 3.3 of the
paper).

Which side gets the transform
-----------------------------
By convention the transform is applied to the **right-hand (column)**
argument.  Both kernels the runner builds — ``K(train, train)`` and
``K(eval, train)`` — pass the training set on the right, so the
preconditioned Jacobians are consistently the support-set ones and the
kernel reads as ``K(query, support)``.  Applying the transform to one side
only is what makes the kernel optimizer-aware; which side carries it is a
convention, and what matters is that the two matrices agree.  Swapping the
sides defines a different kernel and changes the results.

Memory
------
Explicit per-sample Jacobians are large — ``num_labels * D`` floats per
sample, where ``D`` is the trainable parameter count.  Both loops are
therefore chunked, and each finished block is moved to CPU before the next
one is built.  ``--kernel_chunk_size`` is the knob to turn if you hit OOM;
it changes peak memory only, never the result.
"""

from __future__ import annotations

import gc
from typing import Dict

import torch
from torch.amp import autocast
from torch.func import functional_call, jacrev
from torch.utils.data import DataLoader
from tqdm import tqdm

from oak.kernels import Transform


def _to_device(batch, device: torch.device):
    return {k: v.to(device) for k, v in batch.items()}


def compute_kernel(
    model,
    trainable_params: Dict[str, torch.Tensor],
    frozen_params: Dict[str, torch.Tensor],
    dataset_left,
    dataset_right,
    data_collator,
    device: torch.device,
    dtype: torch.dtype,
    use_autocast: bool,
    chunk_size: int = 16,
    transform_right: Transform = None,
) -> torch.Tensor:
    """Build ``K[i, j] = < J(left_i), T(J(right_j)) >``.

    Returns a ``[len(dataset_left), len(dataset_right)]`` matrix on
    ``device``.  ``transform_right=None`` means the identity and recovers
    the standard eNTK.
    """
    loader_left = DataLoader(dataset_left, batch_size=chunk_size, collate_fn=data_collator)
    loader_right = DataLoader(dataset_right, batch_size=chunk_size, collate_fn=data_collator)

    def logits_fn(params, sample):
        all_params = {**frozen_params, **params}
        with autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            return functional_call(model, all_params, kwargs=sample).logits

    jacobian_of = jacrev(logits_fn, argnums=0)

    def jacobian_chunk(batch) -> torch.Tensor:
        """Per-sample Jacobians for one batch, flattened to [B, num_labels * D]."""
        batch = _to_device(batch, device)
        rows = []
        for i in range(batch["input_ids"].size(0)):
            # jacrev is taken one sample at a time: the per-sample Jacobian is
            # what the kernel is defined on, and batching it explodes memory.
            sample = {k: v[i].unsqueeze(0) for k, v in batch.items() if k != "labels"}
            jac = jacobian_of(trainable_params, sample)
            rows.append(torch.cat([j.flatten(start_dim=1) for j in jac.values()], dim=1))
        return torch.cat(rows, dim=0)

    row_blocks = []
    for batch_left in tqdm(loader_left, desc="Kernel rows"):
        J_left = jacobian_chunk(batch_left)

        col_blocks = []
        for batch_right in loader_right:
            J_right = jacobian_chunk(batch_right)
            if transform_right is not None:
                J_right = transform_right(J_right)

            with autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                block = J_left @ J_right.T

            col_blocks.append(block.cpu())
            del J_right, block

        row_blocks.append(torch.cat(col_blocks, dim=1))
        del J_left
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return torch.cat(row_blocks, dim=0).to(device)


@torch.no_grad()
def initial_predictions(
    model,
    params: Dict[str, torch.Tensor],
    dataset,
    data_collator,
    device: torch.device,
    dtype: torch.dtype,
    use_autocast: bool,
    batch_size: int = 32,
) -> torch.Tensor:
    """Model outputs at the pretrained parameters — ``f_0`` in the paper.

    Kernel regression predicts the *change* from this starting point, so
    ``f_0`` is subtracted from the targets and added back to the
    predictions.
    """
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=data_collator)
    outputs = []

    for batch in loader:
        batch = _to_device(batch, device)
        model_batch = {k: v for k, v in batch.items() if k != "labels"}
        with autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            logits = functional_call(model, params, kwargs=model_batch).logits
        outputs.append(logits.cpu())

    return torch.cat(outputs).to(device)
