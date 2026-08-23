"""GLUE loading and the few-shot subsets the experiments run on.

The main tables use five GLUE tasks and a finetuning set of only
``n in {8, 16, 32, 64}`` examples.  At that size *which* examples you draw
matters more than anything else, so the training subset is drawn
**stratified by class** — with n=8 and three classes, an unstratified draw
can easily miss a class entirely and make the run meaningless.  The
evaluation subset is drawn uniformly at random (capped at 512) because it
only needs to be an unbiased sample of the validation split.

Both draws depend on the global seed, so the ``--seed`` list is what
produces the mean +/- std reported in the tables.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from datasets import load_dataset
from torch.utils.data import DataLoader, Subset
from transformers import DataCollatorWithPadding

# Sentence keys, label count, and the name of the validation split for each
# task.  MNLI is the odd one out: it ships two validation splits and the
# matched one is the standard choice.
GLUE_TASKS: Dict[str, dict] = {
    # single-sentence
    "sst2": {"keys": ("sentence",), "num_labels": 2, "validation_split": "validation"},
    "cola": {"keys": ("sentence",), "num_labels": 2, "validation_split": "validation"},
    # sentence-pair
    "mnli": {"keys": ("premise", "hypothesis"), "num_labels": 3, "validation_split": "validation_matched"},
    "qqp": {"keys": ("question1", "question2"), "num_labels": 2, "validation_split": "validation"},
    "mrpc": {"keys": ("sentence1", "sentence2"), "num_labels": 2, "validation_split": "validation"},
    "rte": {"keys": ("sentence1", "sentence2"), "num_labels": 2, "validation_split": "validation"},
}

MAX_SEQ_LENGTH = 128


def load_glue(task_name: str, tokenizer):
    """Tokenize a GLUE task and return ``(train, validation, num_labels)``."""
    if task_name not in GLUE_TASKS:
        raise ValueError(f"unsupported task {task_name!r}; choose from {list(GLUE_TASKS)}")

    spec = GLUE_TASKS[task_name]
    raw = load_dataset("glue", task_name)

    def tokenize(examples):
        fields = (examples[key] for key in spec["keys"])
        return tokenizer(*fields, truncation=True, max_length=MAX_SEQ_LENGTH, padding="max_length")

    tokenized = raw.map(tokenize, batched=True)

    # Keep only the model inputs and the label, renamed to what HF expects.
    drop = [c for c in raw["train"].column_names if c != "label"]
    tokenized = tokenized.remove_columns(drop).rename_column("label", "labels")
    tokenized.set_format("torch")

    return tokenized["train"], tokenized[spec["validation_split"]], spec["num_labels"]


def get_data(task_name: str, tokenizer):
    """Load a task and build the padding collator."""
    train, validation, num_labels = load_glue(task_name, tokenizer)
    return train, validation, num_labels, DataCollatorWithPadding(tokenizer=tokenizer)


def _stratified_indices(dataset, num_samples: int, num_labels: int):
    """Draw ``num_samples`` indices with classes as evenly balanced as possible."""
    labels = np.array(dataset["labels"])
    by_label = {label: np.where(labels == label)[0] for label in range(num_labels)}

    per_class, remainder = divmod(num_samples, num_labels)

    chosen = []
    for label in range(num_labels):
        # Spread the remainder over the first few classes.
        want = per_class + (1 if label < remainder else 0)
        available = by_label.get(label, np.array([], dtype=int))

        if len(available) == 0:
            print(f"Warning: class {label} has no samples in this split; skipping.")
            continue
        if len(available) < want:
            print(f"Warning: class {label} has {len(available)} samples but {want} requested; taking all.")
            chosen.extend(available.tolist())
            continue

        chosen.extend(np.random.choice(available, want, replace=False).tolist())

    np.random.shuffle(chosen)
    return chosen


def _random_indices(dataset, num_samples: int):
    return np.random.choice(len(dataset), size=num_samples, replace=False).tolist()


def build_subsets(train_dataset, eval_dataset, args, data_collator, num_labels) -> Tuple:
    """Draw the few-shot train subset and the capped eval subset.

    Returns ``(train_loader, eval_loader, train_subset, eval_subset)``.  The
    loaders are used for preconditioner estimation; the raw subsets are what
    the Jacobians are taken over.
    """
    n_train = min(args.train_set_size, len(train_dataset))
    if args.train_set_size > len(train_dataset):
        print(f"Warning: train_set_size {args.train_set_size} > split size {len(train_dataset)}; using all.")
    train_subset = Subset(train_dataset, _stratified_indices(train_dataset, n_train, num_labels))

    n_eval = min(args.val_set_size, len(eval_dataset))
    if args.val_set_size > len(eval_dataset):
        print(f"Warning: val_set_size {args.val_set_size} > split size {len(eval_dataset)}; using all.")
    eval_subset = Subset(eval_dataset, _random_indices(eval_dataset, n_eval))

    train_loader = DataLoader(
        train_subset, shuffle=True, batch_size=args.batch_size, collate_fn=data_collator
    )
    eval_loader = DataLoader(eval_subset, batch_size=args.batch_size, collate_fn=data_collator)

    print(f"Finetuning subset: {len(train_subset)} samples (stratified).")
    print(f"Evaluation subset: {len(eval_subset)} samples (random).")

    return train_loader, eval_loader, train_subset, eval_subset
