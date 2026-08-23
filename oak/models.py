"""Backbone loading and the choice of trainable parameters.

Two backbones are supported, matching the paper's two architecture
families: an encoder (RoBERTa) and a decoder-only LM with causal masking
(Qwen2.5).  Adding a third means adding one entry to ``TRAINABLE_SCOPES``.

Why only the last block is trainable
------------------------------------
OAK needs *explicit per-sample Jacobians*, whose size is
``num_labels * D`` floats per sample.  Taking ``D`` to be the full model
would be hundreds of gigabytes for a single small batch.  Following the
eNTK literature, the Jacobian is therefore taken with respect to the last
transformer block plus the classification head, and everything below is
frozen and folded into the feature extractor.  This is a property of the
kernel construction, not a limitation of the method.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

# Maps a model-name prefix to a factory producing the "is this parameter
# trainable?" predicate.  The factory receives the loaded config so it can
# refer to the last layer by index.
TRAINABLE_SCOPES: Dict[str, Callable[[object], Callable[[str], bool]]] = {
    "roberta": lambda config: (
        lambda name: "classifier" in name
        or f"encoder.layer.{config.num_hidden_layers - 1}" in name
    ),
    "Qwen": lambda config: (
        lambda name: "score" in name
        or f"model.layers.{config.num_hidden_layers - 1}" in name
    ),
}


def load_tokenizer(model_name: str):
    """Load the tokenizer, giving decoder-only checkpoints a pad token.

    Qwen and friends ship without one, and the classification head needs
    padding to find the last real token of each sequence.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name: str, num_labels: int, device: torch.device, tokenizer):
    """Load a sequence-classification backbone on ``device``.

    The pad-token id is mirrored into the config so the head pools at the
    right position for decoder-only backbones.
    """
    config = AutoConfig.from_pretrained(model_name)
    config.pad_token_id = tokenizer.pad_token_id
    config.num_labels = num_labels

    return AutoModelForSequenceClassification.from_pretrained(model_name, config=config).to(device)


def align_head_init_rng(model_name: str, tokenizer) -> None:
    """Reproduce the RNG state the published runs were produced with.

    Read this before changing it — it looks like dead code and is not.

    The classification head is randomly initialized (the pretrained
    checkpoints have no head), so its weights are part of theta_0 and feed
    straight into f_0 and the Jacobian.  Which random draw it gets depends
    on how much torch RNG was consumed beforehand.

    The original implementation obtained its tokenizer by loading a
    throwaway 3-label model first.  That load consumed a head's worth of
    RNG, so the *real* model that followed drew different head weights than
    it would have on its own.  Accidental, but it is baked into every
    number in the paper: skipping it shifts single-seed accuracy by a point
    or two.

    This function reproduces that consumption on purpose — same load, same
    draw, discarded immediately.  The dummy stays on CPU because only the
    RNG side effect matters, not the weights.  Pass ``--head_init seeded``
    to skip it and get a head that depends only on ``--seed``: cleaner and
    load-order independent, but no longer matched to the published runs.
    """
    config = AutoConfig.from_pretrained(model_name)
    config.pad_token_id = tokenizer.pad_token_id
    config.num_labels = 3  # the original's placeholder label count

    dummy = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
    del dummy


def trainable_predicate(model_name: str, config) -> Callable[[str], bool]:
    """Return the predicate selecting the trainable parameter scope."""
    for prefix, factory in TRAINABLE_SCOPES.items():
        if model_name.startswith(prefix) or model_name.split("/")[-1].startswith(prefix):
            return factory(config)
    raise ValueError(
        f"no trainable-parameter scope defined for {model_name!r}. "
        f"Add one to TRAINABLE_SCOPES in oak/models.py "
        f"(known prefixes: {', '.join(TRAINABLE_SCOPES)})."
    )


def split_parameters(model, model_name: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Split the model's parameters into (trainable, frozen) snapshots.

    Both are detached clones at the pretrained values ``theta_0`` — nothing
    in the kernel path ever mutates the model.  Insertion order is
    ``model.named_parameters()`` order, which is what fixes the layout of
    every flattened Jacobian and moment vector downstream.
    """
    is_trainable = trainable_predicate(model_name, model.config)

    trainable, frozen = {}, {}
    for name, param in model.named_parameters():
        target = trainable if is_trainable(name) else frozen
        target[name] = param.clone().detach()

    if not trainable:
        raise RuntimeError(f"trainable scope for {model_name!r} matched no parameters")

    return trainable, frozen
