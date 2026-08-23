"""Preconditioner estimation — ``PreconditionerEstimation`` in Algorithm 1.

The obstacle to putting an adaptive optimizer inside the NTK is that its
preconditioner is a *running* quantity: Adam's (m_t, v_t) only exist once
you have already trained.  A kernel has to be fixed up front.

OAK's answer is that the preconditioner is estimable from data alone.  One
pass over the finetuning set at the pretrained parameters theta_0 gives

    m_hat_0 = mean_i  grad L(x_i; theta_0)
    v_hat_0 = mean_i  grad L(x_i; theta_0) (*) grad L(x_i; theta_0)

which stand in for Adam's first and second moments.  Section 5 of the paper
bounds the error of exactly this substitution, and shows it stays small
precisely in the regime where the kernel approximation is valid at all.

Cost is one extra pass over the (tiny, n <= 64) finetuning set — negligible
next to building the kernel matrix itself.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch.amp import autocast
from torch.func import functional_call, grad
from tqdm import tqdm


class Moments:
    """Estimated preconditioner state.

    ``flat_first`` / ``flat_second`` are ``[D]`` vectors over the trainable
    parameters.  ``per_param`` keeps the first moment in original parameter
    shapes for structure-aware kernels such as Muon, and is only populated
    when requested.
    """

    def __init__(
        self,
        flat_first: torch.Tensor,
        flat_second: torch.Tensor,
        per_param: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.flat_first = flat_first
        self.flat_second = flat_second
        self.per_param = per_param

    def as_tuple(self) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        return self.flat_first, self.flat_second, self.per_param


def estimate_moments(
    model,
    trainable_params: Dict[str, torch.Tensor],
    frozen_params: Dict[str, torch.Tensor],
    train_loader,
    device: torch.device,
    dtype: torch.dtype,
    use_autocast: bool,
    keep_per_param: bool = False,
) -> Moments:
    """Estimate (m_hat_0, v_hat_0) with one pass over the finetuning set.

    Gradients are taken with ``torch.func.grad`` against the *pretrained*
    parameters, so the model is never updated and the estimate is a
    property of theta_0 and the finetuning data — nothing else.

    Convention: the moments are built from **minibatch** gradients — the
    gradient of the mean loss over each batch — and averaged over batches,
    rather than from per-sample gradients.  This is the usual simplification
    in this setting: it costs one backward pass per batch instead of a
    vmapped per-sample Jacobian, and it mirrors what an adaptive optimizer
    actually sees, since Adam's ``v_t`` is an EMA of minibatch gradient
    squares.  The trade-off is that the second moment retains less of the
    per-sample gradient variance than a per-sample formulation would, and
    when the whole finetuning set fits in a single batch
    (``train_set_size <= batch_size``) it reduces to ``m_hat_0 ** 2``.
    """

    def loss_fn(params, batch):
        all_params = {**frozen_params, **params}
        with autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            return functional_call(model, all_params, kwargs=batch).loss

    grad_fn = grad(loss_fn)

    flat_first = flat_second = None
    per_param = None
    num_batches = 0

    for batch in tqdm(train_loader, desc="Estimating preconditioner"):
        batch = {k: v.to(device) for k, v in batch.items()}
        grads = grad_fn(trainable_params, batch)
        flat = torch.cat([g.flatten() for g in grads.values()])

        if flat_first is None:
            flat_first = torch.zeros_like(flat)
            flat_second = torch.zeros_like(flat)
            if keep_per_param:
                per_param = {k: torch.zeros_like(v) for k, v in grads.items()}

        flat_first += flat
        flat_second += flat.pow(2)
        if keep_per_param:
            for k, g in grads.items():
                per_param[k] += g
        num_batches += 1

    if num_batches == 0:
        raise RuntimeError("empty training loader — cannot estimate the preconditioner")

    flat_first /= num_batches
    flat_second /= num_batches
    if keep_per_param:
        per_param = {k: v / num_batches for k, v in per_param.items()}

    return Moments(flat_first, flat_second, per_param)
