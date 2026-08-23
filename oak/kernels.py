"""Kernel transforms — the core of OAK.

Every kernel in this repo is defined by a single object: a **transform**
applied to the test-side Jacobian before the inner product with the
(unmodified) train-side Jacobian.

    K[i, j] = < J(x_i) , T( J(x'_j) ) >        x_i in S_train, x'_j in S_test

Setting ``T = identity`` recovers the standard empirical NTK.  Every OAK
kernel instead sets ``T`` to the *update rule of an adaptive optimizer*,
with the optimizer's running moments replaced by the one-time estimates
(m_hat_0, v_hat_0) produced by ``oak.preconditioner``.  That is the whole
idea of the paper: the kernel sees the direction the optimizer would
actually move in, not the raw gradient.

Adding a new optimizer means writing one function and decorating it.  See
``register_kernel`` below and the "Adding your own optimizer" section of
the README.

Layout note
-----------
A Jacobian chunk has shape ``[chunk, num_labels * D]`` where ``D`` is the
total number of trainable parameters: the per-class Jacobians are stacked
along the last axis.  Preconditioner statistics are estimated on the loss
gradient and therefore have shape ``[D]``.  Use ``ctx.per_class(...)`` to
tile them to the Jacobian layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

# A transform maps a Jacobian chunk to a preconditioned Jacobian chunk.
# ``None`` means "identity" and lets the kernel builder skip the call.
Transform = Optional[Callable[[torch.Tensor], torch.Tensor]]


@dataclass
class KernelContext:
    """Everything a kernel transform is allowed to depend on.

    Attributes
    ----------
    num_labels:
        Number of output classes; the per-class Jacobians are stacked, so
        any ``[D]``-shaped statistic must be tiled by this factor.
    param_info:
        ``[(name, shape, numel), ...]`` in the exact order the Jacobian was
        flattened.  Needed by structure-aware kernels such as Muon, which
        must reshape each parameter block back to a matrix.
    theta0:
        The pretrained trainable parameters ``{name: tensor}``.  Used by
        decoupled-weight-decay kernels (AdamW).
    m_flat, v_flat:
        Estimated first and second moments, flat ``[D]`` tensors.  ``None``
        unless the kernel declared ``needs_moments=True``.
    m_per_param:
        The first moment kept in original parameter shapes.  ``None``
        unless the kernel declared ``per_param_moments=True``.

    Note the division of labour: the context carries *estimated state* and
    *model structure*, while plain hyperparameters (betas, epsilon, weight
    decay, …) reach a kernel through the ``args`` namespace instead.
    """

    num_labels: int
    param_info: List[Tuple[str, Tuple[int, ...], int]]
    theta0: Dict[str, torch.Tensor]
    m_flat: Optional[torch.Tensor] = None
    v_flat: Optional[torch.Tensor] = None
    m_per_param: Optional[Dict[str, torch.Tensor]] = None

    def per_class(self, flat: torch.Tensor) -> torch.Tensor:
        """Tile a ``[D]`` statistic to the ``[num_labels * D]`` Jacobian layout."""
        return flat.repeat(self.num_labels)

    @property
    def theta0_flat(self) -> torch.Tensor:
        """The pretrained parameters flattened in ``param_info`` order."""
        return torch.cat([self.theta0[name].flatten() for name, _, _ in self.param_info])


@dataclass
class KernelSpec:
    """Registry entry describing one kernel."""

    name: str
    build: Callable[[KernelContext, object], Transform]
    needs_moments: bool
    per_param_moments: bool
    summary: str
    aliases: Tuple[str, ...] = ()


_REGISTRY: Dict[str, KernelSpec] = {}
_ALIASES: Dict[str, str] = {}


def register_kernel(
    name: str,
    *,
    needs_moments: bool = False,
    per_param_moments: bool = False,
    summary: str = "",
    aliases: Tuple[str, ...] = (),
):
    """Register a kernel transform under ``name``.

    The decorated function has the signature ``build(ctx, args) -> Transform``
    and is called **once**, after preconditioner estimation and before the
    kernel matrix is computed.  It should close over whatever it needs and
    return the per-chunk transform (or ``None`` for the identity).

    Parameters
    ----------
    needs_moments:
        Estimate ``m_hat_0`` / ``v_hat_0`` and populate ``ctx.m_flat`` /
        ``ctx.v_flat`` before calling this builder.  Costs one extra pass
        over the finetuning set.
    per_param_moments:
        Also keep the first moment in original parameter shapes, in
        ``ctx.m_per_param``.  Needed by matrix-structured kernels (Muon).
    aliases:
        Extra CLI-accepted names, kept so that older scripts keep working.
    """

    def decorator(fn: Callable[[KernelContext, object], Transform]):
        spec = KernelSpec(
            name=name,
            build=fn,
            needs_moments=needs_moments,
            per_param_moments=per_param_moments,
            summary=summary or (fn.__doc__ or "").strip().split("\n")[0],
            aliases=aliases,
        )
        _REGISTRY[name] = spec
        for alias in aliases:
            _ALIASES[alias] = name
        return fn

    return decorator


def get_kernel(name: str) -> KernelSpec:
    """Look up a kernel by canonical name or alias."""
    canonical = _ALIASES.get(name, name)
    if canonical not in _REGISTRY:
        known = ", ".join(available_kernels())
        raise KeyError(f"unknown kernel {name!r}; available: {known}")
    return _REGISTRY[canonical]


def available_kernels() -> List[str]:
    """All canonical kernel names, in registration order."""
    return list(_REGISTRY)


def all_cli_names() -> List[str]:
    """Canonical names plus aliases — what ``--method`` accepts."""
    return list(_REGISTRY) + list(_ALIASES)


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------


@register_kernel(
    "ntk",
    aliases=("sgd-ntk",),
    summary="Standard empirical NTK: no preconditioning (Jacot et al., 2018).",
)
def _ntk(ctx: KernelContext, args) -> Transform:
    """Standard eNTK — the identity transform."""
    return None


@register_kernel(
    "signgd-ntk",
    summary="SignGD-NTK baseline: sign() on the test Jacobian (Malladi et al., 2023).",
)
def _signgd_ntk(ctx: KernelContext, args) -> Transform:
    """SignGD-NTK — every coordinate collapses to +/-1.

    This is the heuristic OAK is compared against: it captures the *sign*
    of the Adam update but throws away the per-coordinate step scale, which
    is exactly the adaptivity the paper argues matters.
    """
    return torch.sign


@register_kernel(
    "biclip-ntk",
    summary="BiClip-NTK baseline: clamp |J| into [lower, upper] (Lee et al., 2025).",
)
def _biclip_ntk(ctx: KernelContext, args) -> Transform:
    """BiClip-NTK — a cheaper stand-in for Adam's preconditioner."""
    upper, lower = args.biclip_upper, args.biclip_lower

    def transform(J: torch.Tensor) -> torch.Tensor:
        magnitude = J.abs()
        clipped = J.clone()
        clipped = torch.where(magnitude <= lower, torch.sign(J) * lower, clipped)
        clipped = torch.where(magnitude >= upper, torch.sign(J) * upper, clipped)
        return clipped

    return transform


# --------------------------------------------------------------------------
# OAK
# --------------------------------------------------------------------------


@register_kernel(
    "oak-adam",
    aliases=("adam-ntk",),
    needs_moments=True,
    summary="OAK(Adam) — the paper's main method (Algorithm 1).",
)
def _oak_adam(ctx: KernelContext, args) -> Transform:
    """OAK(Adam): one Adam step applied to the test Jacobian.

    Mirrors ``AdamPreconditioning`` in Algorithm 1 of the paper, with the
    test Jacobian J' playing the role of the current gradient g_t and the
    estimated (m_hat_0, v_hat_0) playing the role of (m_{t-1}, v_{t-1}):

        m' = b1 * m_hat_0 + (1 - b1) * J'
        v' = b2 * v_hat_0 + (1 - b2) * J' (*) J'
        T(J') = m' / (sqrt(v') + eps)
    """
    m = ctx.per_class(ctx.m_flat)
    v = ctx.per_class(ctx.v_flat)
    b1, b2, eps = args.beta1, args.beta2, args.eps

    def transform(J: torch.Tensor) -> torch.Tensor:
        m_j = b1 * m + (1.0 - b1) * J
        v_j = b2 * v + (1.0 - b2) * J.pow(2)
        return m_j / (v_j.sqrt() + eps)

    return transform


@register_kernel(
    "oak-adamw",
    aliases=("adamw-ntk",),
    needs_moments=True,
    summary="OAK(AdamW) — OAK(Adam) plus the decoupled weight-decay term.",
)
def _oak_adamw(ctx: KernelContext, args) -> Transform:
    """OAK(AdamW): Adam preconditioning plus decoupled weight decay.

    Section 3.4 of the paper: because AdamW's decay term is independent of
    the gradient, it enters the preconditioned feature additively as
    ``T(J') + lambda * theta_0``.
    """
    m = ctx.per_class(ctx.m_flat)
    v = ctx.per_class(ctx.v_flat)
    decay_term = args.weight_decay * ctx.per_class(ctx.theta0_flat)
    b1, b2, eps = args.beta1, args.beta2, args.eps

    def transform(J: torch.Tensor) -> torch.Tensor:
        m_j = b1 * m + (1.0 - b1) * J
        v_j = b2 * v + (1.0 - b2) * J.pow(2)
        return m_j / (v_j.sqrt() + eps) + decay_term

    return transform


@register_kernel(
    "oak-adagrad",
    aliases=("adagrad-ntk",),
    needs_moments=True,
    summary="OAK(AdaGrad) — second-moment rescaling only.",
)
def _oak_adagrad(ctx: KernelContext, args) -> Transform:
    """OAK(AdaGrad): divide by the estimated root second moment."""
    v = ctx.per_class(ctx.v_flat)
    eps = args.eps

    def transform(J: torch.Tensor) -> torch.Tensor:
        return J / (v.sqrt() + eps)

    return transform


@register_kernel(
    "oak-sgdm",
    aliases=("sgdm-ntk",),
    needs_moments=True,
    summary="OAK(SGDM) — first-moment (momentum) mixing only.",
)
def _oak_sgdm(ctx: KernelContext, args) -> Transform:
    """OAK(SGDM): convex combination with the estimated momentum."""
    m = ctx.per_class(ctx.m_flat)
    b1 = args.beta1

    def transform(J: torch.Tensor) -> torch.Tensor:
        return b1 * m + (1.0 - b1) * J

    return transform


# ``oak.muon`` registers "oak-muon" on import; keep it last so the CLI lists
# the kernels in a sensible order.
from oak import muon as _muon  # noqa: E402,F401  (import for side effect)
