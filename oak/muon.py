"""OAK(Muon) — the matrix-structured member of the OAK family.

Muon differs from Adam in a way that matters for the kernel: its update is
not coordinate-wise.  It orthogonalizes the momentum buffer of each *weight
matrix* via a Newton-Schulz iteration, so the transform cannot treat the
flattened Jacobian as one long vector — it has to slice the Jacobian back
into per-parameter blocks, reshape each 2D block to a matrix, and
orthogonalize it.  That is what ``build_muon_transform`` does, and it is
why the Muon kernel is the one that asks for ``per_param_moments=True``.

Parameters with fewer than two dimensions (biases, LayerNorm gains) have no
matrix structure to orthogonalize.  Muon implementations pair them with an
auxiliary rule; ``--muon_aux_mode`` selects between an SGDM-style mix
(default) and passing them through untouched.

The reference for the update is the Moonlight variant of Muon; the
per-matrix rescaling ``alpha * sqrt(max(d_in, d_out))`` is theirs.
"""

from __future__ import annotations

import math

import torch

from oak.kernels import KernelContext, Transform, register_kernel


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration — an approximate orthogonalization.

    Operates on the last two dimensions and broadcasts over any leading
    batch dimensions, so a whole chunk of per-sample per-class Jacobian
    blocks is orthogonalized in one call.  The quintic coefficients are the
    standard ones from the Muon implementation; the iteration is run in
    bfloat16 (as upstream does) and cast back on return.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    X = G.to(torch.bfloat16)

    # The iteration converges for wide matrices; transpose tall ones.
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    norm = X.flatten(start_dim=-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    X = X / (norm + eps)

    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


def build_muon_transform(
    ctx: KernelContext,
    *,
    beta: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
    scale_factor: float = 0.2,
    aux_mode: str = "sgdm",
    aux_beta: float = 0.9,
    ema_style: bool = False,
) -> Transform:
    """Build the OAK(Muon) transform.

    For each 2D parameter block, with ``m_0`` the estimated momentum and
    ``J'`` the test-side Jacobian block:

        buf = beta * m_0 + J'                       # Moonlight buffer update
        g   = J' + beta * buf   (Nesterov)  or  buf
        u   = NewtonSchulz5(g)
        out = alpha * sqrt(max(d_in, d_out)) * u

    With ``ema_style=True`` the buffer instead uses the Adam-style convex
    weights ``(beta, 1 - beta)``, matching the form used by OAK(Adam).  This
    is off by default because it departs from the reference Muon update.

    ``scale_factor=0`` disables the rescaling and returns the raw
    Newton-Schulz output.
    """
    if ctx.m_per_param is None:
        raise ValueError("OAK(Muon) needs per-parameter moments; register with per_param_moments=True")
    if aux_mode not in ("sgdm", "pass"):
        raise ValueError(f"muon aux_mode must be 'sgdm' or 'pass', got {aux_mode!r}")

    param_info = ctx.param_info
    m_per_param = ctx.m_per_param
    num_labels = ctx.num_labels
    total_dims = sum(numel for _, _, numel in param_info)

    def transform(J: torch.Tensor) -> torch.Tensor:
        # J arrives as [chunk, num_labels * total_dims]; recover the class axis
        # so each parameter block can be reshaped to its matrix form.
        chunk = J.shape[0]
        J_view = J.view(chunk, num_labels, total_dims)

        out_parts = []
        offset = 0
        for name, shape, numel in param_info:
            block = J_view[:, :, offset : offset + numel]
            offset += numel

            if len(shape) >= 2:
                d_left = shape[0]
                d_right = int(numel // d_left)  # collapse any trailing dims
                m_mat = m_per_param[name].view(d_left, d_right)
                j_mat = block.reshape(chunk, num_labels, d_left, d_right)

                if ema_style:
                    buf = beta * m_mat + (1.0 - beta) * j_mat
                    g = (1.0 - beta) * j_mat + beta * buf if nesterov else buf
                else:
                    buf = beta * m_mat + j_mat
                    g = j_mat + beta * buf if nesterov else buf

                u = newton_schulz5(
                    g.reshape(chunk * num_labels, d_left, d_right), steps=ns_steps
                ).reshape(chunk, num_labels, d_left, d_right)

                if scale_factor != 0:
                    u = u * (scale_factor * math.sqrt(max(d_left, d_right)))
                out_parts.append(u.reshape(chunk, num_labels, numel))
            elif aux_mode == "sgdm":
                m_vec = m_per_param[name].view(-1)
                out_parts.append(aux_beta * m_vec + (1.0 - aux_beta) * block)
            else:  # "pass"
                out_parts.append(block)

        return torch.cat(out_parts, dim=2).reshape(chunk, num_labels * total_dims)

    return transform


@register_kernel(
    "oak-muon",
    aliases=("muon-ntk",),
    needs_moments=True,
    per_param_moments=True,
    summary="OAK(Muon) — orthogonalized matrix updates via Newton-Schulz.",
)
def _oak_muon(ctx: KernelContext, args) -> Transform:
    """OAK(Muon): the Moonlight-style Muon update as a kernel transform."""
    return build_muon_transform(
        ctx,
        beta=args.muon_momentum,
        ns_steps=args.muon_ns_steps,
        nesterov=args.muon_nesterov,
        scale_factor=args.muon_scale_factor,
        aux_mode=args.muon_aux_mode,
        aux_beta=args.beta1,
        ema_style=args.muon_ema_style,
    )
