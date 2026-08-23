"""Kernel regression — turning a kernel matrix into predictions.

Once the kernel is built, the rest is the standard eNTK recipe and is
identical for every method in this repo.  Keeping it here makes that
explicit: the *only* thing that differs between NTK, SignGD-NTK and the OAK
variants is the transform used to build ``K``.

The model is linearized around its pretrained outputs ``f_0``, so the
regression targets are the residuals ``y_onehot - f_0`` rather than the
labels themselves, and ``f_0`` is added back at prediction time:

    alpha        = argmin || K_ss alpha - (Y - f_0(S)) ||^2 + ||alpha||^2
    f_hat(query) = f_0(query) + K_qs alpha

Ridge regularization (alpha=1.0) is what keeps this stable: with n as small
as 8 the kernel matrix is tiny and badly conditioned, and the implicit
regularization is part of why kernel methods hold up against full
finetuning in the low-data regime.
"""

from __future__ import annotations

import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from torch.amp import autocast

RIDGE_ALPHA = 1.0


def kernel_regression(
    K_query_support: torch.Tensor,
    K_support_support: torch.Tensor,
    f0_query: torch.Tensor,
    f0_support: torch.Tensor,
    y_support: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    use_autocast: bool,
) -> torch.Tensor:
    """Fit on the support (finetuning) set and predict labels for the queries.

    Returns predicted class indices for the query set.
    """
    encoder = OneHotEncoder(sparse_output=False, categories="auto", handle_unknown="ignore")
    y_onehot = torch.tensor(
        encoder.fit_transform(y_support.numpy().reshape(-1, 1)), dtype=torch.float32
    ).to(device)

    # Solved on CPU in float32 via SVD: the matrix is at most 64x64 and the
    # numerics matter more than the speed here.
    ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=False, solver="svd")
    ridge.fit(
        K_support_support.to(torch.float32).cpu().numpy(),
        (y_onehot - f0_support.to(torch.float32)).cpu().numpy(),
    )

    alpha = torch.tensor(ridge.coef_.T, dtype=K_query_support.dtype).to(device)

    with autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
        f_query = f0_query + (K_query_support @ alpha)

    return torch.argmax(f_query, dim=-1)


def accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of correct predictions."""
    return (predictions.cpu() == labels).sum().item() / len(labels)
