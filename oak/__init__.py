"""OAK — Optimizer-Aware Kernels.

Reference implementation for *Preconditioning Neural Tangent Kernel for
Adaptive Optimization* (ICML 2026).

The public surface is small on purpose:

    from oak.kernels import register_kernel, get_kernel, available_kernels
    from oak.experiment import run, run_single_seed

``import oak`` pulls in every built-in kernel, so the registry is populated
by the time you look at it.
"""

from oak import kernels, muon  # noqa: F401  (imported to populate the registry)
from oak.kernels import (  # noqa: F401
    KernelContext,
    KernelSpec,
    Transform,
    available_kernels,
    get_kernel,
    register_kernel,
)

__all__ = [
    "KernelContext",
    "KernelSpec",
    "Transform",
    "available_kernels",
    "get_kernel",
    "register_kernel",
]

__version__ = "0.1.0"
