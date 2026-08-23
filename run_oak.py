#!/usr/bin/env python
"""Command-line entry point for OAK and the NTK baselines.

    python run_oak.py --method oak-adam --task_name mnli --train_set_size 16 \
                      --seed 1 2 3

Run ``python run_oak.py --list-kernels`` to see every registered kernel.
"""

from __future__ import annotations

import argparse
import sys

from oak import kernels
from oak.experiment import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimizer-Aware Kernels (OAK) and eNTK baselines on GLUE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--list-kernels", action="store_true", help="Print the registered kernels and exit."
    )

    # --- what to run -----------------------------------------------------
    parser.add_argument(
        "--method",
        type=str,
        default="oak-adam",
        choices=kernels.all_cli_names(),
        metavar="KERNEL",
        help="Kernel to build. See --list-kernels.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="roberta-base",
        help="HuggingFace backbone. Paper uses roberta-base and Qwen/Qwen2.5-0.5B.",
    )
    parser.add_argument(
        "--task_name", type=str, default="sst2", help="GLUE task: sst2, cola, mnli, qqp, mrpc, rte."
    )

    # --- experiment size -------------------------------------------------
    parser.add_argument(
        "--train_set_size", type=int, default=16, help="n, the number of finetuning examples."
    )
    parser.add_argument(
        "--val_set_size", type=int, default=512, help="Cap on evaluation samples."
    )
    parser.add_argument(
        "--seed", type=int, nargs="+", required=True, metavar="S",
        help="Seeds to run and average over, e.g. --seed 1 2 3. Results are reported as "
             "mean +/- std across them. At n=8 the seed picks the finetuning examples and "
             "dominates the variance, so a single seed says very little; the paper's tables "
             "average over three.",
    )

    # --- compute ---------------------------------------------------------
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--kernel_chunk_size", type=int, default=16,
        help="Samples per Jacobian chunk. Lower this if you hit OOM; it does not change results.",
    )
    parser.add_argument(
        "--amp_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"]
    )
    parser.add_argument(
        "--head_init", type=str, default="paper", choices=["paper", "seeded"],
        help="Random init of the classification head. 'paper' reproduces the RNG state the "
             "published runs used; 'seeded' makes it depend only on --seed. See "
             "oak/models.py:align_head_init_rng.",
    )

    # --- preconditioner hyperparameters ----------------------------------
    adaptive = parser.add_argument_group("adaptive-optimizer hyperparameters")
    adaptive.add_argument(
        "--beta1", type=float, default=0.95,
        help="First-moment coefficient for oak-adam / oak-adamw / oak-sgdm, "
             "and the 1-D auxiliary momentum for oak-muon.",
    )
    adaptive.add_argument(
        "--beta2", type=float, default=0.999, help="Second-moment coefficient for oak-adam / oak-adamw."
    )
    adaptive.add_argument("--eps", type=float, default=1e-8, help="Denominator epsilon.")
    adaptive.add_argument(
        "--weight_decay", type=float, default=0.01, help="Decoupled weight decay for oak-adamw."
    )

    muon = parser.add_argument_group("oak-muon")
    muon.add_argument("--muon_momentum", type=float, default=0.95, help="Muon momentum beta.")
    muon.add_argument("--muon_ns_steps", type=int, default=5, help="Newton-Schulz iterations.")
    muon.add_argument(
        "--muon_scale_factor", type=float, default=0.2,
        help="Per-matrix rescale alpha in alpha*sqrt(max(d_in, d_out)); 0 disables it.",
    )
    muon.add_argument(
        "--muon_aux_mode", type=str, default="sgdm", choices=["sgdm", "pass"],
        help="How to treat 1-D parameters, which have no matrix to orthogonalize.",
    )
    muon.add_argument("--muon_nesterov", action="store_true", default=True)
    muon.add_argument("--muon_no_nesterov", dest="muon_nesterov", action="store_false")
    muon.add_argument(
        "--muon_ema_style", action="store_true",
        help="Use Adam-style (beta, 1-beta) buffer weights instead of the Muon update.",
    )

    biclip = parser.add_argument_group("biclip-ntk")
    biclip.add_argument("--biclip_upper", type=float, default=1e-2)
    biclip.add_argument("--biclip_lower", type=float, default=1e-4)

    return parser


def list_kernels() -> None:
    print("Registered kernels:\n")
    for name in kernels.available_kernels():
        spec = kernels.get_kernel(name)
        alias = f"  (alias: {', '.join(spec.aliases)})" if spec.aliases else ""
        print(f"  {name:<14} {spec.summary}{alias}")
    print()


def main() -> None:
    # --list-kernels is informational and takes no other arguments, so handle
    # it before argparse can complain about the required ones.
    if "--list-kernels" in sys.argv[1:]:
        list_kernels()
        return

    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
