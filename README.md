# Optimizer-Aware Kernels (OAK)

Official implementation of **[Preconditioning Neural Tangent Kernel for Adaptive Optimization][paper]**
(ICML 2026).

Xiyuan Yang, Wenxuan Bao, Katherine Tieu, Jingrui He — University of Illinois Urbana-Champaign

[paper]: https://openreview.net/forum?id=CKzW9g2x3g

---

## Overview

The Neural Tangent Kernel describes training as gradient flow. Foundation
models are not trained that way — they are trained with Adam, AdamW, Muon.
Those optimizers rescale every coordinate of the gradient by a running
preconditioner, and the standard NTK throws that away. Prior attempts to
patch this apply simple transformations to gradients: SignGD-NTK, for
instance, keeps only the *sign* of each coordinate, which forces an
identical step size everywhere and discards exactly the per-coordinate
adaptivity that matters in foundation-model finetuning.

**OAK puts the optimizer's actual preconditioner into the kernel.** The
obstacle is that a preconditioner is a *running* quantity — Adam's
`(m_t, v_t)` only exist after you have already trained — while a kernel has
to be fixed up front. OAK's answer is that the preconditioner is estimable
from data alone: one pass over the finetuning set at the pretrained
parameters `θ₀` gives

```
m̂₀ = mean_i ∇L(xᵢ; θ₀)                 v̂₀ = mean_i ∇L(xᵢ; θ₀) ⊙ ∇L(xᵢ; θ₀)
```

which stand in for the optimizer's moments. The kernel is then built by
applying the optimizer's own update rule to the Jacobian features:

```
K[i, j] = ⟨ J(xᵢ) , T( J(xⱼ) ) ⟩
```

where `J` is the per-sample Jacobian of the model's logits, and `T` is the
optimizer's transform. For Adam,

```
T(J) = (β₁·m̂₀ + (1-β₁)·J) / ( sqrt(β₂·v̂₀ + (1-β₂)·J⊙J) + ε )
```

Setting `T = identity` recovers the standard eNTK. The paper bounds the
error of this substitution and shows it stays small exactly in the regime
where the kernel approximation is valid at all — so OAK is a principled
extension of the NTK rather than another heuristic.

**Because `T` is just "the optimizer's update rule", OAK is not specific to
Adam.** The same construction covers AdamW (the decoupled weight decay
enters the preconditioned feature additively), AdaGrad and RMSProp (which
fall back to the second moment alone), SGD with momentum, and Muon (whose
update is not coordinate-wise at all — it orthogonalizes each weight
*matrix*). All of these are implemented here and selectable with one flag,
and adding another takes a single function — see
[Adding your own optimizer](#adding-your-own-optimizer).

One scope note: the paper's experiments cover the Adam, AdamW and AdaGrad
variants. `oak-muon` is a later addition included here because Muon is the
interesting structural case — it is the one update in the family that is
not coordinate-wise — but it is **not** part of the paper's reported
results, so treat it as a reference implementation rather than a validated
one.

Alongside the method, the paper asks a more basic question: *when does the
kernel regime hold during finetuning at all?* It derives explicit bounds
showing that the kernel picture collapses as a predictable function of the
cumulative training step and of the discrepancy between the pretraining and
finetuning tasks.

Nothing in this repository finetunes a model. Every command below leaves
the weights untouched and returns the kernel's prediction of what
finetuning *would* have produced.

## Background and references

A short map of the work this builds on, so the citations below are not just
a list.

The **NTK** was introduced by Jacot et al. [1], who showed that an
infinitely wide network trained by gradient flow evolves as a linear model
whose kernel stays fixed. For real, finite networks one uses the
**empirical NTK (eNTK)**, computed from actual Jacobians at the current
parameters [2] — this is the object OAK modifies.

Applying this to pretrained language models is due to Malladi et al. [3],
who showed that finetuning can behave kernel-like around the pretrained
parameters, and who proposed the **SignGD-NTK** heuristic used here as the
stronger baseline: since Adam behaves roughly like signSGD [4], take the
sign of the gradient features. OAK's starting point is that the sign
discards the per-coordinate step scale, which is the part that actually
matters. A related heuristic clamps gradient magnitudes into a band
instead (**BiClip** [5]), also included here for comparison.

The adaptive optimizers being modelled are **Adam** [6], **AdamW** [7],
**AdaGrad** [8], and **Muon** [9] in the Moonlight single-device
formulation [10], whose update orthogonalizes each weight matrix through a
Newton-Schulz iteration. Experiments use the **GLUE** benchmark [11] with
**RoBERTa** [12] and **Qwen2.5** [13] backbones.

1. Jacot, Gabriel, Hongler. *Neural Tangent Kernel: Convergence and Generalization in Neural Networks.* NeurIPS 2018.
2. Wei, Hu, Steinhardt. *More Than a Toy: Random Matrix Models Predict How Real-World Neural Representations Generalize.* ICML 2022.
3. Malladi, Wettig, Yu, Chen, Arora. *A Kernel-Based View of Language Model Fine-Tuning.* ICML 2023.
4. Bernstein, Wang, Azizzadenesheli, Anandkumar. *signSGD: Compressed Optimisation for Non-Convex Problems.* ICML 2018.
5. Lee, Zaheer, Li. *Efficient Distributed Optimization under Heavy-Tailed Noise.* arXiv:2502.04164, 2025.
6. Kingma, Ba. *Adam: A Method for Stochastic Optimization.* arXiv:1412.6980, 2014.
7. Loshchilov, Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
8. Duchi, Hazan, Singer. *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization.* JMLR 2011.
9. Jordan et al. *Muon: An Optimizer for Hidden Layers in Neural Networks.* 2024. https://github.com/KellerJordan/Muon
10. Liu et al. *Muon is Scalable for LLM Training (Moonlight).* arXiv:2502.16982, 2025.
11. Wang et al. *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding.* ICLR 2019.
12. Liu et al. *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692, 2019.
13. Yang et al. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024.

Full experimental results are in the [paper][paper].

## Installation

```bash
git clone https://github.com/xiyuanyang45/Optimizer-Aware-Kernels.git
cd Optimizer-Aware-Kernels
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.8, Transformers 4.56, on a single GPU.
GLUE is downloaded automatically on first run.

Every run has the same shape: pick a **task**, a **backbone**, a **method**,
the number of finetuning examples `n`, and the **seeds** to average over.

| Flag | Meaning | Options |
|---|---|---|
| `--task_name` | GLUE task | `sst2`, `cola`, `mnli`, `qqp`, `mrpc`, `rte` |
| `--model_name` | backbone | `roberta-base`, `Qwen/Qwen2.5-0.5B`, any HF sequence-classification checkpoint with a scope defined in `oak/models.py` |
| `--method` | kernel | see [Methods](#methods) |
| `--train_set_size` | `n`, the number of labelled finetuning examples | any; the paper uses 8, 16, 32, 64 |
| `--seed` | seeds to run and average over | **required** — pick your own |

`--seed` is required on purpose. At `n=8` the seed decides *which* eight
examples you get, and that choice dominates the variance, so a single seed
tells you very little. Pass three or more.

## Running examples

### The two baselines

**Baseline 1 — `ntk`: the standard empirical NTK.** No preconditioning at
all; the transform is the identity. This is the kernel as the NTK
literature defines it, and it is what OAK is an extension of. Use it to see
how much the optimizer-awareness is actually buying.

```bash
python run_oak.py --method ntk \
  --model_name roberta-base --task_name sst2 --train_set_size 16 --seed 1 2 3
```

**Baseline 2 — `signgd-ntk`: the SignGD heuristic** of Malladi et al. [3].
Takes `sign(J)`, on the argument that Adam behaves like signSGD. It keeps
the direction of each coordinate but forces an identical step size
everywhere — the stronger of the two baselines, and the one OAK is really
competing with.

```bash
python run_oak.py --method signgd-ntk \
  --model_name roberta-base --task_name sst2 --train_set_size 16 --seed 1 2 3
```

Neither baseline has any hyperparameters — both are fully determined by the
task, backbone, `n`, and seeds.

### OAK

The method itself has no hyperparameters. What it does have are the
hyperparameters *of the optimizer being modelled*, which you should tune —
see [Hyperparameters](#hyperparameters-you-need-to-tune).

**OAK(Adam)** — the main method. `β₁` and `β₂` are Adam's own moment
coefficients:

```bash
python run_oak.py --method oak-adam \
  --model_name roberta-base --task_name sst2 --train_set_size 16 --seed 1 2 3 \
  --beta1 0.95 --beta2 0.999
```

**OAK(AdamW)** — same, plus AdamW's decoupled weight decay, which enters
the preconditioned feature as an additive `λ·θ₀` term:

```bash
python run_oak.py --method oak-adamw \
  --model_name roberta-base --task_name mnli --train_set_size 32 --seed 1 2 3 \
  --beta1 0.95 --beta2 0.999 --weight_decay 0.01
```

**OAK(Muon)** — the structurally different one. Muon does not act
coordinate-wise: it orthogonalizes each weight *matrix* through a
Newton-Schulz iteration, so the transform slices the Jacobian back into
per-parameter blocks. `--muon_scale_factor` is the Moonlight per-matrix
rescale `α·sqrt(max(d_in, d_out))`, and `--muon_aux_mode` decides what
happens to 1-D parameters (biases, LayerNorm gains), which have no matrix
to orthogonalize:

```bash
python run_oak.py --method oak-muon \
  --model_name roberta-base --task_name sst2 --train_set_size 16 --seed 1 2 3 \
  --muon_momentum 0.95 --muon_scale_factor 0.05 --muon_aux_mode sgdm
```

**OAK(AdaGrad)** — second-moment rescaling only, no momentum. Useful as a
component check: it isolates how much of OAK's benefit comes from `v̂₀`
rather than `m̂₀`:

```bash
python run_oak.py --method oak-adagrad \
  --model_name roberta-base --task_name cola --train_set_size 64 --seed 1 2 3
```

**OAK(SGDM)** — the mirror image: momentum only, no variance rescaling.

```bash
python run_oak.py --method oak-sgdm \
  --model_name roberta-base --task_name cola --train_set_size 64 --seed 1 2 3 \
  --beta1 0.9
```

### Other backbones and tasks

The same commands work on the decoder-only backbone — just swap
`--model_name`:

```bash
python run_oak.py --method oak-adam \
  --model_name Qwen/Qwen2.5-0.5B --task_name qqp --train_set_size 32 --seed 1 2 3 \
  --beta1 0.99 --beta2 0.99
```

A sentence-pair task at the smallest data size, comparing a baseline
against OAK back to back:

```bash
python run_oak.py --method signgd-ntk \
  --model_name Qwen/Qwen2.5-0.5B --task_name mrpc --train_set_size 8 --seed 1 2 3

python run_oak.py --method oak-muon \
  --model_name Qwen/Qwen2.5-0.5B --task_name mrpc --train_set_size 8 --seed 1 2 3 \
  --muon_momentum 0.95 --muon_scale_factor 0.05 --muon_aux_mode sgdm
```

### Reading the output

Each run ends with a summary and a machine-readable line you can grep when
scripting a sweep of your own:

```
Model          : roberta-base
Dataset        : GLUE/SST2
Method         : oak-adam
Train set size : 16
Runs (seeds)   : 3  [1, 2, 3]
----------------------------------------------------
Accuracy       : 0.6439 ± 0.0818   (64.39 ± 8.18)
====================================================
FINAL_ACCURACY 0.6439 0.0818
```

To build a table, run one command per cell and collect the
`FINAL_ACCURACY` lines. Each cell is roughly a minute on one modern GPU for
RoBERTa-base and a few minutes for Qwen2.5-0.5B.

## Methods

```bash
python run_oak.py --list-kernels
```

| `--method` | Transform applied to the Jacobian | Hyperparameters to tune |
|---|---|---|
| `ntk` | identity (standard eNTK) | — |
| `signgd-ntk` | `sign(J)` | — |
| `biclip-ntk` | clamp `\|J\|` into `[lower, upper]` | `--biclip_upper`, `--biclip_lower` |
| `oak-adam` | Adam update using `(m̂₀, v̂₀)` | `--beta1`, `--beta2` |
| `oak-adamw` | Adam update + decoupled decay `λ·θ₀` | `--beta1`, `--beta2`, `--weight_decay` |
| `oak-adagrad` | `J / (sqrt(v̂₀) + ε)` | — |
| `oak-sgdm` | `β·m̂₀ + (1-β)·J` | `--beta1` |
| `oak-muon` | Newton-Schulz orthogonalization per weight matrix | `--muon_momentum`, `--muon_scale_factor`, `--muon_aux_mode` |

Older method names (`sgd-ntk`, `adam-ntk`, `adamw-ntk`, `muon-ntk`, …) are
accepted as aliases.

## Hyperparameters you need to tune

**OAK has no hyperparameters of its own.** It inherits those of whichever
optimizer you are modelling, and they do need tuning — the right values are
task-, backbone-, and `n`-dependent, and the paper selects them per cell.
Expect to run a small search rather than trusting the defaults.

Concretely, for `oak-adam` both moment coefficients matter and should be
searched together:

```bash
for b1 in 0.95 0.99; do
  for b2 in 0.9 0.99 0.999; do
    python run_oak.py --method oak-adam \
      --model_name roberta-base --task_name mnli --train_set_size 16 --seed 1 2 3 \
      --beta1 "$b1" --beta2 "$b2"
  done
done
```

For `oak-muon` the ones that move the result are `--muon_momentum`, the
per-matrix rescale `--muon_scale_factor` (this one matters most — values
well below the Moonlight default of 0.2 are often better), and
`--muon_aux_mode`. For `oak-adamw`, `--weight_decay` on top of the two
betas. `oak-sgdm` has only `--beta1`. `ntk` and `signgd-ntk` have none.

Two settings are easy to overlook because they are not "hyperparameters" in
the usual sense, but they do change the numbers:

- **`--val_set_size`** (default 512) sets the evaluation subset, so it must
  be held fixed across anything you intend to compare.
- **`--head_init`** controls the classification head's random
  initialization, which is part of `θ₀`. The default `paper` reproduces the
  RNG state the published runs used; `seeded` makes it depend only on
  `--seed`. See `oak/models.py:align_head_init_rng`.

`--kernel_chunk_size` is the exception: it trades peak memory against speed
and never changes results. Lower it if you hit OOM.

## Adding your own optimizer

One decorated function in `oak/kernels.py`. Write the optimizer's update
rule with the estimated moments standing in for its running state:

```python
from oak.kernels import register_kernel

@register_kernel("oak-rmsprop", needs_moments=True,
                 summary="OAK(RMSProp) — second-moment rescaling with decay.")
def _oak_rmsprop(ctx, args):
    """RMSProp: divide by a decayed root second moment."""
    v = ctx.per_class(ctx.v_flat)          # tile [D] -> [num_labels * D]
    alpha, eps = args.beta2, args.eps

    def transform(J):
        v_j = alpha * v + (1.0 - alpha) * J.pow(2)
        return J / (v_j.sqrt() + eps)

    return transform
```

That is the whole change: `--method oak-rmsprop` now works and appears in
`--list-kernels`. The builder runs once per run, after preconditioner
estimation, and returns the per-chunk transform (return `None` for the
identity).

What the context gives you:

| | |
|---|---|
| `ctx.m_flat`, `ctx.v_flat` | estimated `m̂₀`, `v̂₀`, flat `[D]` — needs `needs_moments=True` |
| `ctx.per_class(x)` | tile a `[D]` statistic to the Jacobian's `[num_labels * D]` layout |
| `ctx.theta0`, `ctx.theta0_flat` | pretrained parameters, for decay-style terms |
| `ctx.param_info` | `[(name, shape, numel)]` — for structure-aware kernels |
| `ctx.m_per_param` | first moment in parameter shapes — needs `per_param_moments=True` |
| `ctx.num_labels` | number of classes |

Set `needs_moments=False` if your kernel does not need them and the
estimation pass is skipped entirely. Add any new CLI hyperparameters to
`run_oak.py`. See `oak/muon.py` for a structure-aware example, and
`AGENTS.md` for the layout invariants you must respect.

## Adding your own backbone

Any HuggingFace checkpoint that loads under
`AutoModelForSequenceClassification` works. The one thing the code cannot
guess is **which parameters the Jacobian should be taken over**, so add an
entry to `TRAINABLE_SCOPES` in `oak/models.py` — a model-name prefix mapped
to a predicate over parameter names:

```python
TRAINABLE_SCOPES = {
    ...
    "bert": lambda config: (
        lambda name: "classifier" in name
        or "pooler" in name
        or f"encoder.layer.{config.num_hidden_layers - 1}" in name
    ),
}
```

`--model_name bert-base-uncased` then works. The prefix is matched against
the model name and against the part after any `/`, so `"Qwen"` covers
`Qwen/Qwen2.5-0.5B`.

To find the right names, print them:

```bash
python -c "
from transformers import AutoModelForSequenceClassification as M
m = M.from_pretrained('bert-base-uncased', num_labels=2)
print([n for n, _ in m.named_parameters()][-12:])"
```

Two things to get right:

- **Include the whole head, not just the final projection.** The scope
  should cover every randomly-initialized parameter between the last
  transformer block and the logits. For BERT that means the `pooler` as
  well as the `classifier`, which is the counterpart of the dense layer
  inside RoBERTa's classification head — miss it and part of the head is
  frozen at its random initialization.
- **Keep the scope to one block.** Cost is what limits this: the explicit
  per-sample Jacobian is `num_labels × D` floats per sample, so widening
  `D` grows both time and memory linearly. Last block plus head is around
  7.7M parameters for a base-sized encoder, which is the working point
  everything here is tuned for.

Decoder-only checkpoints need no extra work — the pad token is aliased to
EOS and mirrored into the config automatically (`oak/models.py`).

## Repository structure

```
run_oak.py                CLI entry point
oak/
  kernels.py              kernel registry + every transform except Muon
  muon.py                 OAK(Muon): Newton-Schulz orthogonalization
  preconditioner.py       estimates m̂₀ / v̂₀
  jacobian.py             per-sample Jacobians; builds the kernel matrix
  regression.py           kernel ridge regression
  models.py               backbone loading; trainable parameter scope
  data.py                 GLUE loading; stratified few-shot subsets
  experiment.py           per-seed driver
```

`AGENTS.md` documents the same structure for coding agents, including the
layout invariants that will silently corrupt results if broken.

A note on scope: the Jacobian is taken with respect to the **last
transformer block plus the classification head**, everything below frozen.
Explicit per-sample Jacobians over a full model would be hundreds of
gigabytes; this follows standard practice in the eNTK literature.

## Citation

```bibtex
@inproceedings{yang2026preconditioning,
  title     = {Preconditioning Neural Tangent Kernel for Adaptive Optimization},
  author    = {Yang, Xiyuan and Bao, Wenxuan and Tieu, Katherine and He, Jingrui},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026},
  publisher = {PMLR}
}
```

## Contact

Questions, bugs, and requests for a kernel variant are all welcome — open
an issue, or reach out directly.

**Xiyuan Yang** — [xiyuany4@illinois.edu](mailto:xiyuany4@illinois.edu)
University of Illinois Urbana-Champaign

## License

MIT — see [LICENSE](LICENSE).
