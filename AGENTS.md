# AGENTS.md — orientation for coding agents

Reading guide for this repository: what each file is for, which invariants
will silently corrupt results if broken, and where to make common changes.

If you only read one thing: **the only difference between every method in
this repo is a single function that transforms a Jacobian.** Everything
else — data, Jacobians, kernel matrix, regression — is shared and
method-agnostic.

## What this code computes

Given a pretrained model, a handful of labelled examples, and a choice of
optimizer, it predicts what finetuning *would* produce, without finetuning.
It does this by building a kernel and running kernel ridge regression:

```
K[i, j] = < J(a_i) , T( J(b_j) ) >
```

`J` is the per-sample Jacobian of the model's logits w.r.t. the trainable
parameters. `T` is the transform. `T = identity` gives the standard
empirical NTK; each OAK variant sets `T` to an adaptive optimizer's update
rule, using preconditioner statistics estimated in one pass over the
finetuning set.

## Layout

```
run_oak.py                CLI. Argument definitions live here and nowhere else.
oak/
  kernels.py              THE CORE. Kernel registry + every transform except Muon.
  muon.py                 OAK(Muon): Newton-Schulz orthogonalization. Registers itself.
  preconditioner.py       Estimates m_hat_0 / v_hat_0 (Algorithm 1, PreconditionerEstimation).
  jacobian.py             Per-sample Jacobians; builds the kernel matrix. Optimizer-agnostic.
  regression.py           Kernel ridge regression + accuracy. Shared by all methods.
  models.py               Backbone loading; picks the trainable parameter scope.
  data.py                 GLUE loading; stratified few-shot subsets.
  experiment.py           Driver that wires the above together, per seed.
```

There is deliberately no sweep tooling: one invocation is one
(method, task, backbone, n) cell, and callers script their own loops over
the `FINAL_ACCURACY` line each run prints.

Dependency direction is strictly one-way:
`experiment.py` -> {`data`, `models`, `preconditioner`, `jacobian`, `regression`, `kernels`}
and `kernels.py` -> `muon.py` (import at the bottom, for registration only).
Nothing imports `experiment.py`.

## The registry

`oak/kernels.py` holds a name -> `KernelSpec` registry. A kernel is added by
decorating a builder:

```python
@register_kernel("oak-myopt", needs_moments=True, summary="...")
def _my_kernel(ctx, args):
    m = ctx.per_class(ctx.m_flat)
    def transform(J):
        return ...          # J -> preconditioned J
    return transform
```

- The builder runs **once per run**, after preconditioner estimation.
- It returns the per-chunk transform, or `None` for the identity.
- `needs_moments=True` triggers the estimation pass and fills
  `ctx.m_flat` / `ctx.v_flat`. Leave it `False` if the kernel does not need
  them — it costs a full pass over the data.
- `per_param_moments=True` additionally fills `ctx.m_per_param` with the
  first moment in original parameter shapes. Only structure-aware kernels
  (Muon) need this.
- `aliases=(...)` keeps older CLI names working.

`--method` accepts every canonical name and alias; `--list-kernels` prints
them. New kernels appear in both automatically — there is no second place
to register a method.

## Invariants that will silently corrupt results

These do not raise. They produce plausible, wrong numbers.

1. **Jacobian layout.** A chunk is `[chunk, num_labels * D]`: per-class
   Jacobians are concatenated along the last axis, in `param_info` order.
   Preconditioner statistics are `[D]` (they come from the *loss* gradient,
   which has no class axis). Always tile them with `ctx.per_class(...)`
   before combining. Reshaping to `[chunk, num_labels, D]` — which
   `oak/muon.py` does — must use exactly this order.

2. **Parameter ordering.** The flatten order of the Jacobian, of
   `param_info`, and of the moment vectors all derive from
   `model.named_parameters()` order, preserved through the `trainable` dict.
   Do not sort, filter, or rebuild that dict anywhere downstream.

3. **Which side is transformed.** `compute_kernel` applies the transform to
   the **right-hand (column)** argument only, and both call sites pass the
   *training* subset on the right — so the kernel reads as
   `K(query, support)` with the support side preconditioned. Which side
   carries the transform is a convention; what matters is that both
   matrices agree. Swapping it defines a different kernel and changes every
   result.

4. **Head-init RNG.** The classification head is randomly initialized, so it
   is part of `theta_0`. `models.align_head_init_rng` loads and discards a
   3-label model purely to consume RNG the way the original implementation
   did. It looks like dead code. It is not — deleting it shifts accuracy by
   a point or two. `--head_init seeded` is the opt-out.

5. **Stratified sampling.** At `n=8` with three classes, an unstratified
   draw can miss a class entirely. `data._stratified_indices` exists for
   that reason; do not replace it with a plain random draw.

## Where to make common changes

| Task | File | Notes |
|---|---|---|
| Add an optimizer kernel | `oak/kernels.py` | One decorated function. Add CLI hyperparameters to `run_oak.py`. |
| Add a backbone | `oak/models.py` | One entry in `TRAINABLE_SCOPES` naming the last block + head. |
| Add a dataset/task | `oak/data.py` | One entry in `GLUE_TASKS`; non-GLUE needs a new loader. |
| Change the regression | `oak/regression.py` | Affects every method equally; `RIDGE_ALPHA` is there. |
| Change memory behaviour | `oak/jacobian.py` | `--kernel_chunk_size` only affects peak memory, never results. |

## Testing a change

There is no test suite. The check that matters is that a change does not
move numbers it should not:

```bash
# pick any fixed configuration -- the seed value is arbitrary, it just has to
# be the same before and after -- and compare the number
python run_oak.py --method oak-adam --task_name sst2 --train_set_size 8 \
                  --val_set_size 512 --seed 0 --beta1 0.95 --beta2 0.999
```

Runs are deterministic given the seed, so a refactor that changes nothing
semantically must reproduce `FINAL_ACCURACY` exactly. If it does not, one of
the five invariants above was broken. Check the same configuration on both
backbones (`roberta-base` and `Qwen/Qwen2.5-0.5B`) and on a 3-class task
(`mnli`) — several of the layout bugs only appear when `num_labels != 2`.

## Cost

`n <= 64`, so the finetuning set is tiny; cost is dominated by per-sample
Jacobians over the evaluation subset (`--val_set_size`, default 512). On one
modern GPU a cell is roughly a minute for RoBERTa-base and a few minutes for
Qwen2.5-0.5B. Reduce `--val_set_size` when iterating; keep it fixed when
comparing numbers.
