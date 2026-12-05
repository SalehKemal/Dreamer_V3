# Optimization notes (`optimize` branch)

This branch has two parts:

* **Part 1: speed, same algorithm** (commits `8f4247f`, `df313a4`). Every change
  is either numerically equivalent to `main` (checked, see "Verification") or an
  explicit, config-switchable choice that matches what the official JAX
  implementation does (bf16 compute, non-deterministic cuDNN). **2.1x faster.**
* **Part 2: JAX fidelity** (commits `007816a`, `f680ecd`, `5a631a1`, `1633bf5`).
  Fixes the 8 places where the port differed from `danijar/dreamerv3`. These
  *do* change the algorithm, and also make it faster again (block GRU).
  **3.1x faster than `main` in total.** See "Part 2" and the cartpole comparison
  at the end.

To get only Part 1, check out `df313a4`.

## Results

Measured on an RTX 4070 Laptop GPU (8 GB), PyTorch 2.10, cartpole-swingup
pixels, the repo's `config.yaml` (batch 16 x 64, imagination 15, units 256).
`python bench.py` fills the replay buffers with synthetic data and times full
gradient steps (sampling + world model + actor + critic), after compile warm-up.

| version | ms / gradient step | grad steps / s | speedup |
|---|---|---|---|
| `main` | 337 | 2.97 | 1.0x |
| `optimize`, fp32, deterministic cuDNN | 286 | 3.50 | 1.18x |
| `optimize`, fp32 | 280 | 3.57 | 1.20x |
| **`optimize` Part 1, bf16 (default)** | **158** | **6.31** | **2.13x** |
| **`optimize` Part 2 (JAX fixes), bf16** | **110** | **9.12** | **3.07x** |

Laptop GPU clocks drift with temperature, so absolute numbers move by ~10%
between runs. Run back to back on a warm GPU, the ratio is the same:
`main` 384 ms vs `optimize` (bf16) 180 ms, **2.13x**. Peak GPU memory: 2.2 GB
(`main`) vs 2.4 GB (bf16) / 3.3 GB (fp32 with `cudnn.benchmark`).

So a run of a given length should take **less than half the wall-clock time**
after Part 1, and **about a third** after Part 2. Part 2 is faster because JAX's
block-diagonal GRU has 4.3M weights instead of 15.7M in the layer that dominated
the step. Peak GPU memory after Part 2: 1.3 GB.

With `Replay_Ratio: 512` the loop runs ~2 gradient steps per vectorised env
step, so wall-clock training time scales almost exactly with the learner speed.
Env stepping is about 1% of the run time, so it was only fixed, not tuned
(1400-1750 env steps/s on both branches; that measurement is noisy on this laptop).

## What changed and why

### 1. Optimizer (`optimizer.py`): no host syncs, fused kernels
`LaProp.step` did `if grad_norm > max_norm:` for each of the ~60 parameter
tensors. Comparing a GPU tensor in a Python `if` copies it to the CPU and
**blocks until the GPU catches up**, so every step had ~60 (world model) + ~20
(actor/critic) pipeline stalls. It also allocated `torch.tensor(pmin)` per param.

Now: AGC uses `torch.where(g > max, max/(g+1e-6), 1)` (the same formula, no
branch), and the LaProp moment updates use `torch._foreach_*` ops, which run all
parameters in a few fused kernels. The update itself is unchanged.

### 2. Removed hidden GPU->CPU syncs everywhere else
* **`torch.distributions` argument validation** is on by default and each check
  (`scale > 0`, `probs on simplex`, ...) is a sync. Disabled globally in
  `networks.py`, since our parameters are valid by construction.
* **Categorical latents** (`Prior_nn`, `Posterior_nn`): replaced
  `Independent(OneHotCategoricalStraightThrough(...)).rsample()` with the same
  three steps written out (`multinomial` -> one-hot -> `+ probs - sg(probs)`).
  Same RNG calls, same values, same gradient, and it compiles cleanly.
* **KL loss**: `kl_divergence(Categorical, Categorical)` does boolean-mask
  indexing (`t[q.probs == 0] = inf`), which is a sync. Written out directly as
  `sum p_post * (log p_post - log p_prior)` over classes and latents.
* **Continue loss**: `-Bernoulli(logits).log_prob(t)` ->
  `binary_cross_entropy_with_logits` (identical value).
* **Metrics**: 11 `.item()` calls per gradient step (each a sync). Losses are
  now stacked into one small GPU tensor per step and moved to the CPU every
  `log_every` steps with a single copy. `world_metrics` / `behaviour_metrics`
  have the same format as before; they are flushed before every evaluation,
  plot, and checkpoint.

### 3. One compiled graph for the whole world-model loss (`world_model.py`)
Before, only `train_rollout` was compiled; the decoder, KL, reward, and continue
losses ran eagerly. `World_model.compute_loss` now runs encoder -> 64-step RSSM
-> decoder -> all heads and losses inside one `torch.compile` graph, so Inductor
fuses the elementwise work (norms, activations, gates, softmaxes, losses) across
the whole thing. The initial-state tensors for episode boundaries are built once
instead of on every one of the 64 steps.

The first run compiles for a few minutes. Inductor caches the result on disk,
so later runs start in under a minute.

### 4. Imagination without an unused autograd graph (`agent.py`)
`imagine_traj` built a full autograd graph through 15 steps of the 2048-unit GRU
and the prior, but the imagined states are `.detach()`ed before any loss. The
only gradient used is the actor's log-prob and entropy, taken at **detached**
states with **detached** actions. Now:
1. roll out world model + action sampling under `no_grad` (same RNG calls in the
   same order, so the same trajectories);
2. score all H+1 states with the actor in **one** batched call with gradients.

Gradients are mathematically identical and the graph is much smaller.

### 5. Tensor-core-friendly GRU matmul (`networks.py`, `rnn`); superseded by Part 2
The GRU input `[h, z, a]` is 2048 + 512 + 1 = 2561 wide. cuBLAS can't use tensor
cores for a non-multiple-of-8 inner dimension, so this, the largest matmul in
the model (2561 x 6144, run 64x forward + backward per step), fell back to slow
SIMT kernels (`cutlass_80_simt_sgemm` was ~11% of GPU time). The input and the
weight are now zero-padded to 2568. The padded columns always multiply zeros, so
they never affect the output or receive gradient. Init is copied from an
unpadded layer (`skip_init` avoids consuming extra RNG, so every other layer gets
exactly the same init as on `main`). Load hooks pad old checkpoints
automatically: a checkpoint saved by `main` (weights **and** LaProp optimizer
state) loads and resumes training on this branch (tested).

### 6. Replay sampling (`agent.sample_buffers`, `utils.ReplayBuffer`)
* Images used to be converted to **float32 on the CPU** and sent to the GPU
  (16x64x3x64x64x4 B = 50 MB per batch). They now go over as **uint8** (12.6 MB);
  the encoder and decoder loss already do `float()/255` on the GPU.
* Fancy-indexing a pinned tensor returns *unpinned* memory, so the old
  `non_blocking=True` copies were actually synchronous. Each field is now
  gathered with `index_select(out=...)` straight into a reusable **pinned**
  staging buffer and sent in one async copy per field (instead of 8 fields x 4
  buffers). The same indices are drawn with the same RNG calls as `sample_OQ`.
* `write_back_states` uses `index_copy_` on flattened indices.

### 7. Smaller things
* `bin_sum` / `twohot`: the 255 bins were rebuilt (`linspace` + `exp`, in float64
  on the GPU) on every call; now cached once per device. `bin_sum` runs in
  float32 using the JAX `TwoHot.pred` trick: add each negative bin to its mirrored
  positive bin **before** summing, so a symmetric distribution gives exactly 0
  (a plain float32 sum over bins of +-4.8e8 does not cancel, which is presumably
  why the original used float64).
* Target-critic EMA: per-parameter Python loop -> two `_foreach` kernels.
* Percentile normalizer: one `torch.quantile` call for both percentiles.
* `ChannelLayerNorm`: `torch.var_mean` (one pass) + `rsqrt`.

### 8. Config switches (`config.yaml`)
* `precision: bf16` (default) runs matmuls/convs under `torch.autocast(bfloat16)`.
  The **JAX DreamerV3 default is also bfloat16 compute** (`jax.compute_dtype:
  bfloat16`). As in JAX, norms, softmaxes, distributions, losses, the recurrent
  state, and the optimizer stay in float32. `precision: fp32` restores full
  float32.
* `deterministic: false` (default) sets `cudnn.benchmark=True`, letting cuDNN pick
  the fastest conv algorithms. `main` forced `cudnn.deterministic=True`. Set it
  to `true` if you need bit-reproducible runs.
* `log_every` (already in the config, previously unused) sets how often metrics
  are copied to the CPU.

### 9. Bug fixes found along the way
* **Env workers crashed on start** with the GL backend in this repo (see the
  first commit): workers are now started with `spawn`, and `Dreamer_main.py`
  uses `os.environ.setdefault("MUJOCO_GL", "egl")` instead of overwriting it with
  `glfw` (your `run.sh` sets `egl`, but `Dreamer_main.py` replaced it).
* `forward_step` built the initial state with `num_envs` rows even when called
  for a subset of envs (the "store terminal step for finished envs" branch).
  With 4 envs, if 2 or 3 finish on the same step, `(1-is_start)*prev + is_start*init`
  fails to broadcast. It only worked so far because seeded cartpole envs all
  end together.
* `evaluate` used `num_envs` instead of `eval_envs` for `is_start`.
* `Posterior_nn.inital_state` hard-coded `device='cuda'`.
* `worker()` never closed its env (`env.env.close` without `()`).

Not changed, just noted: in `Dreamer_main.main()` the step milestones don't
include the warm-up (`batch_size*batch_length*action_repeat` = 2048 env steps),
so a `steps_to_train` smaller than that trains 0 steps. Harmless at 1M.

Also tested end to end with real cartpole envs: warm-up -> env sampling ->
training -> evaluation + video -> checkpoint save -> reload.

## Verification
`main` and `optimize` were each run for 20 full gradient steps from the same
seed, in eager fp32 with TF32 off and deterministic cuDNN, on the same synthetic
replay data. Compared: every world/behaviour loss at every step, the parameter
norms of world model / actor / critic / target critic after 20 steps, and the
latents written back into the replay buffer.

* `main` vs `main`: bit-identical (so the comparison is meaningful).
* `main` vs `optimize`: every loss and every parameter norm agrees to <= 1.2e-6
  relative (float rounding from reordered sums). Write-back latents are identical.
  The only larger *relative* differences are in quantities that are almost
  exactly zero at initialisation (advantage mean ~1e-6, return percentile ~1e-8),
  where the absolute difference is ~1e-9.

bf16 changes numerics by design (same as JAX). That was checked separately by
training 300 gradient steps in fp32 and in bf16 from the same seed on the same
(structured, learnable) synthetic replay data. Mean losses over steps 250-300:

| loss | fp32 | bf16 |
|---|---|---|
| recon | 25.68 | 25.69 |
| reward | 2.769 | 2.769 |
| dyn / rep KL | 1.028 | 1.029 |
| critic | 5.139 | 5.137 |
| actor | 1.1355 | 1.1352 |
| entropy | 1.406 | 1.404 |

All curves track within ~0.5% for the whole run. This is a numerical sanity
check, not a learning-performance claim: confirm with a real cartpole run before
relying on bf16 for thesis results (or set `precision: fp32`, still 1.2x faster).

## Tried and not kept
* `channels_last` (NHWC) for the conv encoder/decoder: removes cuDNN's layout
  transposes, but was ~6% *slower* end to end on this GPU/PyTorch, so it was
  reverted.

## Part 2: JAX-fidelity fixes
Checked against `danijar/dreamerv3` (main branch: `agent.py`, `rssm.py`,
`configs.yaml`, `embodied/jax/opt.py`, `nets.py`). Each item below describes what
`main` did; all 8 are now fixed. Commits:

* `007816a`: #4 block GRU, #6 conv norm, #8 encoder scaling and RMSNorm formula
* `f680ecd`: #5 optimizer bias correction
* `5a631a1`: #1, #2, #3 imagination losses
* `1633bf5`: #7 replay value loss, plus one joint update of world model, actor
  and critic from a single summed loss (as JAX does; before, the world model
  stepped first and imagination then used the updated model)
* `958f179`: exact `is_last` flag for the replay value loss. The buffer now stores
  it (1 on the terminal step written when an env finishes), instead of inferring
  `last[t]` from `is_start[t+1]`, which was unknown for the final step of each
  sampled window. On real cartpole data the stored flag equals `is_start[t+1]`
  wherever that was defined. Speed unchanged (107.6 ms/step).

Checkpoints from before `007816a` no longer load (the GRU changed). The metric
dictionaries gain a `Repval loss` entry.

What `main` did, in rough order of likely impact:

1. **λ-return indexing is off by one.** JAX: `R_t = r_{t+1} + γ c_{t+1}((1-λ) V_{t+1} + λ R_{t+1})`,
   giving H returns for H+1 states. `loss.lamda_return` uses `r_t, c_t, V_t`, so
   each return bootstraps from the *current* state's value and reward.
2. **Advantage baseline.** JAX (config `slowtar: False`): `adv = (R - V_critic)/scale`.
   Here `adv = (R - V_target_critic)/scale`. The slow critic is only meant for
   the critic's regulariser term (which you do have).
3. **No continuation/discount weighting** of the actor and critic losses. JAX
   multiplies both by `sg(cumprod(con))` (con = predicted continue probability,
   with `con *= 1 - 1/horizon`), and drops the last imagined step. Here all H+1
   steps are weighted 1 and the continue head is thresholded to a hard 0/1 mask.
4. **RSSM core.** JAX projects deter, stoch, and action separately (Linear+Norm+SiLU
   to `hidden=256` each), normalises the action by `max(1,|a|)`, then uses
   **block-diagonal** linears with 8 blocks, and puts no norm on the gate
   pre-activations. Here one dense 2561->6144 layer with an RMSNorm on the gates.
   Besides fidelity, the block-diagonal version has ~3.6x fewer GRU weights (4.3M vs 15.7M), and
   this layer is the single biggest cost on the GPU (batch 16 makes it bandwidth
   bound).
5. **Optimizer bias correction.** JAX's `scale_by_rms` and `scale_by_momentum`
   are both bias-corrected (optax `bias_correction`). `LaProp` here has none.
   With eps=1e-20 the uncorrected second moment makes the first steps much larger
   than in JAX (partly hidden by the 1000-step warm-up).
6. **Conv norm axis.** JAX normalises conv features over the **channel** axis per
   pixel (RMS, eps 1e-4). `ChannelLayerNorm` normalises each channel over **H x W**
   (an instance norm) with mean subtraction.
7. **Replay value loss** (`repval`, scale 0.3, gradients into the world model) is
   missing.
8. Minor: encoder input is `x/255` (JAX: `x/255 - 0.5`); RMSNorm is
   `x/(rms+eps)` (JAX: `x*rsqrt(mean(x^2)+eps)`, eps 1e-4).

Still not identical to JAX (small): the learned initial recurrent state
(`tanh` of a trained parameter; the current JAX code starts from zeros, while the
first DreamerV3 release had this learned start as an option). It only affects the
first step of each episode.

Already matching JAX before: loss scales (dyn 1.0, rep 0.1), free nats 1, unimix 1%,
symexp two-hot bins, AGC 0.3 / pmin 1e-3, lr 4e-5, eps 1e-20, warm-up 1000,
percentile return normalisation (5/95, rate 0.01, limit 1), entropy 3e-4,
slow-critic regulariser, size-12M dimensions.

## Cartpole-swingup comparison: before vs after the JAX fixes
One run each of dm_control `cartpole_swingup`, 100k env steps (25k gradient steps,
train ratio as in config.yaml), seed 24, bf16, same machine (RTX 4070 Laptop), run
back to back. "Before" is commit `df313a4` (speed-ups only); "after" is `1633bf5`
(speed-ups + JAX fixes). Each eval point is the mean of the eval episodes; wall-clock
includes env stepping, evaluation and the one-time `torch.compile`.

| env steps | before: return | after: return |
|---:|---:|---:|
| 10k  |  75 |  75 |
| 20k  | 178 | 167 |
| 30k  | 130 | 218 |
| 40k  | 160 | 295 |
| 50k  | 218 | 350 |
| 60k  | 330 | 418 |
| 70k  | 331 | 389 |
| 80k  | 387 | 568 |
| 90k  | 415 | 570 |
| 100k | 521 | 741 |

| | before | after |
|---|---:|---:|
| final return (100k) | 521 ± 20 | **741 ± 3** |
| mean of last 5 evals (84k–100k) | 483 | **601** |
| first eval ≥ 300 | 62k steps / 43 min | **38k steps / 18 min** |
| first eval ≥ 500 | 98k steps / 68 min | **74k steps / 36 min** |
| total wall-clock | 70.9 min | **50.3 min** |
| wall-clock per 1000 grad steps | 170 s | **120 s** |

Reading this: the fixed version learns faster per env step and finishes the
same budget in 29% less time (the block GRU is smaller and cheaper than the dense
one). Both curves still rise at 100k; the published DreamerV3 reaches ~800+ on this
task with more steps. Caveat: one seed per variant, so differences of ~50 return at
a single eval point are within noise; the gap in time-to-threshold and in the last-5
average is the more reliable signal. Run logs, plots, checkpoints and eval videos are in
`~/Downloads/Research/dreamer_runs/{prefix,jaxfix}/` (not committed).

## How to reproduce
```bash
python bench.py                       # bf16, as in config.yaml
python bench.py --precision fp32      # full float32
python bench.py --deterministic 1     # deterministic cuDNN
```
