# Spinor Loop Transformer: replication attempt (2026-12-30)

Paper: "From Non-Local Open Spinor Dynamics to the Looped Transformer" (Gemini Neon / Korobochka, github.com/evaccorp/spinor_loop_transformer).
It says itself that it's an LLM-generated draft and makes no validity claims. The repo has the README and the PDF only: no code, no data, no checkpoints.

## Short answer

The main claim **did not reproduce**: the "spinor" model did not beat the standard looped model at the training length.
Two side claims did reproduce, and neither needs the spinor physics:
1. A simple learned distance decay in attention (the paper's "Abelian" variant, basically ALiBi plus RoPE) gives stable 16x zero-shot context extension. Plain RoPE breaks down.
2. Huginn-style random-depth training makes extra loops harmless. It doesn't make them helpful, though.

The optimizer (MP-2S) on its own improved the standard model by about as much as the paper's whole claimed 4K gain. The paper itself flags this confound.

## What was run

The paper's 9.8M looped byte model was rebuilt from Sec. 10.2: D=384, 6 heads, 4-byte patches, 1 prelude + 3-block core looped R=3 + 1 coda, 11 stages.
Training was 1.0 GiB (16,384 steps x 16 x 4,096 bytes), WSD lr 1.5e-3, seed 42. Each run used one H100 on Modal.

The data differs from the paper because theirs is private. We trained and validated on FineWeb-Edu, with a disjoint FineWeb-Edu "primary" holdout. The long holdout was PG19 test books, 18 MB.
Absolute bpc numbers therefore can't be compared with the paper. Only differences between arms are meaningful.
Evaluation followed the paper: 1 MiB of strided windows at each length.

| Arm | What changes vs. E0 | Paper analogue |
|---|---|---|
| e0 | paper's control: sandwich RMSNorm, QK-RMSNorm, RoPE, SwiGLU, AdamW, fixed R=3 | E0 |
| e0_mp2s | optimizer only: MP-2S (Sec. 8, implemented from the equations) | the "E0+MP-2S" check the paper left out |
| e0_damp | attention only: unit-sphere q/k, learned temperature, octave rotary ladders, 2 NoPE heads, learned per-head decay | E4's attention (eta=0) |
| e0_huginn | Huginn training only (r_pre ~ U{0..5} detached + 2 BPTT loops, post-prelude anchor) | rule 7.3(iv) |
| sph_huginn | sphere residual (no norms) + pure bilinear FFN + damped attention + Huginn + MP-2S | E2_huginn (headline) |
| sph, e0_all | stopped at ~60-65% (Modal spending limit), no results | E2 / combination control |

## Results (bits per byte, lower is better)

Primary holdout, R=3:

| Arm | 4K | 8K | 16K | 32K | 64K | val 4K |
|---|---|---|---|---|---|---|
| e0 | **1.943** | 1.949 | 1.969 | 2.012 | 2.120 | 1.975 |
| e0_mp2s | **1.926** | 1.948 | 2.035 | 2.192 | 2.384 | 1.959 |
| e0_damp | 1.931 | 1.924 | 1.918 | 1.898 | **1.908** | 1.964 |
| e0_huginn | 2.210 | 2.205 | 2.212 | 2.222 | 2.276 | 2.238 |
| sph_huginn | 2.098 | 2.086 | 2.081 | 2.063 | 2.071 | 2.127 |

Long holdout (PG19 books), R=3:

| Arm | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| e0 | 2.474 | 2.447 | 2.460 | 2.478 | 2.562 |
| e0_mp2s | 2.480 | 2.459 | 2.501 | 2.573 | 2.696 |
| e0_damp | 2.463 | 2.430 | 2.424 | 2.407 | **2.426** |
| e0_huginn | 2.693 | 2.665 | 2.671 | 2.676 | 2.734 |
| sph_huginn | 2.611 | 2.572 | 2.569 | 2.560 | 2.583 |

Test-time loops (primary 4K, trained at R=3):

| Arm | R=1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|
| e0 | 3.011 | 2.047 | 1.943 | 1.976 | 2.049 | 2.138 | 2.327 | 2.677 |
| e0_mp2s | 4.365 | 2.471 | 1.926 | 2.022 | 2.184 | 2.347 | 2.652 | 3.190 |
| e0_damp | 4.638 | 2.178 | 1.931 | 1.980 | 2.070 | 2.165 | 2.340 | 2.610 |
| e0_huginn | 2.320 | 2.222 | 2.210 | 2.211 | 2.215 | 2.222 | 2.242 | 2.300 |
| sph_huginn | 2.177 | 2.098 | 2.098 | 2.098 | 2.098 | 2.098 | 2.098 | 2.098 |

Effective rank of the final state (paper: E0 2.05, E2_huginn 22.4):

| Arm | r_eff | r_eff/D | top-1 variance |
|---|---|---|---|
| e0 | 53.1 | 0.138 | 39.1% |
| e0_mp2s | 21.9 | 0.057 | 48.9% |
| e0_damp | 53.2 | 0.139 | 38.9% |
| e0_huginn | 82.3 | 0.214 | 29.9% |
| sph_huginn | 32.8 | 0.085 | 31.6% |

## Claim by claim

| Paper claim | Paper numbers | Ours | Verdict |
|---|---|---|---|
| E2_huginn beats E0 at 4K | 1.8805 vs 1.8997 (-0.019) | 2.098 vs 1.943 (+0.155, worse) | **Not reproduced** |
| ...and improves with more loops (R=3 -> 6) | -0.015 | 0.000 (flat at R=2-12) | Stability yes, improvement **no** |
| E2_huginn extends zero-shot to 64K, beating E0 | -0.210 at 64K | -0.049 at 64K (but plain e0_damp: -0.212) | The gain is reproduced, but it comes from the attention decay, not the spinor model |
| Damped/Abelian attention (E4) stable to 64K, RoPE degrades | E4 -0.181 vs E0; E0 +0.144 from 4K to 64K | e0_damp -0.212 vs e0; e0 +0.178 from 4K to 64K | **Reproduced** |
| Same on long documents | E4 -0.152 at 64K | e0_damp -0.136 | **Reproduced** |
| E0 drifts gradually with extra loops | +0.076 / +0.34 / +0.565 at R=4/6/8 | +0.033 / +0.196 / +0.384 | **Reproduced** (same shape) |
| Huginn removes the loop drift | E4_D flat to R=12 | e0_huginn +0.09 at R=12; sph_huginn flat | **Reproduced** |
| Huginn costs nothing at R=3 | E2 1.884 -> E2_huginn 1.881 | e0 1.943 -> e0_huginn 2.210 | **Not reproduced** (big loss at this scale) |
| Part of the 4K gain may be the optimizer (paper's own caveat) | not measured | MP-2S alone: -0.017 at 4K (~the paper's whole margin), but much worse past 8K | Confirms the caveat |
| E0 collapses to rank ~2; spinor keeps 10x the rank | 2.05 vs 22.4 | 53 vs 33 | **Not reproduced** (no collapse in E0) |
| Fixed-R spinor arms blow up at R=4 (+7 to +11 bpc) | | sph arm stopped before finishing | Not tested |
| Mobius integrator, SU(2) POVM attention, Loxo-Rel non-Abelian, LLB ball, Chiral 2:1 GQA, Ewald 142M, speed numbers | | not implemented | Not tested |

## Caveats

- Single seed, as in the paper. With 1 MiB eval windows, differences under about 0.01 bpc are noise.
- Our "sphere" arm uses the paper's own small-step limit (renormalise after each update, Theorem 1), not the full Spin+(D,1) Mobius integrator. The integrator is heavily described but not pinned down enough to code faithfully. A failure of our sphere arm is not proof that their integrator fails.
- Initialisations the paper doesn't state were guessed: decay rates, step sizes, anchor scale. They are marked UNSTATED in model.py.
- Huginn arms only backpropagate through 2 loops, so they may simply need more than 1 GiB of training. That could explain why they lag at this budget.
- Different data from the paper (FineWeb-Edu + PG19 instead of their private mixture).

## Cost

Seven H100 containers, run in parallel. Two arms were stopped early because of the Modal spending limit. Roughly 3 GPU-hours including smoke tests, about $12 at H100 rates. This is an estimate; Modal's bill is authoritative.

## Files

model.py, mp2s.py, train.py, prep.py, modal_app.py; results/<arm>.json (full metrics and training logs).
The Modal volume "spinor-loop" holds checkpoints. The stopped sph and e0_all arms have step-8192 checkpoints and would resume from there.
