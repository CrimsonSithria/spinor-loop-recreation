# Spinor Loop Transformer recreation

Full write-up and evaluation tables: [`results.md`](results.md).

## What was claimed

- **Authors claim** ("From Non-Local Open Spinor Dynamics to the Looped Transformer", [`evaccorp/spinor_loop_transformer`](https://github.com/evaccorp/spinor_loop_transformer) — LLM-generated draft PDF with no code, data, or checkpoints): a physics-inspired looped byte model (`E2_huginn`) beats a standard looped transformer (`E0`) at 4K context (`1.8805` vs `1.8997` bits per byte, lower is better), improves with extra test-time loops, preserves 10× higher effective rank, and extends cleanly to 64K.

## What we ran

- Rebuilt the 9.8M looped byte model from Section 10.2 of the paper (`model.py`, `mp2s.py`, `train.py`, `prep.py`), because the repo had no code.
- Trained on 1.0 GiB of **FineWeb-Edu** (different from the paper's private data) and evaluated on a disjoint FineWeb-Edu holdout plus 18 MB of **PG19** test books across lengths 4K–64K and loops `R=1..12` on Modal H100 containers (`modal_app.py`).
- Completed 5 arms: `e0` (standard control), `e0_mp2s` (MP-2S optimizer only), `e0_damp` (learned distance-decay attention only), `e0_huginn` (random-depth Huginn training only), and `sph_huginn` (sphere residual + pure bilinear FFN + damped attention + Huginn + MP-2S). Two arms (`sph`, `e0_all`) stopped at ~60–65% due to the Modal spending limit.

## What held up (and limits)

- **Main claim failed (we ran):** `sph_huginn` scored **2.098** bits per byte at 4K vs **1.943** for plain `e0` (worse by `+0.155`), did not improve with extra loops (flat at `2.098` for `R=2..12`), and did not reproduce the claimed rank collapse (`e0` rank **53.1** vs `sph_huginn` **32.8**).
- **Two side claims held up without spinor physics (we ran):**
  1. Learned distance decay in attention (`e0_damp`) gave stable 16× zero-shot extension to 64K (**1.908** vs `e0` **2.120**, `-0.212`).
  2. Huginn random-depth training made extra test-time loops harmless, though not helpful — and hurt 4K quality at this budget (`e0_huginn` **2.210**).
- **Optimizer confound confirmed (we ran):** MP-2S alone improved `e0` at 4K (**1.926**, `-0.017`, about the paper's whole claimed margin), though it degraded steeply past 8K.
- **Not implemented / not tested:** full Spin+(D,1) Mobius integrator (we used the paper's small-step limit), SU(2) POVM attention, Loxo-Rel non-Abelian, LLB ball, Chiral 2:1 GQA, Ewald 142M, and speed benchmarks.
- **Limits:** single seed (~0.01 bpc noise); unstated initializations guessed (marked `UNSTATED` in `model.py`); different training mixture from the paper.

## What it cost

**About $12** (estimate: 7 parallel Modal H100 containers, ~3 GPU-hours including smoke tests; Modal billing is authoritative).

## Files & how to rerun

- `model.py`, `mp2s.py`, `train.py`, `prep.py` — model, optimizer, training, and FineWeb-Edu/PG19 prep scripts.
- `modal_app.py` — Modal H100 launcher.
- `results/*.json` — full metrics and training logs for `e0`, `e0_mp2s`, `e0_damp`, `e0_huginn`, and `sph_huginn`.

Checkpoints (including resumable step-8192 checkpoints for the stopped `sph` and `e0_all` arms) are stored on the Modal volume `spinor-loop`, not in git. Run via `modal run modal_app.py` (uses Modal H100 credits).
