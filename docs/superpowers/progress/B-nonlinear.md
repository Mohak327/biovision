# Workstream B: divisive normalization (phase 4), then complex cells (phase 11)

Branch `worktree-agent-a8bd68b8420879570`. Started 2026-12-08 11:45.

## Checklist

- [x] Read AGENTS.md, swarm log, roadmap, decoder, run, nonlinearity
- [x] Design written down (below)
- [x] Normalization stage with exact inverse, tests first (`tests/test_normalization.py`, 17 tests)
- [x] Decoder noise estimate through the normalization
- [x] `run(normalized=True)`, human parameters, off by default
- [x] Decoder fits the normalized signal weighted by the gains (revised design)
- [ ] Full suite green, commit (wip saved as 94f41a1 by the coordinator after a restart)
- [x] Measure: human 128 px, three samples, real and ideal, full contrast and contrast 0.2
- [x] Slide figure `results/presentation/B-normalization.png`
- [ ] Phase 11 (complex cells): skipped on the coordinator's order. An
  untested analysis script, `scripts/complex_cells.py` (phase retrieval by
  alternating projections, ideal neurons), is on the branch but was never run.

## Design

Divisive normalization (Carandini & Heeger 2012), on the eye's output cells
(the cortex for the human), between the last linear stage and the rate stage:

    r_i = x_i * (s + T) / (s + p_i),   p = W |x|

- `W` is the overlap of the cells' receptive fields: `W = |M| |M|^T` with its
  rows scaled to sum to 1, where `M` is the last linear stage's matrix (or its
  factors). A cell is normalized by the cells that see the same part of the
  picture, at every orientation and scale, weighted by how much they share.
  It is built from the stage itself, so it needs no cell positions and works
  for any eye.
- `T` is the pool of a typical natural picture (measured once on the samples),
  where the gain is 1; `s` is the semi-saturation constant. At full contrast
  the code is about the default one; at low contrast the gain rises towards
  `(s + T) / s`. `s` large is the linear eye.

- The pool is of contrast only. The human cortex has non-oriented cells that
  carry the mean level (`gabor_bank`'s Gaussian cells at the coarsest scale,
  and at small sizes cells with one input). A uniform grey picture drives
  them hard: at 128 px a grey picture gave a mean |x| 35% of the astronaut's,
  so a picture at contrast 0.2 kept 45% of its pool and the gain barely
  rose. A cell whose weights barely cancel (`balance` = |M 1| / (|M| 1) above
  0.5; Gaussian cells are 1, Gabors under 0.1) is left out of every pool and
  passes its signal on unnormalized. Luminance adaptation is a different
  mechanism (phase 5), not this one.
- `T` = 0.016, the mean pool of the three samples at 128 px (0.0171, 0.0135,
  0.0170; it is 0.0177 at 96 px and 0.0254 at 64 px, where the cortex has
  fewer scales, so T is a 128 px calibration). `s` = 0.3 T, an estimate
  (V1 half-saturation contrast about 0.1 to 0.3 against a typical natural
  local contrast of 0.3 to 0.4).

Prototype finding: plain fixed-point iteration on |x| converges too slowly
(500 steps not enough at s = 0.3 T, 96 px; its rate is the spectral radius of
diag(a) W, near 1 where a cell dominates its pool). Rewritten as the
symmetric system below and solved by the package's own CG with a diagonal
preconditioner.

Why a pointwise stage, and no new decoder path. The pipeline's rule is all
linear stages, then all pointwise stages, and a pointwise stage is anything
with a forward and an exact inverse. This stage has one: since sign(x) =
sign(r), with `a = |r| / (s + T)`,

    (I - diag(a) W) |x| = s a,

a linear system in |x| given the code (Malo et al. 2006). It is solved by the
system `(D/a - K) u = s D` (D the overlap's row sums, K the overlap), which
is symmetric and positive definite for any code the stage produced
(Perron-Frobenius: the true |x| is a positive solution), so the package's
own CG solves it. So the decoder can read every cell's gain exactly, then do
one linear solve: the "rebuilt with linear algebra" story holds, with one
more (small) linear solve in the cells' space.

Decoder change (revised after the first measurements, see Results). A
normalization stage is a `PooledStage` (a new subclass of `PointwiseStage`
in `core/stage.py`) that gives, per signal, the slope of its inverse with the
pool held fixed, `(s + p_i)/(s + T)`. First version: undo the stage exactly,
then the usual unweighted solve, with the noise estimate scaled by the
slopes. That loses because the spike noise, even in the code, becomes
uneven after the inverse (scaled by the slope, largest where the signal is
strongest). Kept version: the decoder does not undo the stage; it fits its
output r as g * (A x), with g = 1 / slope read from the exact inverse:
`(A^T G^2 A + lam P) x = A^T G r`, a weighted least squares, still one
linear CG solve. The noise estimate is that of r (no slope). For a
noise-free code it is exact. Without a pooled stage the code path is
unchanged, so lam and every default result are bit-identical.

One option: `run(normalized=True)`. The numbers (`T`, `s`) are on
`EyeParams.normalization` (a `Normalization`, like `Rods`): only the human eye
sets them. `normalize()` in `species/eye.py` inserts the stage; an eye without
them is returned as it is (as `with_rods` does).

## Results

### Final measurement: human, 128 px, 60 degrees, three samples, seed 0

`python scripts/normalization.py --size 128` (kept decoder: weighted fit).
Raw rows: `results/presentation/B-normalization-128.json`. Contrast 0.2 is
`0.5 + 0.2 * (picture - 0.5)`. Spikes x = mean spikes, normalized / default.

| Contrast | Neurons | Default | Normalized | Change | Spikes x |
|---|---|---|---|---|---|
| 1.0 | real, 100 ms | 36.26 dB | 33.89 dB | -2.37 | 0.90 |
| 1.0 | ideal | 42.14 dB | 41.49 dB | -0.65 | 0.90 |
| 0.2 | real, 100 ms | 39.13 dB | 36.68 dB | -2.46 | 1.16 |
| 0.2 | ideal | 55.60 dB | 55.70 dB | +0.10 | 1.16 |

Per sample, real neurons, default to normalized: astronaut 34.79 to 32.32
(full) and 38.95 to 36.45 (0.2); cat 37.72 to 35.73 and 39.26 to 36.82;
coffee 36.26 to 33.62 and 39.18 to 36.76. SSIM moves by under 0.01 in every
case. The default rows reproduce AGENTS.md (36.26 and 42.14 dB).

The roadmap's estimate (+2 to +4 dB on low-contrast pictures) is not borne
out: normalization costs about 2.4 dB with real neurons at both contrasts.
Reasons, as measured:
- The gain rises little where it matters for the spike budget: at contrast
  0.2 the code has only 16% more spikes. The mean-level cells (not
  normalized) and the spontaneous firing carry much of the count, and the
  contrast cells' pool keeps part of the mean level (the retina passes some
  of a uniform grey: at 32 px a grey picture drives contrast cells at 27% of
  the astronaut's mean |x|).
- Normalization moves spikes from strong signals to weak ones. Poisson noise
  of a strong cell then weighs more in the drive; the weighted fit recovers
  part of it (1.7 of 4.2 dB on the astronaut), not all.
- Most normalized solves stop at the 1000-step limit (the weighted operator
  is less well preconditioned by `uncoupling`), which explains part of the
  0.65 dB loss with ideal neurons at full contrast; at contrast 0.2 the ideal
  result is unchanged (+0.10).
- Run time per normalized run is about 1.5 to 2 times the default (the
  inverse's own CG and the longer solve); times measured on a shared machine.

Not measured for lack of time: other semi-saturation values (0.3 is an
estimate), normalizing the mean-level cells too, a better preconditioner.

Figure: `results/presentation/B-normalization.png` (astronaut, contrast 0.2,
real neurons: seen, rebuilt without (39.0 dB) and with normalization
(36.5 dB); bottom row the same at 5x contrast to view).

Test status: full suite green with this branch (one test pinned to 1e-9,
`test_opponency.py::test_baselines_for_mouse_and_fly_are_unchanged`, moves
by 4e-5 dB for the mouse with ideal neurons when BLAS runs on 2 threads; it
passes with the default threads, on this branch and without its changes
involved: the mouse never meets the normalization code path).

### Development measurements (one sample, seed 0)

| Size | Picture | Neurons | Default | Normalized (inverse, then plain solve) | Note |
|---|---|---|---|---|---|
| 64 px | astronaut, contrast 0.2 | real | 32.82 dB | 32.93 dB | T calibrated at 128 px |
| 64 px | cat, contrast 0.2 | real | 34.31 dB | 32.52 dB | |
| 128 px | astronaut, full | real | 34.79 dB | 30.61 dB | 21% fewer spikes, lam 1.5x |

Diagnosis (64 px, cat, contrast 0.2): the drive's error after the inverse is
no smaller (MSE 8.66e-6 plain, 8.96e-6 normalized) though the median gain is
3.1. A cell's Poisson noise in the drive is |x| times its slope (1 / gain).
Normalization lowers the gain where the signal is strong and raises it where
it is weak: it moves spikes from strong edges to weak ones, so the noise is no
longer even across cells, and the strong cells, which carry most of the
noise, get more of it. A plain least-squares solve weighs every cell alike.

Weighted fit (the kept decoder), 128 px, astronaut, full contrast, real
neurons: 32.32 dB, against 30.61 with inverse-then-plain and 34.79 with no
normalization. It recovers 1.7 of the 4.2 dB lost.
