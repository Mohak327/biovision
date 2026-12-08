# Workstream B: divisive normalization (phase 4), then complex cells (phase 11)

Branch `worktree-agent-a8bd68b8420879570`. Started 2026-12-08 11:45.

## Checklist

- [x] Read AGENTS.md, swarm log, roadmap, decoder, run, nonlinearity
- [x] Design written down (below)
- [ ] Normalization stage with exact inverse, tests first
- [ ] Decoder noise estimate through the normalization
- [ ] `run(normalized=True)`, human parameters, off by default
- [ ] Full suite green, commit
- [ ] Measure: human 128 px, three samples, real and ideal, full contrast and contrast 0.2
- [ ] Slide figure `results/presentation/B-normalization.png`
- [ ] Phase 11 (complex cells), if time allows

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

Why a pointwise stage, and no new decoder path. The pipeline's rule is all
linear stages, then all pointwise stages, and a pointwise stage is anything
with a forward and an exact inverse. This stage has one: since sign(x) =
sign(r), with `a = |r| / (s + T)`,

    (I - diag(a) W) |x| = s a,

a linear system in |x| given the code (Malo et al. 2006). It is solved by the
fixed-point iteration |x| <- a (s + W|x|), which converges when the spectral
radius of diag(a) W is under 1; it is, for any code the stage produced
(Perron-Frobenius: the true |x| is a positive solution). So the decoder
undoes the normalization exactly, then does its usual linear solve: the
"rebuilt with linear algebra" story holds, with one more (small) linear solve
in the cells' space.

The only decoder change: the noise estimate (`noise_variance`) assumes every
pointwise inverse is elementwise. A normalization stage is a `PooledStage`
(a new subclass of `PointwiseStage` in `core/stage.py`) that gives, per
signal, the slope of its inverse with the pool held fixed, `(s + p_i)/(s + T)`;
the noise variance after the elementwise stages is scaled by its square.
Without a pooled stage the code path is unchanged, so lam and every default
result are bit-identical.

One option: `run(normalized=True)`. The numbers (`T`, `s`) are on
`EyeParams.normalization` (a `Normalization`, like `Rods`): only the human eye
sets them. `normalize()` in `species/eye.py` inserts the stage; an eye without
them is returned as it is (as `with_rods` does).

## Results

(to come)
