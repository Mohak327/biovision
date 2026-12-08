# Workstream A: foveation (roadmap phase 7)

Branch: `worktree-agent-a23ee2571ce11a772`. Started 2026-12-08.

## Checklist

- [x] Read AGENTS.md, the swarm log, the roadmap and phases 2, 2b and 13 of the audit
- [x] Audit: what already grows with eccentricity, and what does not
- [x] Test first: cortical magnification of the spike budget (`tests/test_foveation.py`, 6 tests, seen failing)
- [x] Build it behind a parameter (`EyeParams.cortex_e2_deg`, 0 = off); commit 85f977d
- [x] Measure: human, 128 px, three samples, real and ideal, with and without
- [x] Figure: reconstruction error against eccentricity (`results/presentation/A-error-vs-eccentricity-128px.png`)
- [x] Full suite passes: 405 passed with default threads (private --basetemp)

## Audit (before any change)

Human eye, 60 degrees across. At 128 px a pixel is 0.469 degrees; at 96 px,
0.625.

| Part | Grows with eccentricity today? | Where | What it amounts to at 128 px across 60 degrees |
|---|---|---|---|
| Receptor spacing | Yes: `0.008 * (1 + E / 2)` degrees (`e2_deg = 2`, Curcio et al. 1990) | `foveated_lattice`, `local_spacing_px` | The real spacing is 0.008 deg at the centre and 0.176 deg in the corner (E = 42): under a pixel everywhere. So the lattice is clamped to one pixel and the model's positions are the pixel grid (16,128 of them). Only `receptors_each` (real cones a position stands for) follows the real density; it is used by the photon catch, not by the spike budget. |
| Retinal centre | No: `center_sigma_deg = 0.05` everywhere | `assemble`, `opponent_retina` | Floored to half a pixel (0.23 deg) everywhere. Published midget/P-cell centres (Croner & Kaplan 1995; Dacey & Petersen 1992) grow from about 0.02 to about 0.1 deg (sigma) over 0 to 40 deg, all under that floor. Growth would change nothing here. |
| Retinal surround | No: `surround_sigma_deg = 0.5` everywhere | same | 1.07 px, floored at 1 px. Published P-cell surrounds (Croner & Kaplan 1995) grow from about 0.13 to 0.5 deg (sigma); the fovea's 0.13 deg would be floored to 1 px. Growth would move the surround from 1.07 to 1.0 px near the centre: next to nothing. |
| Retinal cell density | No: one cell of each class per receptor position | `opponent_retina` | The pixel grid. Real midget cells are denser than a pixel everywhere in this field, so this is right as it is. |
| Cortex scales (preferred spatial frequency) | No: 0.2, 0.8, 1.6, 3.2 cpd everywhere; at 128 px only 0.2 and 0.8 fit | `gabor_bank`, `cortex_sf_cpd` | The finest a mosaic can carry is its Nyquist frequency, `1 / (2 * spacing)`: 3.9 cpd at 30 degrees, 2.8 in the corner. 0.8 cpd is under that everywhere, and so is 3.2 out to 37 degrees. A cut-off by eccentricity would remove nothing at 128 px, and almost nothing at 512. |
| Cortex cell size within a scale | No: sigma = 0.4 wavelength, the same everywhere | `gabor_bank` | Follows from the scale, as above. |
| Cortex cell density | No: each scale on a uniform grid one sigma apart | `gabor_bank` | One cell per sigma is already the most the picture can use at the finest scale; denser cells at the centre would add no information. |
| Spike budget (real cells per model cortex cell) | No: every cortex cell stands for the mean receptor count of a 0.625 deg patch | `cells_per_neuron` | This is the one part that matters here. Real V1 devotes far more cells to the centre: cortical magnification M(E) = 17.3 / (E + 0.75) mm/deg (Horton & Hoyt 1991), so V1 cells per square degree fall as M(E)^2, 1,700 times from the centre to 30 degrees. The model fires as many spikes for a patch at 30 degrees as for one at the centre. |

Conclusion of the audit. Across 60 degrees at 128 px the picture is coarser
than every receptive field and every sampling grid the eye has, at every
eccentricity (as phase 2b already found for the receptors). The part of
foveation that is visible at this size is how many cortical neurons, and so
how many spikes, each part of the field gets. That is what is built.

## Decisions

1. **Build cortical magnification of the spike budget, not receptive-field
   growth.** By the audit, growing the retinal centres and surrounds or
   cutting cortex scales by eccentricity would change nothing at 128 px
   across 60 degrees: every published size is under the pixel floor there.
   Code that cannot change a result at the presented size is not added
   (AGENTS.md, "Keep it simple").
2. **The total is kept.** The model cortex cells still stand, on average, for
   the same real cells as before; magnification only moves spikes from the
   periphery to the centre. So the comparison is of where the spikes go, not
   of how many there are.
3. **The decoder's noise estimate learns per-cell slopes.** With a per-cell
   firing range the slope from count to drive differs from cell to cell;
   `noise_variance` must weight each cell's variance by its own slope. Where
   every slope is the same it computes exactly what it did before.

## What was built (commit 85f977d)

- `stages/gabor.py`: `cortical_magnification(eccentricity, e2)`, cells per
  square degree as `1 / (E + e2)^2`, scaled to a mean of 1 over the cells
  given. `gabor_bank` stages now carry `cell_positions` (where each cell is
  centred, in output order).
- `species/eye.py`: `EyeParams.cortex_e2_deg` (default 0, off). When set, each
  cortex cell's real-cell count (the swing and the spontaneous rate of its
  ON/OFF pair) is `cells_per_neuron * cortical_magnification(E)`: the same
  total, moved towards the centre. `metadata["cells_per_neuron"]` stays the mean.
- `stages/nonlinearity.py`: `OnOffPair` and `LinearRectified` take one rate
  per signal as well as one for all.
- `core/decoder.py`: `noise_variance` scales each cell's variance by its own
  slope; with one slope for all it computes exactly what it did.
- Human value to use: `cortex_e2_deg = 0.75` (Horton & Hoyt 1991: M(E) =
  17.3 / (E + 0.75) mm/deg). 2.0 (the cones' own e2) was also tried.
- `scripts/foveation.py`: the measurement and the figure.

## Measurements

First look, astronaut only, 96 px, real neurons, seed 0:

| cortex_e2_deg | PSNR real | SSIM real | lam |
|---|---|---|---|
| 0 (default) | 35.43 dB | 0.985 | 0.00021 |
| 0.75 (Horton & Hoyt) | 33.46 dB | 0.974 | 0.00045 |
| 2.0 (cones' e2) | 34.16 dB | 0.978 | 0.00036 |

The mean noise of the drive doubles (lam with it): the periphery, most of
the picture, loses more than the centre gains. So it stays off by default.

### 128 px, three samples, seed 0 (`scripts/foveation.py --size 128`)

Human eye, 60 degrees, real neurons 100 ms and ideal neurons. Raw numbers,
with the error in 3 degree rings, are in `results/presentation/A-foveation.json`.

| Config | Neurons | astronaut | cat | coffee | Mean PSNR | Mean SSIM |
|---|---|---|---|---|---|---|
| Spikes shared evenly (default) | real | 34.79 | 37.72 | 36.26 | 36.26 dB | 0.971 |
| Spikes shared evenly (default) | ideal | 38.25 | 47.23 | 40.94 | 42.14 dB | 0.996 |
| Cortical magnification, e2 0.75 | real | 32.72 | 34.72 | 33.95 | 33.80 dB | 0.949 |
| Cortical magnification, e2 0.75 | ideal | 38.25 | 47.23 | 40.94 | 42.14 dB | 0.996 |

The default rows reproduce AGENTS.md (36.26 and 42.14 dB), so the default eye
is unchanged. Magnification costs 2.46 dB with real neurons (over the 0.5 dB
rule: it stays off) and nothing with ideal neurons, as it only moves noise.

Where the loss is (figure, mean over the samples, local PSNR in 3 degree
rings): within 3 degrees of the centre of gaze magnification gains about
7 dB (44.5 against 37.3); the curves cross near 14 degrees; beyond that it
loses 2 to 5 dB. The fall of every curve past 30 degrees is in the picture's
corners and is there with or without magnification (not investigated).

Why the mean falls: the centre is a small share of the picture, and the
decoder is an unweighted least-squares solve with one regularization set from
the mean noise. The noisy periphery raises that mean (lam doubles) and so
over-smooths the centre too. A decoder that weights each cell by its own noise
would do better; that changes the decoder and was not tried.

## Test suite

Full suite (`--basetemp` private, see below): 404 passed, 1 failed with
OMP/OPENBLAS/MKL threads set to 2. The failure is
`test_opponency.py::test_baselines_for_mouse_and_fly_are_unchanged`: mouse
ideal 14.755412 against 14.755448 pinned (abs tol 1e-9). It passes with
default threads and fails with 2 threads on the same code, so the pinned
value depends on BLAS thread count (summation order), not on this change.
Earlier errors in `test_cli.py` and `test_looks.py` were a shared temp folder
between agents (coordinator re-ran them: pass).

## Left to do

- A decoder weighted by each cell's noise, so magnification can show its gain
  in the centre without the cost in the mean (changes the decoder).
- Receptive-field growth with eccentricity, if narrower fields or larger
  pictures are ever presented (the audit says it is a no-op at 128 px / 60 deg).
