# Workstream A: foveation (roadmap phase 7)

Branch: `worktree-agent-a23ee2571ce11a772`. Started 2026-12-08.

## Checklist

- [x] Read AGENTS.md, the swarm log, the roadmap and phases 2, 2b and 13 of the audit
- [x] Audit: what already grows with eccentricity, and what does not
- [ ] Test first: cortical magnification of the spike budget
- [ ] Build it behind a parameter (`EyeParams.cortex_e2_deg`)
- [ ] Measure: human, 128 px, three samples, real and ideal, with and without
- [ ] Figure: reconstruction error against eccentricity (`results/presentation/A-*.png`)
- [ ] Full suite passes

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
