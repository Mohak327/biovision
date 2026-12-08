# Presentation swarm: progress log

Started 2026-12-08. Goal: a computational-biology presentation of the 128 px
results, within 6 hours. Branch `presentation`; each workstream runs in its own
git worktree and is merged here when its tests pass.

Machine: Ryzen 5 7530U (6 cores), 22.8 GB RAM. Four agents share it, so any
time measured during the swarm is inflated; PSNR and SSIM are not affected.

## Workstreams

| ID | Workstream | Roadmap phase | Status | Log |
|---|---|---|---|---|
| A | Foveation: receptive fields that grow with eccentricity, measured at 128 px | 7 | running | `A-foveation.md` |
| B | Divisive normalization with an iterative decoder, off by default; then complex cells if time allows | 4, then 11 | running | `B-nonlinear.md` |
| C | Validation against psychophysics: contrast sensitivity, and bits per spike | new | running | `C-validation.md` |
| D | Statistics: every colour sample, several seeds, three species, confidence intervals | new | running | `D-statistics.md` |
| E | Slides and figures from A to D | new | waiting for A to D | |

Not in scope for this presentation: 512 px, 256 px re-measurement,
narrow-field calibration.

## Rules for every workstream

- Read `AGENTS.md` first and follow its rules (TDD, exact adjoints, no new
  dependencies, `Figure` not `pyplot`).
- Defaults stay as they are: anything that changes a default result is behind
  a parameter, off.
- Log progress in your own file in this folder only. Do not edit `AGENTS.md`
  or the audit document; the coordinator folds results in after merging.

## Timeline

- 2026-12-08: branch `presentation` created; A, B, C and D dispatched.
