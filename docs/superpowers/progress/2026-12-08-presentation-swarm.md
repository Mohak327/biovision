# Presentation swarm: progress log

Started 2026-12-08. Goal: a computational-biology presentation of the 128 px
results, within 6 hours. Branch `presentation`; each workstream runs in its own
git worktree and is merged here when its tests pass.

Machine: Ryzen 5 7530U (6 cores), 22.8 GB RAM. Four agents share it, so any
time measured during the swarm is inflated; PSNR and SSIM are not affected.

## Workstreams

| ID | Workstream | Roadmap phase | Status | Log |
|---|---|---|---|---|
| A | Foveation: cortical magnification of the spike budget, measured at 128 px | 7 | **merged** (off by default) | `A-foveation.md` |
| B | Divisive normalization with an iterative decoder, off by default; then complex cells if time allows | 4, then 11 | running | `B-nonlinear.md` |
| C | Validation against psychophysics: contrast sensitivity, and bits per spike | new | running | `C-validation.md` |
| D | Statistics: every colour sample, several seeds, three species, confidence intervals | new | **merged** | `D-statistics.md` |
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
- 2026-12-08, check 1: A, C and D stalled (no output for 10 minutes while
  waiting on long runs) and were resumed with orders to poll in short steps.
  Nothing was lost; state at the stall:
  - A: audit done. Across 60 degrees at 128 px every receptive field and
    sampling grid is finer than a pixel at every eccentricity, so the part of
    foveation that can show is cortical magnification of the spike budget
    (Horton & Hoyt 1991). Built as `EyeParams.cortex_e2_deg`, off by default
    (85f977d). Not yet measured.
  - B: still running; design logged (98b5d82), code uncommitted.
  - C: analysis module and script committed (5b4b33d, 607fb82); mouse
    contrast sensitivity measured (0.05 c/deg: sensitivity 122). Fly, human
    and bits per spike to do. Note: the 128 px grid resolves only up to
    1.07 c/deg, below the human CSF peak.
  - D: `channel_psnr` and `scripts/statistics.py` committed. Mouse and fly
    done over 8 pictures x 5 seeds; human 1 of 8 pictures.

- 2026-12-08, check 2: A handed back an interim report (c3e6a97, own tests
  pass; `scripts/foveation.py`). 128 px runs and the full suite were still
  running in the background. First result, astronaut, 96 px, real neurons,
  seed 0: default 35.43 dB; `cortex_e2_deg` 0.75 (Horton & Hoyt) 33.46 dB;
  2.0, 34.16 dB. Magnification costs about 2 dB because the periphery, most
  of the picture, loses more than the centre gains; with ideal neurons the
  picture is unchanged. Off by default (over the 0.5 dB rule).
  **Merge risk:** A changed `core/decoder.py` (`noise_variance`, a slope per
  cell) and `stages/nonlinearity.py` (a rate per signal); B is changing the
  same two files. Merge A before B and resolve by hand.
  Seven heavy jobs share six cores, so everything is slower than usual.

- 2026-12-08, check 3 (12:25): the 7 suite errors in A were a clash between
  pytest runs sharing one temp folder: the 9 tests re-run alone with a
  private `--basetemp` all passed. Every agent now uses its own. C finished
  mouse and fly contrast sensitivity and information per spike (see C log).
- 2026-12-08, check 4 (13:12): B and D stalled again. The coordinator
  committed B's uncommitted work as 94f41a1 (wip, suite not yet green). The
  coordinator session then restarted, killing every background job and the
  app servers. Progress kept on disk: A 8 of 12 runs at 128 px, D 19 of 32
  human runs, C human CSF partial. All four resumed with deadlines (C and D
  60 min, A 75, B 90) and a 3-minute limit on any single wait.

- 2026-12-08, check 5 (14:11): all four agents stopped on the account's
  usage limit (around 13:20) and were resumed when it reset. On disk: D has
  every human run (34 rows); A, B and C as at check 4, B with 2 more
  uncommitted files. No jobs running, so the machine is idle and runs are
  fast again. Report deadlines: D 14:40, A and C 14:55, B 15:10.

- 2026-12-08, check 6: D and A finished and were merged into `presentation`
  (37ad054, then A). Both agents' full suites passed with default threads
  (A: 405 passed). One test,
  `test_opponency::test_baselines_for_mouse_and_fly_are_unchanged`, fails
  only when BLAS is limited to 2 threads (mouse ideal 14.755412 against
  14.755448 pinned at 1e-9): checked by the coordinator on the merged
  branch, it fails with 2 threads and passes with the default. A pinned
  value that depends on the thread count, not a code fault.

## Results so far

D, 128 px, 8 pictures, real neurons = 100 ms, 5 seeds; 95% bootstrap CI
over pictures.

| Species | PSNR real | PSNR ideal | SSIM real | Green+blue PSNR real | Red PSNR real |
|---|---|---|---|---|---|
| Mouse | 14.9 dB (13.1 to 16.9) | 16.0 dB (13.8 to 18.3) | 0.43 | 19.3 dB | 11.9 dB |
| Fly | 14.9 dB (13.0 to 16.8) | 15.4 dB (13.5 to 17.6) | 0.39 | 19.8 dB | 11.7 dB |
| Human | 36.8 dB (35.8 to 38.1), 3 seeds | 43.5 dB (40.2 to 47.9) | 0.96 | | |

Human is higher than mouse and fly on 8 of 8 pictures (+21.9 and +22.0 dB,
paired). Picture-to-picture spread is 10 to 50 times the seed spread.
Colorwheel (synthetic) lifts the human ideal mean; without it, about 41.5 dB.
Caveat on red: scored on green and blue alone, mouse and fly reach only
about 19.5 dB, so a perfect red channel would add about 5 dB and leave them
about 17 dB below the human. Red is their largest single error, but coarse,
sparse sampling explains most of the gap.

A, human, 128 px, three samples, seed 0:

| Config | PSNR real | PSNR ideal | SSIM real |
|---|---|---|---|
| Default (spikes shared evenly) | 36.26 dB | 42.14 dB | 0.971 |
| Cortical magnification, e2 = 0.75 deg | 33.80 dB | 42.14 dB | 0.949 |

Within 3 degrees of the centre of gaze magnification gains about 7 dB (44.5
against 37.3); the curves cross near 14 degrees and the periphery loses 2 to
5 dB. Off by default (-2.46 dB, over the 0.5 dB rule). Ideal neurons are
unchanged, since only the spike noise moves.

The "missing red channel dominates mouse and fly" claim holds: red is the
worst channel on 8 of 8 pictures for both, 7 to 8 dB below green and blue
with real neurons, and holds 69% (mouse) and 71% (fly) of the squared error.
Mouse and fly do not differ with real neurons (difference 0.09 dB, CI -0.22
to 0.35).
