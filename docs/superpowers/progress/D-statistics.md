# D: statistics across pictures, seeds and species (128 px)

Branch `statistics-D`. The model and its defaults are not changed.

## Checklist

- [x] Read AGENTS.md, the swarm log, `scripts/benchmark.py`, `io.py`
- [x] `channel_psnr` in `core/metrics.py`, test first
- [x] `scripts/statistics.py`: runs to `results/presentation/D-runs.csv`, written row by row
- [x] Runs: mouse and fly (8 pictures, ideal + seeds 0-4: 48 rows each)
- [x] Runs: human, ideal + seeds 0-2 (seeds 0-4 for astronaut): 34 rows. Cut to 3 seeds for time; the human seed SD is 0.085 dB, so 3 seeds are plenty
- [x] Summary `D-summary.csv`, bootstrap CIs, per-channel PSNR, paired comparisons
- [x] Figures `D-psnr.png`, `D-channels.png`, `D-grid.png`
- [x] Full suite: 399 passed, 1 failed with OMP_NUM_THREADS=2 (`test_baselines_for_mouse_and_fly_are_unchanged`, mouse ideal off by 3.6e-5 dB against a 1e-9 pin: BLAS summation order); that test passes with default threads. No model code was changed

## Choices

- **Pictures.** The three bundled samples (astronaut, cat, coffee: they are
  scikit-image's astronaut, chelsea and coffee, stored at 256 px) plus every
  other colour photograph in `skimage.data` that loads offline: rocket,
  colorwheel, immunohistochemistry, retina, stereo_motorcycle (left view).
  Not used: `data.cat` and `data.chelsea` (the cat sample again), `logo`
  (RGBA graphic on a transparent ground), `hubble_deep_field` (almost all
  black, so PSNR measures the background), `lily` and `skin` (need a
  download). `colorwheel` is synthetic, kept because it was asked for and is
  the hardest test of colour. Every picture goes through `run()`, which
  centre-crops and resizes with `io.to_square`.
- **Per-channel PSNR** is a library helper (`channel_psnr`) because both the
  script and any later figure need it.
- **Ideal neurons are deterministic.** Checked: mouse and fly on coffee with
  `noise=False`, seeds 0 and 3, give bit-identical reconstructions (the seed
  only feeds the spike generator, which `noise=False` never makes). So one
  ideal run per picture.
- **Statistics.** The unit is the picture: each picture's real-neuron score
  is its mean over seeds, and the 95% interval is a percentile bootstrap of
  the mean over pictures (10,000 resamples, generator seed 0). With 8
  pictures the interval is approximate and somewhat narrow. The seed-to-seed
  SD is pooled over pictures (root of the mean within-picture variance).
  Comparisons across species are paired by picture.
- **Red channel.** Besides PSNR per channel, `red_share` is the share of the
  squared error that lies in the red channel (1/3 if the error were even).

## Results (128 px, 60 degrees, 8 pictures)

Real = 100 ms of spikes, mean over seeds per picture (mouse and fly 5 seeds,
human 3, astronaut 5). Ideal = no noise, one run. CI = 95% percentile
bootstrap of the mean over pictures. Seed SD = pooled within-picture SD.

| Species | Neurons | Spikes in 100 ms | PSNR real | 95% CI | SD over pictures | Seed SD | PSNR ideal | 95% CI | SSIM real | SSIM ideal |
|---|---|---|---|---|---|---|---|---|---|---|
| Human | 739,800 | 1.4e7 | 36.81 dB | 35.75 to 38.06 | 1.81 | 0.085 | 43.45 dB | 40.20 to 47.88 | 0.961 | 0.997 |
| Mouse | 19,728 | 6,600 | 14.94 dB | 13.13 to 16.86 | 2.93 | 0.238 | 15.97 dB | 13.83 to 18.31 | 0.431 | 0.595 |
| Fly | 504 | 170,000 | 14.85 dB | 13.01 to 16.76 | 2.98 | 0.061 | 15.43 dB | 13.44 to 17.63 | 0.393 | 0.459 |

Human ideal is pulled up by colorwheel (57.3 dB; a smooth synthetic
picture); without it the human ideal mean is about 41.5 dB.

Per picture, PSNR real / ideal (dB):

| Picture | Human | Mouse | Fly |
|---|---|---|---|
| astronaut | 34.8 / 38.2 | 13.6 / 14.6 | 12.9 / 13.3 |
| cat | 37.7 / 47.2 | 16.5 / 17.5 | 16.4 / 17.0 |
| coffee | 36.3 / 40.9 | 12.3 / 12.7 | 11.9 / 12.4 |
| colorwheel (synthetic) | 40.3 / 57.3 | 13.1 / 14.2 | 13.9 / 14.6 |
| immunohistochemistry | 35.6 / 40.7 | 18.1 / 19.8 | 18.1 / 18.7 |
| motorcycle | 35.1 / 39.7 | 15.1 / 15.9 | 14.7 / 15.0 |
| retina | 36.8 / 40.7 | 11.2 / 11.4 | 11.2 / 11.6 |
| rocket | 37.9 / 42.8 | 19.6 / 21.6 | 19.6 / 20.8 |

Paired over pictures (real neurons): human minus mouse 21.9 dB (CI 19.7 to
24.2), human minus fly 22.0 dB (19.9 to 24.1), human higher on 8 of 8.
Mouse minus fly 0.09 dB (CI -0.23 to 0.35): no difference with real neurons;
with ideal neurons the mouse is ahead by 0.54 dB (0.15 to 0.90).

Which picture it is matters more than which seed: the SD over pictures (2 to
3 dB for mouse and fly) is 10 to 50 times the seed SD. The 128 px samples'
numbers in AGENTS.md (human 36.3, mouse 14.1, fly 13.7) sit inside these
intervals.

## Finding: the missing red channel

- **Holds for mouse and fly: red is the worst channel on 8 of 8 pictures,**
  real and ideal neurons. Red holds 69% (mouse) and 71% (fly) of the squared
  error with real neurons, against 38% for the human (33% would be even).
  Green and blue are 7.4 dB (mouse, CI 4.5 to 10.7) and 8.3 dB (fly, 5.0 to
  12.0) above red; for the human 0.9 dB (0.05 to 2.0).
- **But "dominated" needs care.** PSNR over green and blue alone is 19.3 dB
  (mouse) and 19.8 dB (fly) against 14.9 and 14.8 over all three: a perfect
  red would add about 4.5 to 5 dB, and they would still be about 17 dB below
  the human. Red is the largest single error in their score; the coarse,
  sparse sampling is the larger cause of the gap to the human.

## What PSNR measures here

PSNR is pixel-wise squared error against the stored sRGB picture: it scores
how well the picture can be rebuilt from the code, so it punishes a missing
colour channel and lost fine detail heavily, and it says nothing about what
an animal needs to see (motion, contrast, behaviourally relevant features).
SSIM ranks the species the same way.

## Files

`scripts/statistics.py`; `results/presentation/D-runs.csv`, `D-summary.csv`,
`D-psnr.png`, `D-channels.png`, `D-grid.png`, `D-recon/` (results/ is
git-ignored; the CSVs and figures are force-added).
