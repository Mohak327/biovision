# D: statistics across pictures, seeds and species (128 px)

Branch `statistics-D`. The model and its defaults are not changed.

## Checklist

- [x] Read AGENTS.md, the swarm log, `scripts/benchmark.py`, `io.py`
- [x] `channel_psnr` in `core/metrics.py`, test first
- [x] `scripts/statistics.py`: runs to `results/presentation/D-runs.csv`, written row by row
- [x] Runs: mouse and fly (8 pictures, ideal + seeds 0-4: 48 rows each)
- [ ] Runs: human (resumed after a stall; 3 seeds for every picture first, then seeds 3-4 if time allows)
- [ ] Summary `D-summary.csv`, bootstrap CIs, per-channel PSNR, paired comparisons
- [ ] Figures `D-psnr.png`, `D-channels.png`, `D-grid.png`
- [ ] Full suite passes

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

## Interim finding (mouse and fly complete)

- **The missing red channel is the largest single error, on every picture.**
  Red is the worst channel on 8 of 8 pictures for both mouse and fly, real
  and ideal neurons. With real neurons the red channel holds 69% (mouse) and
  71% (fly) of the squared error, against 33% for the human (1/3 = even).
  Green and blue are 7.4 dB (mouse, 95% CI 4.6 to 10.8) and 8.3 dB (fly,
  5.0 to 12.0) above red. PSNR over green and blue alone is 19.3 dB (mouse)
  and 19.8 dB (fly) against 14.9 and 14.8 over all three.
- **But it is not the whole gap to the human.** Even with red ignored, mouse
  and fly stay some 15 dB below the human: their coarse sampling and fewer
  cells cost more than colour does.
