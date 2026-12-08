# D: statistics across pictures, seeds and species (128 px)

Branch `statistics-D`. The model and its defaults are not changed.

## Checklist

- [x] Read AGENTS.md, the swarm log, `scripts/benchmark.py`, `io.py`
- [x] `channel_psnr` in `core/metrics.py`, test first
- [ ] `scripts/statistics.py`: runs to `results/presentation/D-runs.csv`, written row by row
- [ ] Runs: mouse and fly, then human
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
