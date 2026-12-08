# C: validation against biology

Workstream C of the presentation swarm (see `2026-12-08-presentation-swarm.md`).
No model code and no default is changed: analysis code, a script and figures only.

## Checklist

- [x] Read `AGENTS.md`, the swarm log, `run.py`, `scripts/benchmark.py`
- [x] Tests first, then `grating`, `grating_contrast`, `dprime`, `contrast_threshold`,
      `information_bits` in `src/biovision/analysis.py` (`tests/test_validation.py`)
- [ ] Contrast sensitivity: mouse and fly (full contrast sweep)
- [ ] Contrast sensitivity: human (fewer runs)
- [ ] Information per spike on the three samples, three species
- [ ] Figures `results/presentation/C-*.png` and CSVs
- [ ] Full suite passes

## Method choices

### Contrast sensitivity

- Stimulus: a grey vertical cosine grating, mean 0.5, Michelson contrast c,
  across the 60 degree field at 128 px. Frequencies are chosen so a whole
  number of cycles fits the field (cycles = 60 x cpd), so the grating has an
  exact mean and is orthogonal to every other tested frequency.
- The pixel grid sets the band that can be tested: Nyquist is 128 / (2 x 60)
  = 1.07 cycles/degree. Every human CSF feature (peak 3-5 c/deg, cutoff
  about 50 c/deg) lies above it. The test can reach the mouse's whole range
  (acuity 0.5 c/deg) and the fly's (sampling limit 0.1 c/deg at a 5 degree
  interommatidial angle).
- Observer: the reconstruction is read by projecting its luminance onto the
  grating's own cosine (`grating_contrast`): an ideal observer that knows the
  frequency and phase (signal known exactly). Detection criterion: d' = 1
  between that read-out on the grating and on a blank, over noise seeds
  (real neurons, 100 ms of spikes). Different seeds are used for grating and
  blank runs, so the two are independent.
- Threshold: decoder and code are linear in contrast up to clipping, so d' is
  proportional to contrast. The slope is fitted through the origin over the
  tested contrasts, and the threshold is 1 / slope. Sensitivity = 1 / threshold.

### Information per spike

- `information_bits`: a Gaussian-channel lower bound from the coherence
  between the true and the reconstructed luminance in rings of spatial
  frequency 2 cycles/picture wide (Borst & Theunissen 1999). Each real degree
  of freedom in a ring carries -0.5 log2(1 - coherence) bits; the 1/d bias
  of the coherence of unrelated pictures is subtracted. Luminance only: the
  colour channels are correlated and adding them would count the same bits
  more than once.
- Bits per spike = bits / all spikes in the 100 ms window
  (`spike_counts(result).sum()`); bits per neuron = bits / `metrics["neurons"]`.

## Results

(filled in as they are measured)
