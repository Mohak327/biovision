# C: validation against biology

Workstream C of the presentation swarm (see `2026-12-08-presentation-swarm.md`).
No model code and no default is changed: analysis code, a script and figures only.

## Checklist

- [x] Read `AGENTS.md`, the swarm log, `run.py`, `scripts/benchmark.py`
- [x] Tests first, then `grating`, `grating_contrast`, `dprime`, `contrast_threshold`,
      `information_bits` in `src/biovision/analysis.py` (`tests/test_validation.py`)
- [x] Contrast sensitivity: mouse and fly (full contrast sweep)
- [x] Contrast sensitivity: human (4 frequencies, contrast 0.05, 4 seeds, 8 blanks)
- [x] Information per spike on the three samples, three species
- [x] Figures `results/presentation/C-*.png` and CSVs
- [x] Full suite passes: 406 passed. With OMP/OPENBLAS/MKL threads at 2, `test_opponency.py::test_baselines_for_mouse_and_fly_are_unchanged` failed by 3.6e-6 dB (tolerance 1e-9): floating-point order of a threaded BLAS, not a change of the model; it passes with default threads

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

### A correction found in the first results: contrast transfer

The ideal observer finds gratings that the reconstruction barely keeps. Past
the mouse's receptor Nyquist limit (0.5 c/deg) the reconstruction keeps
0.4% to 0.05% of the grating's contrast, yet d' still reaches 1 near 3-5%
contrast, because the regularized solve shrinks the spike noise at that
frequency as much as the signal. No picture would show such a grating. So the
figure also gives the **contrast transfer** (mean reconstructed contrast /
stimulus contrast), and the sensitivity curve is drawn only where the
transfer is at least 1% (open circles under 10%). **Resolution** is where the
transfer falls to 10% (log-interpolated). Past the fly's sampling limit the
read-out is the same for every contrast (d' constant, transfer 1e-6 to
1e-16): nothing gets through, and the fitted "threshold" there is meaningless.

## Results

All at 128 px across 60 degrees, real neurons, 100 ms, `run()` defaults.

### Contrast sensitivity, mouse and fly

8 seeds per grating, 16 blank seeds, contrasts 0.02, 0.05, 0.1, 0.2
(`results/presentation/C-csf.csv`, raw reads in `C-csf-<species>.csv`).

| Species | c/deg | Threshold (d' = 1) | Sensitivity | Transfer | d' at 0.02 / 0.05 / 0.1 / 0.2 |
|---|---|---|---|---|---|
| mouse | 0.05 | 0.0082 | 122 | 0.87 | 3.7 / 9.0 / 10.8 / 24.3 |
| mouse | 0.10 | 0.0057 | 176 | 0.72 | 5.9 / 12.8 / 22.1 / 31.8 |
| mouse | 0.20 | 0.0090 | 112 | 0.39 | 3.8 / 8.0 / 14.6 / 19.9 |
| mouse | 0.30 | 0.017 | 57 | 0.032 | 0.7 / 2.5 / 5.3 / 11.8 |
| mouse | 0.50 | (0.033) | (30) | 0.0044 | 0.6 / 1.3 / 3.2 / 6.0 |
| mouse | 0.70 | (0.046) | (22) | 0.0014 | 0.3 / 1.4 / 1.9 / 4.4 |
| mouse | 0.90 | (0.038) | (26) | 0.0005 | 0.8 / 1.2 / 2.6 / 5.2 |
| fly | 0.05 | 0.0058 | 172 | 0.90 | 4.6 / 10.9 / 16.7 / 34.1 |
| fly | 0.10 | 0.012 | 87 | 0.49 | 1.4 / 4.7 / 8.8 / 17.2 |
| fly | 0.20 and up | none | none | < 1e-3 | no change with contrast |

Brackets: transfer under 1%, not drawn. d' grows roughly in proportion to
contrast (ratio d'/c within a factor 2 across 10x of contrast with 8 seeds),
which supports the proportional fit.

Resolution (transfer 10%): mouse 0.25 c/deg, fly between 0.1 and 0.2 c/deg.


### Contrast sensitivity, human

Cut down for time (a human run took about 2 minutes with four agents on the
machine): 0.05, 0.2, 0.5 and 0.9 c/deg, one contrast (0.05), 4 seeds per
grating and 8 blanks. One contrast is enough under the proportional rule,
which the mouse and fly sweeps support; with d' of 37 to 520 at 5% contrast
the threshold is an extrapolation down a straight line through the origin.

| c/deg | Threshold (d' = 1) | Sensitivity | Transfer | d' at 0.05 |
|---|---|---|---|---|
| 0.05 | 0.0014 | 730 | 1.00 | 37 |
| 0.20 | 0.00024 | 4,100 | 1.00 | 206 |
| 0.50 | 0.000096 | 10,400 | 0.99 | 519 |
| 0.90 | 0.000097 | 10,400 | 0.97 | 518 |

Figure: `results/presentation/C-csf.png` (left: sensitivity with published
references; right: contrast transfer with each eye's receptor Nyquist limit).

### Contrast sensitivity compared with biology

- **Where the model agrees: the high-frequency cut-off is set by sampling.**
  The fly passes nothing above its sampling limit, 1 / (2 x 5 deg) = 0.1
  c/deg (Land 1997), and half the contrast at 0.1. The mouse keeps 39% at
  0.2 c/deg and 3% at 0.3: resolution (10% transfer) 0.25 c/deg, half the
  behavioural acuity of 0.5 c/deg (Prusky et al. 2000, Vision Res 40:2201).
  The model mouse is too blurred, not too coarsely sampled: its receptors
  reach 0.5 c/deg, and its cortex cells are tuned to 0.04 and 0.16 c/deg
  (Niell & Stryker 2008), so above 0.2 little is passed on. The human keeps
  97-100% of the contrast up to the picture's limit; the human cut-off (about
  50 c/deg) and peak (3-5 c/deg) cannot be tested at 128 px across 60 deg.
- **Where it does not: absolute sensitivity is far too high.** An ideal
  observer reading the reconstruction needs 0.6% contrast (mouse, 0.1
  c/deg), 0.6% (fly, 0.05) and 0.01-0.14% (human). Behaving mice need about
  5-10% (sensitivity 10-20; Histed et al. 2012, PNAS 109:E3226); humans at
  0.05-1 c/deg need about 1-10% (sensitivity 10-100, the low-frequency limb of
  the CSF; Campbell & Robson 1968, J Physiol 197:551). The model is 10x
  (mouse) to 100x (human) too sensitive. Its only noise is Poisson spiking
  of the counted cells, and the observer knows the grating exactly and pools
  the whole 60 degree field; real observers add noise after the retina and
  cortex, are far from ideal (efficiencies of a few percent), and do not
  integrate over 60 degrees.
- **The shape at low frequency is wrong for the human.** Real sensitivity
  rises from 0.05 to 1 c/deg by about 10x; the model's rises by 14x from
  0.05 to 0.5 and then flattens. Its rise comes from the spike noise in the
  reconstruction, which is concentrated at low frequency (the gradient prior
  is weakest there), not from a band-pass neural filter.
- The noise-free reconstruction is not tested: without noise d' is
  infinite at any contrast.

### Information per spike

Three samples (astronaut, cat, coffee), seed 0, real neurons (100 ms) and
ideal neurons (no noise). Bits about the picture's luminance, coherence bound
(`results/presentation/C-information.csv`, per band in `C-information-bands.csv`).

| Species | Bits, real (mean +- sd) | Bits, ideal | Real / ideal | Spikes per model neuron | Bits per spike | Bits per model neuron | Bits per second |
|---|---|---|---|---|---|---|---|
| human | 38,700 +- 2,200 | 50,600 | 0.77 | 20.7 | 0.0025 | 0.052 | 387,000 |
| mouse | 870 +- 220 | 2,500 | 0.34 | 0.39 | 0.11 | 0.044 | 8,700 |
| fly | 245 +- 28 | 335 | 0.73 | 333 | 0.0015 | 0.49 | 2,400 |

Per sample (real neurons), bits / spikes: human 40,404 / 16.19 M, 35,616 /
13.47 M, 40,164 / 16.19 M; mouse 1,134 / 10,492, 604 / 6,343, 864 / 6,510;
fly 284 / 176,173, 226 / 171,888, 225 / 155,425.

Where the bits are: the fly's are all below 0.1 c/deg (its sampling limit),
the mouse's below about 0.3 c/deg, the human's spread up to the picture's
1.07 c/deg limit.

### Comparison with the literature

- **Bits per spike.** Spiking neurons that encode time-varying stimuli carry
  about 1-3 bits per spike (Borst & Theunissen 1999, Nat Neurosci 2:947).
  The model is 10 (mouse) to 1000 (human, fly) times lower. This is not a
  failure of the code but of the comparison, for four reasons: (1) the
  stimulus is one static picture and the code is a spike count over 100 ms,
  so spike timing carries nothing; (2) the information is capped by the
  picture: 128 x 128 luminance values, about 16,000 degrees of freedom, and
  ideal human neurons reach 50,600 bits, about 3 bits per degree of freedom,
  so the human eye's 16 million spikes are far more than the picture can
  use; (3) cells overlap heavily (ON and OFF pairs, several cortical scales,
  three colour classes at each place), so their spikes are redundant;
  (4) a model neuron's count is the sum of the spikes of all the real cells
  it stands for (82 receptors for a human cortex cell), so "spikes" are real
  spikes. The fly's counts stand for graded photoreceptor signals at a
  2500 spikes/s resting rate, and its bits per spike has no biological
  counterpart. The mouse, sparse at 0.4 spikes per cell, is the closest.
- **Information rate.** The human model sends 0.39 Mbit/s about this
  60 degree, 128 px picture. Koch et al. (2006, Curr Biol 16:1428) estimated
  about 875 kbit/s for the guinea pig retina and about 10 Mbit/s for the
  human retina. The model's figure is below the human estimate as expected:
  128 px across 60 degrees is 1/50 of foveal resolution.
- **Spike noise costs** 23% of the human's bits, 66% of the mouse's and 27%
  of the fly's (real / ideal). The mouse is the most spike-limited, as its
  PSNR figures already showed.

## What is left

- The human CSF has one contrast and 4 seeds; more seeds and contrasts would
  give confidence intervals on the thresholds.
- An observer with internal noise (a fixed noise added to the read-out, or a
  limited pooling area) would bring the absolute sensitivity towards
  behaviour; not built, as its size would be a free parameter.
- The human CSF's peak and cut-off need a narrow field (a few degrees at
  128 px), where the human eye is not calibrated (AGENTS.md).
