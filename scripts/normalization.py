"""Measure divisive normalization (phase 4): the human eye with and without it.

Runs every bundled sample at full contrast and at a fifth of it (around
mid-grey), with real neurons (100 ms of spikes, seed 0) and ideal ones,
without and with `normalized=True`. Prints one line per run, a table of
means, and draws the slide figure from the first sample at low contrast.

Run from the repository root: python scripts/normalization.py --size 128
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from biovision import io
from biovision.run import run

LOW_CONTRAST = 0.2


def faint(picture: np.ndarray, contrast: float) -> np.ndarray:
    return 0.5 + contrast * (picture - 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--out", default="results/presentation")
    parser.add_argument("--samples", nargs="*", default=io.sample_names())
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, shown = [], {}
    for name in args.samples:
        picture = io.to_square(io.load_sample(name), args.size)
        for contrast in (1.0, LOW_CONTRAST):
            seen = faint(picture, contrast)
            for noise in (True, False):
                for normalized in (False, True):
                    result = run(seen, "human", size_px=args.size, noise=noise, seed=0,
                                 normalized=normalized)
                    row = {"sample": name, "contrast": contrast, "noise": noise,
                           "normalized": normalized,
                           "psnr_db": result.metrics["psnr_db"], "ssim": result.metrics["ssim"],
                           "mean_spikes": result.metrics["mean_spikes"],
                           "iterations": result.reconstruction.iterations,
                           "lam": result.settings.lam, "seconds": result.runtime_s}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    (out / f"B-normalization-{args.size}.json").write_text(
                        json.dumps(rows, indent=1))
                    if name == args.samples[0] and contrast == LOW_CONTRAST and noise:
                        shown[normalized] = (result.original, result.reconstructed,
                                             result.metrics["psnr_db"])
    print(f"\nhuman, {args.size} px, mean of {len(args.samples)} samples")
    print(f"{'contrast':>9}{'neurons':>8}{'default':>10}{'normalized':>12}{'change':>9}"
          f"{'spikes x':>10}")
    for contrast in (1.0, LOW_CONTRAST):
        for noise in (True, False):
            def mean(key, normalized):
                return np.mean([r[key] for r in rows if r["contrast"] == contrast
                                and r["noise"] == noise and r["normalized"] == normalized])
            plain, normed = mean("psnr_db", False), mean("psnr_db", True)
            spikes = mean("mean_spikes", True) / mean("mean_spikes", False)
            print(f"{contrast:>9.1f}{'real' if noise else 'ideal':>8}{plain:>8.2f} dB"
                  f"{normed:>9.2f} dB{normed - plain:>+8.2f}{spikes:>10.2f}")

    figure = Figure(figsize=(12, 8.4), dpi=150)
    panels = [(shown[False][0], f"Seen: contrast {LOW_CONTRAST:g} around mid-grey"),
              (shown[False][1], f"Rebuilt, no normalization\n{shown[False][2]:.1f} dB"),
              (shown[True][1], f"Rebuilt, with divisive normalization\n{shown[True][2]:.1f} dB")]
    for index, (image, title) in enumerate(panels):
        for row, stretch in enumerate((1.0, 1.0 / LOW_CONTRAST)):
            axes = figure.add_subplot(2, 3, 3 * row + index + 1)
            axes.imshow(np.clip(faint(image, stretch), 0.0, 1.0))
            axes.set_title(title if row == 0 else f"the same, contrast x{stretch:g} to view",
                           fontsize=11)
            axes.set_axis_off()
    figure.suptitle(f"Human eye, {args.size} px across 60 degrees, 100 ms of spikes",
                    fontsize=13)
    figure.tight_layout()
    figure.savefig(out / "B-normalization.png")


if __name__ == "__main__":
    main()
