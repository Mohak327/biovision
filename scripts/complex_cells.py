"""Phase 11 as an analysis: how much of the picture survives when the cortex
reports only the energy of each quadrature pair of simple cells (complex cells).

Ideal neurons, human eye. The cortex's oriented cells come in pairs, a cosine
and a sine Gabor at the same place, scale and orientation (`gabor_bank`). A
complex cell reports the pair's amplitude sqrt(c^2 + s^2) and discards its
phase. The non-oriented (mean-level) cells are kept as they are.

Decoding without phase is not a linear inverse. This uses alternating
projections (Gerchberg-Saxton / Fienup error reduction): start from the
picture rebuilt from the mean-level cells alone, then repeat: compute the
pairs' responses to the current estimate, keep their phase, replace their
amplitude by the measured one, and rebuild with the package's linear decoder.

Run from the repository root: python scripts/complex_cells.py --size 64
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from biovision import io
from biovision.core.decoder import Decoder
from biovision.core.metrics import psnr, ssim
from biovision.core.pipeline import NeuralCode, Pipeline
from biovision.run import LAM_FLOOR, build_pipeline
from biovision.species.eye import MIN_SPACING_PX
from biovision.stages.mosaic import square_lattice

N_ORIENTATIONS = 4
SIGMA_RATIO = 0.4


def pair_rows(eye: Pipeline):
    """Rows of the cortex output: (mean-level rows, cosine rows, sine rows), as
    `gabor_bank` lays them out: coarsest scale first; in it, the Gaussian
    cells, then for each orientation a block of cosine and a block of sine cells."""
    params, size = eye.metadata["params"], eye.field.size_px
    scales = [(eye.field.to_px(1.0 / sf), kept) for sf, kept in
              zip(params.cortex_sf_cpd, params.cortex_types or (None,) * len(params.cortex_sf_cpd))]
    scales = sorted([s for s in scales if s[0] >= 2.0 * MIN_SPACING_PX], key=lambda s: -s[0])
    n_types = 3
    mean_level, cosine, sine, start = [], [], [], 0
    for index, (wavelength, kept) in enumerate(scales):
        spacing = max(SIGMA_RATIO * wavelength, MIN_SPACING_PX)
        n = len(square_lattice(size, spacing)) * (n_types if kept is None else len(kept))
        if index == 0:
            mean_level.append(np.arange(start, start + n))
            start += n
        for _ in range(N_ORIENTATIONS):
            cosine.append(np.arange(start, start + n))
            sine.append(np.arange(start + n, start + 2 * n))
            start += 2 * n
    assert start == eye.out_shape[0], (start, eye.out_shape)
    return np.concatenate(mean_level), np.concatenate(cosine), np.concatenate(sine)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out", default="results/presentation")
    parser.add_argument("--samples", nargs="*", default=io.sample_names())
    args = parser.parse_args()
    eye = build_pipeline("human", args.size, 60.0)
    linear = Pipeline("cortex", eye.field, eye.linear_stages)
    operator = linear.linear_operator()
    decoder = Decoder(linear, LAM_FLOOR)
    mean_level, cosine, sine = pair_rows(eye)

    def rebuild(drive):
        return decoder.decode(NeuralCode(drive, {}, "cortex")).image

    rows, shown = [], None
    for name in args.samples:
        picture = io.to_square(io.load_sample(name), args.size)
        truth = operator.matvec(picture.transpose(2, 0, 1).ravel())
        amplitude = np.hypot(truth[cosine], truth[sine])
        simple = rebuild(truth).transpose(1, 2, 0)
        only_mean = truth.copy()
        only_mean[cosine] = only_mean[sine] = 0.0
        estimate = rebuild(only_mean)
        history = [psnr(picture, estimate.transpose(1, 2, 0))]
        for _ in range(args.steps):
            response = operator.matvec(estimate.ravel())
            phase = np.arctan2(response[sine], response[cosine])
            drive = truth.copy()  # mean-level rows as measured
            drive[cosine], drive[sine] = amplitude * np.cos(phase), amplitude * np.sin(phase)
            estimate = rebuild(drive)
            history.append(psnr(picture, estimate.transpose(1, 2, 0)))
        energy = estimate.transpose(1, 2, 0)
        row = {"sample": name, "size": args.size, "simple_psnr": psnr(picture, simple),
               "simple_ssim": ssim(picture, simple), "mean_only_psnr": history[0],
               "energy_psnr": history[-1], "energy_ssim": ssim(picture, energy),
               "best_step_psnr": max(history), "history": history}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
        if shown is None:
            shown = (picture, simple, energy, row)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"B-complex-cells-{args.size}.json").write_text(json.dumps(rows, indent=1))
    print("mean simple", np.mean([r["simple_psnr"] for r in rows]),
          "mean energy", np.mean([r["energy_psnr"] for r in rows]),
          "mean only mean-level", np.mean([r["mean_only_psnr"] for r in rows]))

    picture, simple, energy, row = shown
    figure = Figure(figsize=(12, 4.4), dpi=150)
    panels = [(picture, "Seen"),
              (simple, f"Simple cells (phase kept)\n{row['simple_psnr']:.1f} dB"),
              (energy, f"Complex cells (energy only)\n{row['energy_psnr']:.1f} dB")]
    for index, (image, title) in enumerate(panels):
        axes = figure.add_subplot(1, 3, index + 1)
        axes.imshow(np.clip(image, 0.0, 1.0))
        axes.set_title(title, fontsize=12)
        axes.set_axis_off()
    figure.suptitle(f"Human eye, {args.size} px, ideal neurons", fontsize=13)
    figure.tight_layout()
    figure.savefig(out / f"B-complex-cells-{args.size}.png")


if __name__ == "__main__":
    main()
