"""Measure cortical magnification (`cortex_e2_deg`) and draw error against eccentricity.

Human eye across 60 degrees, every sample, real neurons (100 ms, seed 0) and
ideal neurons, with the spikes shared evenly (0) and by cortical magnification.
Each run's numbers are appended to a JSON file as it finishes, so a long
measurement can be stopped and resumed; `--plot` draws the figure from it.

Run from the repository root:
    python scripts/foveation.py --size 128 --out results/presentation/A-foveation.json
    python scripts/foveation.py --plot --out results/presentation/A-foveation.json
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from biovision import io
from biovision.run import build_pipeline, run
from biovision.species import human

FOV_DEG = 60.0
BIN_DEG = 3.0


def error_by_eccentricity(original, rebuilt, size):
    """Mean squared error in rings of BIN_DEG degrees round the centre of gaze."""
    centre = (size - 1) / 2.0
    rows, cols = np.indices((size, size))
    eccentricity = np.hypot(rows - centre, cols - centre) * FOV_DEG / size
    rings = (eccentricity // BIN_DEG).astype(int)
    squared = np.mean((original - rebuilt) ** 2, axis=2)
    return [float(np.mean(squared[rings == k])) for k in range(rings.max() + 1)]


def measure(size, e2s, out):
    done = json.loads(out.read_text()) if out.exists() else []
    seen = {(r["size"], r["e2"], r["noise"], r["sample"]) for r in done}
    base = human.PARAMS
    for e2 in e2s:
        human.PARAMS = replace(base, cortex_e2_deg=e2)
        build_pipeline.cache_clear()
        for noise in (True, False):
            for name in io.sample_names():
                if (size, e2, noise, name) in seen:
                    continue
                result = run(io.load_sample(name), "human", fov_deg=FOV_DEG, size_px=size,
                             noise=noise, seed=0, foveated=bool(e2))
                done.append({"size": size, "e2": e2, "noise": noise, "sample": name,
                             "psnr_db": result.metrics["psnr_db"],
                             "ssim": result.metrics["ssim"],
                             "rings": error_by_eccentricity(result.original,
                                                            result.reconstructed, size)})
                out.write_text(json.dumps(done, indent=1))
                print(size, e2, noise, name, round(result.metrics["psnr_db"], 2), flush=True)
    human.PARAMS = base


def plot(out, size):
    runs = [r for r in json.loads(out.read_text()) if r["size"] == size]
    figure = Figure(figsize=(8, 4.5), dpi=150)
    axes = figure.add_subplot()
    lines = [(0.0, True, "Spikes shared evenly, real neurons", "#257de0", "-"),
             (0.75, True, "Cortical magnification, real neurons", "#f47230", "-"),
             (0.0, False, "Ideal neurons (the same either way)", "#666666", "--")]
    for e2, noise, label, colour, style in lines:
        chosen = [r["rings"] for r in runs if r["e2"] == e2 and r["noise"] == noise]
        if not chosen:
            continue
        n = min(len(c) for c in chosen)
        mse = np.mean([c[:n] for c in chosen], axis=0)
        centres = (np.arange(n) + 0.5) * BIN_DEG
        axes.plot(centres, 10 * np.log10(1.0 / mse), style, color=colour, lw=2,
                  marker="o", ms=4, label=label)
    axes.set_xlabel("Eccentricity (degrees from the centre of gaze)")
    axes.set_ylabel("Local PSNR (dB)")
    axes.set_title(f"Human eye, {size} px across 60 degrees: where the picture is lost",
                   loc="left", fontsize=11)
    axes.grid(alpha=0.25)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    path = out.with_name(f"A-error-vs-eccentricity-{size}px.png")
    figure.savefig(path)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--e2", type=float, nargs="+", default=[0.0, 0.75])
    parser.add_argument("--out", type=Path, default=Path("results/presentation/A-foveation.json"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.plot:
        plot(args.out, args.size)
    else:
        measure(args.size, args.e2, args.out)


if __name__ == "__main__":
    main()
