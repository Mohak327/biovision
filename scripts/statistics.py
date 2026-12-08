"""Measure reconstruction quality over many pictures and seeds, with confidence intervals.

Runs every species on every picture across 60 degrees at one size: with real
neurons (100 ms of spikes) once per seed, and with ideal neurons (no noise)
once, since that run has no randomness. Each run is appended to
`D-runs.csv` as it finishes, and a second call skips the runs already there.
`--summarize` reads that file and writes `D-summary.csv` and the figures.

Run from the repository root:
    python scripts/statistics.py --species mouse fly
    python scripts/statistics.py --species human --seeds 5
    python scripts/statistics.py --summarize
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from skimage import data

from biovision import io
from biovision.core.metrics import channel_psnr
from biovision.run import run

FOV_DEG = 60.0
WINDOW_MS = 100.0
SPECIES = ("human", "mouse", "fly")
# The bundled samples, then every other colour photograph in skimage.data that
# loads offline. data.cat and data.chelsea are the cat sample again.
SKIMAGE = {
    "rocket": data.rocket,
    "colorwheel": data.colorwheel,
    "immunohistochemistry": data.immunohistochemistry,
    "retina": data.retina,
    "motorcycle": lambda: data.stereo_motorcycle()[0],
}
GRID_IMAGES = ("astronaut", "cat", "coffee", "rocket")
FIELDS = ("species", "image", "condition", "seed", "psnr_db", "ssim", "psnr_r", "psnr_g",
          "psnr_b", "neurons", "total_spikes", "lam", "runtime_s")
METRICS = ("psnr_db", "ssim", "psnr_r", "psnr_g", "psnr_b", "red_share", "psnr_gb")
BOOTSTRAPS = 10_000


def image_names() -> list[str]:
    return io.sample_names() + list(SKIMAGE)


def load(name: str) -> np.ndarray:
    return io.load_sample(name) if name in io.sample_names() else io.as_rgb(SKIMAGE[name]())


def done_keys(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    with path.open(newline="") as file:
        return {(r["species"], r["image"], r["condition"], r["seed"]) for r in csv.DictReader(file)}


def measure(args) -> None:
    runs = args.out / "D-runs.csv"
    recon = args.out / "D-recon"
    recon.mkdir(parents=True, exist_ok=True)
    done = done_keys(runs)
    new_file = not runs.is_file()
    with runs.open("a", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        if new_file:
            writer.writeheader()
        for species in args.species:
            for name in args.images or image_names():
                picture = load(name)
                plan = [("ideal", 0, False)] + [("real", s, True) for s in range(args.seeds)]
                for condition, seed, noise in plan:
                    key = (species, name, condition, str(seed))
                    if key in done:
                        continue
                    result = run(picture, species, fov_deg=FOV_DEG, size_px=args.size,
                                 window_ms=WINDOW_MS, noise=noise, seed=seed)
                    red, green, blue = channel_psnr(result.original, result.reconstructed)
                    writer.writerow({
                        "species": species, "image": name, "condition": condition,
                        "seed": seed, "psnr_db": result.metrics["psnr_db"],
                        "ssim": result.metrics["ssim"], "psnr_r": red, "psnr_g": green,
                        "psnr_b": blue, "neurons": int(result.metrics["neurons"]),
                        "total_spikes": float(np.sum(result.code.responses)),
                        "lam": result.settings.lam, "runtime_s": round(result.runtime_s, 2)})
                    file.flush()
                    if seed == 0:
                        pixels = np.round(np.clip(result.reconstructed, 0, 1) * 255)
                        Image.fromarray(pixels.astype(np.uint8)).save(
                            recon / f"{species}-{name}-{condition}.png")
                    print(f"{species:<6}{name:<22}{condition:<6}seed {seed}  "
                          f"{result.metrics['psnr_db']:6.2f} dB  {result.runtime_s:5.1f} s",
                          flush=True)


def read_runs(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for field in FIELDS[3:]:
            row[field] = float(row[field])
        # The share of the squared error that is in the red channel.
        mse = [10 ** (-row[f"psnr_{c}"] / 10) for c in "rgb"]
        row["red_share"] = mse[0] / sum(mse)
        # PSNR over green and blue only: the score if red were rebuilt perfectly.
        row["psnr_gb"] = -10 * np.log10((mse[1] + mse[2]) / 2)
    return rows


def bootstrap_ci(values, rng, level=0.95) -> tuple[float, float]:
    """Percentile interval of the mean, resampling the values (one per picture)."""
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), (BOOTSTRAPS, len(values)))].mean(axis=1)
    tail = 100 * (1 - level) / 2
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def per_image(rows, species, condition, metric) -> dict[str, list[float]]:
    """Each picture's values over seeds."""
    out: dict[str, list[float]] = {}
    for r in rows:
        if r["species"] == species and r["condition"] == condition:
            out.setdefault(r["image"], []).append(r[metric])
    return out


def summarize(args) -> None:
    rows = read_runs(args.out / "D-runs.csv")
    rng = np.random.default_rng(0)
    names = [n for n in image_names() if any(r["image"] == n for r in rows)]
    summary = []
    for species in SPECIES:
        for condition in ("real", "ideal"):
            for metric in METRICS + ("neurons", "total_spikes"):
                values = per_image(rows, species, condition, metric)
                if not values:
                    continue
                means = np.array([np.mean(values[n]) for n in names if n in values])
                spread = [np.var(v, ddof=1) for v in values.values() if len(v) > 1]
                low, high = bootstrap_ci(means, rng)
                summary.append({
                    "group": species, "condition": condition, "metric": metric,
                    "n_images": len(means), "seeds": max(len(v) for v in values.values()),
                    "mean": means.mean(), "sd": means.std(ddof=1), "ci_low": low,
                    "ci_high": high,
                    "seed_sd": np.sqrt(np.mean(spread)) if spread else ""})
    # Paired across species: the same pictures, real neurons, mean over seeds.
    for one, two in (("human", "mouse"), ("human", "fly"), ("mouse", "fly")):
        for condition in ("real", "ideal"):
            a = per_image(rows, one, condition, "psnr_db")
            b = per_image(rows, two, condition, "psnr_db")
            shared = [n for n in names if n in a and n in b]
            if len(shared) < 2:
                continue
            diff = np.array([np.mean(a[n]) - np.mean(b[n]) for n in shared])
            low, high = bootstrap_ci(diff, rng)
            summary.append({
                "group": f"{one}-{two}", "condition": condition, "metric": "psnr_db difference",
                "n_images": len(diff), "seeds": "", "mean": diff.mean(),
                "sd": diff.std(ddof=1), "ci_low": low, "ci_high": high,
                "seed_sd": f"{one} higher on {int(np.sum(diff > 0))} of {len(diff)}"})
    # The red channel against the mean of green and blue, paired per picture.
    for species in SPECIES:
        for condition in ("real", "ideal"):
            red = per_image(rows, species, condition, "psnr_r")
            green = per_image(rows, species, condition, "psnr_g")
            blue = per_image(rows, species, condition, "psnr_b")
            if len(red) < 2:
                continue
            gap = np.array([(np.mean(green[n]) + np.mean(blue[n])) / 2 - np.mean(red[n])
                            for n in names if n in red])
            low, high = bootstrap_ci(gap, rng)
            summary.append({
                "group": species, "condition": condition,
                "metric": "psnr green-blue mean minus red", "n_images": len(gap), "seeds": "",
                "mean": gap.mean(), "sd": gap.std(ddof=1), "ci_low": low, "ci_high": high,
                "seed_sd": f"red worst on {int(np.sum(gap > 0))} of {len(gap)}"})
    with (args.out / "D-summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, ("group", "condition", "metric", "n_images", "seeds",
                                       "mean", "sd", "ci_low", "ci_high", "seed_sd"))
        writer.writeheader()
        for entry in summary:
            writer.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v)
                             for k, v in entry.items()})
    for entry in summary:
        if entry["metric"] in ("psnr_db", "ssim", "red_share", "psnr_gb") or "minus" in entry["metric"] \
                or "difference" in entry["metric"]:
            seed_sd = entry["seed_sd"]
            seed_sd = f"{seed_sd:.3f}" if isinstance(seed_sd, float) else seed_sd
            print(f"| {entry['group']} | {entry['condition']} | {entry['metric']} | "
                  f"{entry['n_images']} | {entry['mean']:.3f} | {entry['sd']:.3f} | "
                  f"{entry['ci_low']:.3f} to {entry['ci_high']:.3f} | {seed_sd} |")
    figure_psnr(rows, names, summary, args.out / "D-psnr.png")
    figure_channels(rows, names, args.out / "D-channels.png", rng)
    figure_grid(rows, args.out, args.size)


def figure_psnr(rows, names, summary, path: Path) -> None:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    colours = {"real": "#1f5fa8", "ideal": "#b0661c"}
    labels = {"real": "real neurons, 100 ms", "ideal": "ideal neurons (no noise)"}
    jitter = np.random.default_rng(1)
    for index, species in enumerate(SPECIES):
        for offset, condition in ((-0.17, "real"), (0.17, "ideal")):
            values = per_image(rows, species, condition, "psnr_db")
            if not values:
                continue
            points = [np.mean(values[n]) for n in names if n in values]
            x = index + offset
            axes.scatter(x + jitter.uniform(-0.05, 0.05, len(points)), points, s=14,
                         color=colours[condition], alpha=0.45, linewidths=0)
            entry = next(e for e in summary if e["group"] == species
                         and e["condition"] == condition and e["metric"] == "psnr_db")
            axes.errorbar(x, entry["mean"], yerr=[[entry["mean"] - entry["ci_low"]],
                                                  [entry["ci_high"] - entry["mean"]]],
                          fmt="o", color=colours[condition], capsize=5, markersize=7,
                          label=labels.pop(condition, None))
    axes.set_xticks(range(len(SPECIES)), [s.capitalize() for s in SPECIES])
    axes.set_ylabel("PSNR (dB)")
    axes.set_title(f"Reconstruction quality over {len(names)} pictures, 128 px, 60 degrees\n"
                   "mean and 95% bootstrap CI over pictures; dots are pictures", fontsize=10)
    axes.grid(axis="y", alpha=0.3)
    axes.legend(frameon=False)
    figure.savefig(path, dpi=200)


def figure_channels(rows, names, path: Path, rng) -> None:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    colours = {"r": "#c0392b", "g": "#2e8b57", "b": "#2c5aa0"}
    labels = {"r": "red", "g": "green", "b": "blue"}
    for index, species in enumerate(SPECIES):
        for offset, channel in zip((-0.22, 0.0, 0.22), "rgb"):
            values = per_image(rows, species, "real", f"psnr_{channel}")
            if not values:
                continue
            points = np.array([np.mean(values[n]) for n in names if n in values])
            low, high = bootstrap_ci(points, rng)
            x = index + offset
            axes.scatter(np.full(len(points), x), points, s=12, color=colours[channel],
                         alpha=0.4, linewidths=0)
            axes.errorbar(x, points.mean(), yerr=[[points.mean() - low], [high - points.mean()]],
                          fmt="s", color=colours[channel], capsize=4, markersize=7,
                          label=labels.pop(channel, None))
    axes.set_xticks(range(len(SPECIES)), [s.capitalize() for s in SPECIES])
    axes.set_ylabel("PSNR of one channel (dB)")
    axes.set_title("PSNR per colour channel, real neurons, 100 ms\n"
                   "mouse and fly have no red-sensitive receptor", fontsize=10)
    axes.grid(axis="y", alpha=0.3)
    axes.legend(frameon=False)
    figure.savefig(path, dpi=200)


def figure_grid(rows, out: Path, size: int) -> None:
    columns = ("original",) + SPECIES
    figure = Figure(figsize=(2.2 * len(columns), 2.3 * len(GRID_IMAGES)), layout="constrained")
    axes = figure.subplots(len(GRID_IMAGES), len(columns))
    for i, name in enumerate(GRID_IMAGES):
        for j, column in enumerate(columns):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if column == "original":
                ax.imshow(io.to_square(load(name), size))
                ax.set_ylabel(name, fontsize=10)
                title = "original"
            else:
                picture = out / "D-recon" / f"{column}-{name}-real.png"
                if not picture.is_file():
                    continue
                ax.imshow(np.asarray(Image.open(picture)))
                seeds = per_image(rows, column, "real", "psnr_db").get(name, [])
                title = f"{column}, {np.mean(seeds):.1f} dB" if seeds else column
            if i == 0 or column != "original":
                ax.set_title(title, fontsize=9)
    figure.suptitle("Reconstructions from 100 ms of spikes (seed 0), 128 px, 60 degrees "
                    "(PSNR is the mean over seeds)", fontsize=10)
    figure.savefig(out / "D-grid.png", dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=128, help="picture size in pixels")
    parser.add_argument("--species", nargs="+", default=list(SPECIES))
    parser.add_argument("--images", nargs="+", default=None, help="default: every picture")
    parser.add_argument("--seeds", type=int, default=5, help="seeds 0 to N-1 with real neurons")
    parser.add_argument("--out", type=Path, default=Path("results/presentation"))
    parser.add_argument("--summarize", action="store_true",
                        help="write the summary and figures from the runs already made")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
