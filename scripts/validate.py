"""Validate the model against known biology: contrast sensitivity and bits per spike.

    python scripts/validate.py csf --species mouse fly --seeds 8
    python scripts/validate.py csf --species human --seeds 4 --contrasts 0.05
    python scripts/validate.py info --species human mouse fly
    python scripts/validate.py plot

`csf` runs gratings and blanks through `run()` with real neurons (100 ms of
spikes, 128 px across 60 degrees) and writes every reconstruction's grating
read-out to `C-csf-<species>.csv`. `info` runs each sample once with real and
once with ideal neurons and writes the bits the reconstruction carries
(`C-information.csv`, `C-information-bands.csv`). `plot` reads those files,
writes the summary `C-csf.csv` and draws `C-csf.png` and `C-information.png`.
Run from the repository root; everything goes to results/presentation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from biovision import io
from biovision.analysis import (contrast_threshold, dprime, grating, grating_contrast,
                                information_bits, sampling_limit_cpd)
from biovision.report.style import PALETTE, new_figure
from biovision.run import run, spike_counts

FOV_DEG = 60.0
SIZE_PX = 128
OUT = Path("results/presentation")
# A whole number of cycles across 60 degrees; Nyquist of the picture is 64 cycles.
CYCLES = (3, 6, 12, 18, 30, 42, 54)
BLANK_SEED = 1000  # blanks use other seeds than gratings, so the two are independent
SPECIES = ("human", "mouse", "fly")
COLOURS = dict(zip(SPECIES, PALETTE))
# A grating whose reconstruction keeps under 1% of its contrast is not drawn on
# the sensitivity curve: the ideal observer still finds it, because the solve
# removes the noise at that frequency as strongly as the signal, but no picture
# shows it. Under 10% it is drawn open. Resolution is where the transfer falls to 10%.
TRANSFER_SHOWN = 0.01
TRANSFER_RESOLVED = 0.1


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(path: Path) -> list[dict]:
    with path.open() as file:
        return [{key: (value if key in ("species", "sample", "neurons_kind") else float(value))
                 for key, value in row.items()} for row in csv.DictReader(file)]


def measure_csf(name: str, contrasts, seeds: int, cycles=CYCLES) -> None:
    """Writes after every run and skips runs already in the file, so it can resume."""
    frequencies = [count / FOV_DEG for count in cycles]
    path =OUT / f"C-csf-{name}.csv"
    rows = _read(path) if path.exists() else []
    done = {(round(row["cpd"], 6), row["contrast"], int(row["seed"])) for row in rows}

    def read_all(picture, cpd_list, contrast, seed):
        if all((round(cpd, 6), contrast, seed) in done for cpd in cpd_list):
            return
        result = run(picture, name, fov_deg=FOV_DEG, size_px=SIZE_PX, seed=seed)
        for cpd in cpd_list:
            rows.append({"species": name, "cpd": cpd, "contrast": contrast, "seed": seed,
                         "read": grating_contrast(result.reconstructed, FOV_DEG, cpd)})
        _write(path, rows)
        print(f"{name} contrast {contrast:g} seed {seed} {result.runtime_s:.1f} s", flush=True)

    for seed in range(BLANK_SEED, BLANK_SEED + 2 * seeds):
        read_all(np.full((SIZE_PX, SIZE_PX, 3), 0.5), frequencies, 0.0, seed)
    for cpd in frequencies:
        for contrast in contrasts:
            for seed in range(seeds):
                read_all(grating(SIZE_PX, FOV_DEG, cpd, contrast), [cpd], contrast, seed)


def measure_information(names) -> None:
    """Writes after every run and skips runs already in the files, so it can resume."""
    paths = OUT / "C-information.csv", OUT / "C-information-bands.csv"
    totals, bands = ([_read(path) for path in paths] if paths[0].exists() else ([], []))
    done = {(row["species"], row["sample"], row["neurons_kind"]) for row in totals}
    for name in names:
        for sample in io.sample_names():
            for kind, noise in (("real", True), ("ideal", False)):
                if (name, sample, kind) in done:
                    continue
                result = run(io.load_sample(sample), name, fov_deg=FOV_DEG, size_px=SIZE_PX,
                             noise=noise, seed=0)
                cpd, bits = information_bits(result.original, result.reconstructed, FOV_DEG)
                spikes = float(spike_counts(result).sum()) if noise else float("nan")
                neurons = result.metrics["neurons"]
                totals.append({"species": name, "sample": sample, "neurons_kind": kind,
                               "bits": bits.sum(), "spikes": spikes, "neurons": neurons,
                               "bits_per_spike": bits.sum() / spikes,
                               "bits_per_neuron": bits.sum() / neurons,
                               "psnr_db": result.metrics["psnr_db"],
                               "sampling_limit_cpd": sampling_limit_cpd(result)})
                bands += [{"species": name, "sample": sample, "neurons_kind": kind,
                           "cpd": f, "bits": b} for f, b in zip(cpd, bits)]
                _write(paths[0], totals)
                _write(paths[1], bands)
                print(f"{name} {sample} {kind}: {bits.sum():.0f} bits, {spikes:.0f} spikes",
                      flush=True)


def summarize_csf() -> list[dict]:
    summary = []
    for name in SPECIES:
        path = OUT / f"C-csf-{name}.csv"
        if not path.exists():
            continue
        rows = _read(path)
        for cpd in sorted({row["cpd"] for row in rows if row["contrast"] > 0}):
            reads = {}
            for row in rows:
                if np.isclose(row["cpd"], cpd):
                    reads.setdefault(row["contrast"], []).append(row["read"])
            blank = reads.pop(0.0)
            contrasts = sorted(reads)
            dprimes = [dprime(reads[c], blank) for c in contrasts]
            threshold = contrast_threshold(contrasts, dprimes)
            transfer = np.mean([(np.mean(reads[c]) - np.mean(blank)) / c for c in contrasts])
            summary.append({"species": name, "cpd": cpd, "threshold": threshold,
                            "sensitivity": 1.0 / threshold, "transfer": transfer,
                            "noise_sd": float(np.std(blank, ddof=1)),
                            "dprimes": " ".join(f"{c:g}:{d:.2f}" for c, d in zip(contrasts, dprimes)),
                            "seeds": len(reads[contrasts[0]]), "blanks": len(blank)})
    _write(OUT / "C-csf.csv", summary)
    return summary


def human_csf_shape(cpd):
    """An illustrative human CSF of the form a f exp(-b f) (Movshon & Kiorpes
    1988), peak 200 at 4 cycles/degree, falling to 1 near 40-50 cycles/degree."""
    return 200.0 * (cpd / 4.0) * np.exp(1.0 - cpd / 4.0)


def plot_csf(summary: list[dict]) -> None:
    figure, axes = new_figure(1, 2, width=11.0, height=4.4)
    axis, right = axes[0]
    nyquist = SIZE_PX / (2.0 * FOV_DEG)
    for panel in axes[0]:
        panel.axvspan(nyquist, 100, color="0.92", lw=0)
        panel.set_xscale("log")
        panel.set_xlabel("spatial frequency (cycles/degree)")
    axis.text(nyquist * 1.1, 8000, "beyond the 128 px picture\n(Nyquist 1.07 c/deg)",
              fontsize=7, color="0.4")
    for name, limit in (("mouse", 0.5), ("fly", 0.1)):
        right.axvline(limit, color=COLOURS[name], ls=":", lw=1)
    for name in SPECIES:
        points = [row for row in summary if row["species"] == name]
        if points:
            right.plot([row["cpd"] for row in points],
                       [max(row["transfer"], 1e-6) for row in points],
                       marker="o", color=COLOURS[name], label=name)
    right.axhline(TRANSFER_SHOWN, color="0.5", lw=0.8, ls="--")
    right.axhline(TRANSFER_RESOLVED, color="0.5", lw=0.8)
    right.set_yscale("log")
    right.set_xlim(0.03, 2)
    right.set_ylim(1e-5, 2)
    right.set_ylabel("reconstructed contrast / stimulus contrast")
    right.set_title("Contrast transfer (dotted: receptor Nyquist limit)")
    right.legend(fontsize=7, loc="lower left")
    f = np.geomspace(0.03, 60, 200)
    axis.plot(f, human_csf_shape(f), color=COLOURS["human"], ls=":", lw=1.2,
              label="human, published shape (peak 3-5 c/deg, cutoff ~50)")
    axis.plot([0.5], [1.0], marker="v", ms=9, color=COLOURS["mouse"], ls="none",
              label="mouse acuity 0.5 c/deg (Prusky et al. 2000)")
    axis.plot([0.1, 0.1], [10, 20], color=COLOURS["mouse"], lw=4, alpha=0.4,
              label="mouse peak sensitivity 10-20 (Histed et al. 2012)")
    axis.plot([0.1], [1.0], marker="v", ms=9, color=COLOURS["fly"], ls="none",
              label="fly sampling limit, 5 deg ommatidia (Land 1997)")
    for name in SPECIES:
        points = [row for row in summary if row["species"] == name
                  and row["transfer"] >= TRANSFER_SHOWN]
        if points:
            axis.plot([row["cpd"] for row in points], [row["sensitivity"] for row in points],
                      color=COLOURS[name], label=f"{name}, model (d' = 1)")
            for row in points:
                resolved = row["transfer"] >= TRANSFER_RESOLVED
                axis.plot(row["cpd"], row["sensitivity"], marker="o", color=COLOURS[name],
                          mfc=COLOURS[name] if resolved else "white")
    axis.set_yscale("log")
    axis.set_xlim(0.03, 60)
    axis.set_ylim(0.8, 30000)
    axis.set_ylabel("contrast sensitivity (1 / threshold contrast)")
    axis.set_title("Ideal observer on the reconstruction, 100 ms of spikes\n"
                   "(open: under 10% of the contrast reconstructed)")
    axis.legend(fontsize=6.5, loc="lower right", frameon=True, framealpha=0.9)
    figure.savefig(OUT / "C-csf.png")


def plot_information() -> None:
    totals, bands = _read(OUT / "C-information.csv"), _read(OUT / "C-information-bands.csv")
    figure, axes = new_figure(1, 2, width=9.0, height=3.8)
    left, right = axes[0]
    for name in SPECIES:
        for kind, style in (("real", "-"), ("ideal", "--")):
            rows = [row for row in bands if row["species"] == name and row["neurons_kind"] == kind]
            if not rows:
                continue
            samples = sorted({row["sample"] for row in rows})
            cpd = np.array([row["cpd"] for row in rows if row["sample"] == samples[0]])
            cumulative = np.mean([np.cumsum([row["bits"] for row in rows if row["sample"] == s])
                                  for s in samples], axis=0)
            left.plot(cpd, cumulative / 1000.0, style, color=COLOURS[name],
                      label=f"{name}, {kind} neurons")
    left.set_xlabel("spatial frequency (cycles/degree)")
    left.set_ylabel("kbits about luminance, up to this frequency")
    left.set_yscale("log")
    left.set_title("Where the bits are (mean of 3 samples)")
    left.legend(fontsize=7)
    names = [name for name in SPECIES if any(row["species"] == name for row in totals)]
    real = {name: [row for row in totals if row["species"] == name
                   and row["neurons_kind"] == "real"] for name in names}
    values = [np.mean([row["bits_per_spike"] for row in real[name]]) for name in names]
    spread = [np.std([row["bits_per_spike"] for row in real[name]]) for name in names]
    right.axhspan(1.0, 3.0, color="0.9", lw=0, label="typical spiking neurons, 1-3 bits/spike\n"
                                                      "(Borst & Theunissen 1999)")
    right.bar(names, values, yerr=spread, color=[COLOURS[name] for name in names])
    for index, value in enumerate(values):
        right.text(index, value, f"{value:.2g}", ha="center", va="bottom", fontsize=8)
    right.set_ylabel("bits per spike (lower bound)")
    right.set_yscale("log")
    right.set_title("Bits per spike, 100 ms, real neurons")
    right.legend(fontsize=7, loc="upper right")
    figure.savefig(OUT / "C-information.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("csf", "info", "plot"))
    parser.add_argument("--species", nargs="+", default=list(SPECIES))
    parser.add_argument("--seeds", type=int, default=8, help="noise seeds per grating")
    parser.add_argument("--contrasts", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--cycles", type=int, nargs="+", default=list(CYCLES),
                        help="grating cycles across the 60 degree field")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "csf":
        for name in args.species:
            measure_csf(name, args.contrasts, args.seeds, args.cycles)
    elif args.step == "info":
        measure_information(args.species)
    else:
        summary = summarize_csf()
        for row in summary:
            print(row)
        if summary:
            plot_csf(summary)
        if (OUT / "C-information.csv").exists():
            plot_information()


if __name__ == "__main__":
    main()
