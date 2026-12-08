"""Experiments built on run(): comparisons across species and parameter sweeps."""
import numpy as np

from .core.registry import species
from .run import RunResult, run

DEFAULT_WINDOWS_MS = (10.0, 30.0, 100.0, 300.0, 1000.0)
DEFAULT_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
DEFAULT_DENSITIES = (0.25, 1.0, 4.0, 16.0)
DEFAULT_LOOKS = (1, 2, 4, 8)


def compare_species(image, names=None, **settings) -> dict[str, RunResult]:
    """One run per species, with the same image and settings."""
    return {name: run(image, name, **settings) for name in (names or species.names())}


def sweep_window(image, species_name: str, windows_ms=DEFAULT_WINDOWS_MS,
                 seeds=(0, 1, 2), **settings) -> list[dict]:
    """Quality against spike window, averaged over noise seeds."""
    settings = {k: v for k, v in settings.items() if k not in ("window_ms", "seed", "noise")}
    rows = []
    for window in windows_ms:
        runs = [run(image, species_name, window_ms=window, seed=seed, noise=True, **settings)
                for seed in seeds]
        psnrs = [r.metrics["psnr_db"] for r in runs]
        ssims = [r.metrics["ssim"] for r in runs]
        rows.append({
            "species": species_name, "window_ms": float(window),
            "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims)),
        })
    return rows


def sweep_lambda(image, species_name: str, lams=DEFAULT_LAMBDAS, **settings) -> list[dict]:
    """Quality against the regularization strength."""
    settings = {k: v for k, v in settings.items() if k != "lam"}
    rows = []
    for lam in lams:
        result = run(image, species_name, lam=lam, **settings)
        rows.append({"species": species_name, "lam": float(lam),
                     "psnr_db": result.metrics["psnr_db"], "ssim": result.metrics["ssim"]})
    return rows


def sweep_density(image, species_name: str, densities=DEFAULT_DENSITIES, **settings) -> list[dict]:
    """Quality against receptor density, with the receptor and neuron counts."""
    settings = {k: v for k, v in settings.items() if k != "density"}
    rows = []
    for density in densities:
        result = run(image, species_name, density=density, **settings)
        metrics = result.metrics
        rows.append({"species": species_name, "density": float(density),
                     "receptors": int(metrics["receptors"]), "neurons": int(metrics["neurons"]),
                     "psnr_db": metrics["psnr_db"], "ssim": metrics["ssim"]})
    return rows


def sweep_looks(image, species_name: str, looks=DEFAULT_LOOKS, **settings) -> list[dict]:
    """Quality against the number of looks that share one spike window."""
    settings = {k: v for k, v in settings.items() if k != "looks"}
    rows = []
    for count in looks:
        result = run(image, species_name, looks=count, **settings)
        rows.append({"species": species_name, "looks": int(count),
                     "psnr_db": result.metrics["psnr_db"], "ssim": result.metrics["ssim"]})
    return rows


def grating(size_px: int, fov_deg: float, cpd: float, contrast: float,
            mean: float = 0.5) -> np.ndarray:
    """A grey vertical cosine grating, (size, size, 3), of Michelson `contrast`.

    Choose `cpd` so a whole number of cycles spans the field (cycles = cpd *
    fov_deg); then the picture's mean is exactly `mean`.
    """
    degrees = np.arange(size_px) * fov_deg / size_px
    row = mean * (1.0 + contrast * np.cos(2.0 * np.pi * cpd * degrees))
    return np.repeat(np.tile(row, (size_px, 1))[:, :, None], 3, axis=2)


def grating_contrast(picture: np.ndarray, fov_deg: float, cpd: float) -> float:
    """The contrast of the cosine grating of `grating` in a (size, size, 3) picture.

    The luminance (mean of the channels) is projected onto the grating's own
    cosine: an observer who knows the grating's frequency and phase. A
    grating of contrast c gives c; a blank, or a grating of another frequency
    that fits the field a whole number of times, gives 0.
    """
    luminance = picture.mean(axis=2)
    size = luminance.shape[1]
    template = np.cos(2.0 * np.pi * cpd * np.arange(size) * fov_deg / size)[None, :]
    level = luminance.mean()
    amplitude = np.sum((luminance - level) * template) / (np.sum(template**2) * len(luminance))
    return float(amplitude / level)


def dprime(signal, blank) -> float:
    """Sensitivity index: the difference of means over the pooled standard deviation."""
    signal, blank = np.asarray(signal, dtype=float), np.asarray(blank, dtype=float)
    spread = np.sqrt(0.5 * (signal.var(ddof=1) + blank.var(ddof=1)))
    return float((signal.mean() - blank.mean()) / spread)


def contrast_threshold(contrasts, dprimes, criterion: float = 1.0) -> float:
    """The contrast at which d' reaches `criterion`, for d' proportional to contrast.

    A linear decoder reading a linear code gives a d' that grows in proportion
    to contrast; the slope is fitted through the origin by least squares.
    """
    contrasts, dprimes = np.asarray(contrasts, dtype=float), np.asarray(dprimes, dtype=float)
    slope = np.sum(contrasts * dprimes) / np.sum(contrasts**2)
    return float(criterion / slope)


def information_bits(original: np.ndarray, reconstructed: np.ndarray, fov_deg: float = 60.0,
                     ring_cycles: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Bits about the picture's luminance that the reconstruction carries, per band.

    A Gaussian-channel lower bound (Borst & Theunissen 1999): in each ring of
    spatial frequency, `ring_cycles` cycles per picture wide, the coherence
    g2 between the true and the reconstructed luminance gives
    -0.5 log2(1 - g2) bits for each real degree of freedom in the ring. The
    coherence of two unrelated pictures over d degrees of freedom is 1/d on
    average; that bias is removed, so a reconstruction of pure noise carries
    about nothing. The mean (zero frequency) is left out. Returns each ring's
    mean frequency in cycles/degree and its bits.
    """
    spectra = [np.fft.fft2(picture.mean(axis=2) - picture.mean()) for picture in
               (original, reconstructed)]
    size = original.shape[0]
    k = np.fft.fftfreq(size) * size
    radius = np.hypot(k[:, None], k[None, :]).ravel()
    true, seen = (spectrum.ravel() for spectrum in spectra)
    edges = np.arange(0.0, radius.max() + ring_cycles, ring_cycles)
    frequencies, bits = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        ring = (radius > low) & (radius <= high)
        count = int(ring.sum())
        if count < 2:
            continue
        cross = np.abs(np.sum(true[ring] * np.conj(seen[ring])))**2
        power = np.sum(np.abs(true[ring])**2) * np.sum(np.abs(seen[ring])**2)
        coherence = cross / power if power > 0 else 0.0
        coherence = np.clip((coherence - 1.0 / count) / (1.0 - 1.0 / count), 0.0, 1.0 - 1e-12)
        frequencies.append(radius[ring].mean() / fov_deg)
        bits.append(-0.5 * count * np.log2(1.0 - coherence))
    return np.array(frequencies), np.array(bits)


def sampling_limit_cpd(result: RunResult) -> float:
    """The highest spatial frequency the eye's receptors can carry, in cycles/degree.

    It is the Nyquist limit of the receptor spacing (at the set density), and
    never more than the image itself can carry.
    """
    settings = result.settings
    spacing = result.pipeline.metadata["params"].spacing_deg / settings.density ** 0.5
    image_limit = settings.size_px / (2.0 * settings.fov_deg)
    return float(min(1.0 / (2.0 * spacing), image_limit))
