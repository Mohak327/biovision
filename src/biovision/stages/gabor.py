"""A bank of Gabor receptive fields (V1 simple cells) over a mosaic."""
import numpy as np
from scipy.sparse import csr_matrix, vstack

from ..core.stage import LinearStage
from .mosaic import Mosaic, all_types_at, square_lattice
from .pyramid import summarize
from .sparse import FactoredStage, SparseStage, gaussian, normalize_rows, pool

COARSE_RATIO = 0.7  # spacing of the layer a scale pools from, in envelope sigmas


def gabor_kernel(dy: np.ndarray, dx: np.ndarray, sigma: float, wavelength: float,
                 theta: float, phase: float) -> np.ndarray:
    """A Gaussian envelope times a cosine grating at orientation `theta`."""
    along = dx * np.cos(theta) + dy * np.sin(theta)
    return gaussian(dy, dx, sigma) * np.cos(2.0 * np.pi * along / wavelength + phase)


def cortical_magnification(eccentricity, e2: float) -> np.ndarray:
    """How many cortical cells serve each place, relative to the mean over the places given.

    Cortical magnification, the millimetres of cortex per degree of field,
    falls as 1 / (E + e2) (Horton & Hoyt 1991), so the cells per square
    degree fall as its square. `eccentricity` and `e2` are in the same unit.
    """
    if e2 <= 0:
        raise ValueError(f"e2 must be positive, got {e2}")
    density = 1.0 / (np.asarray(eccentricity, dtype=float) + e2) ** 2
    return density / np.mean(density)


def gabor_bank(mosaic: Mosaic, size_px: int, wavelengths_px, n_orientations: int = 4,
               sigma_ratio: float = 0.4, min_spacing_px: float = 1.0,
               density: float = 1.0, gains=None, types=None,
               name: str = "gabor") -> LinearStage:
    """Simple cells at several scales, orientations and two phases, per type.

    For each wavelength, cells sit on a square grid one envelope sigma apart.
    The coarsest scale also gets one non-oriented Gaussian cell per position,
    which carries the mean level that the oriented cells barely respond to.

    A scale too wide to connect directly to every cell under it pools from a
    coarse layer `COARSE_RATIO` sigmas apart (3.6 samples per wavelength), so
    a cell's number of inputs does not grow with the image.

    `density` multiplies the number of cells per unit area, so the grid
    spacing shrinks by its square root. `gains` gives one gain per wavelength,
    in the order the wavelengths are given; finer scales usually need more,
    because natural images have less contrast there. `types` gives, per
    wavelength, the cell types that scale has (None for all of them): an eye
    need not carry every type at its finest scales.

    The stage's `cell_positions` holds where each cell is centred, in the
    order of its output.
    """
    wavelengths_px = list(wavelengths_px)
    gains = [1.0] * len(wavelengths_px) if gains is None else list(gains)
    if len(gains) != len(wavelengths_px):
        raise ValueError(f"gabor_bank needs one gain per wavelength "
                         f"({len(wavelengths_px)}), got {len(gains)}")
    gain_of = dict(zip(wavelengths_px, gains))
    types = [None] * len(wavelengths_px) if types is None else list(types)
    if len(types) != len(wavelengths_px):
        raise ValueError(f"gabor_bank needs one set of types per wavelength "
                         f"({len(wavelengths_px)}), got {len(types)}")
    types_of = dict(zip(wavelengths_px, types))
    if density <= 0:
        raise ValueError(f"density must be positive, got {density}")
    wavelengths = sorted(wavelengths_px, reverse=True)
    thetas = np.pi * np.arange(n_orientations) / n_orientations
    scales = []  # for each wavelength: the matrices before its cells, and its blocks of cells
    for index, wavelength in enumerate(wavelengths):
        sigma = sigma_ratio * wavelength
        spacing = max(sigma, min_spacing_px) / np.sqrt(density)
        cells = all_types_at(square_lattice(size_px, spacing), mosaic.n_types)
        if types_of[wavelength] is not None:
            kept = np.isin(cells.types, types_of[wavelength])
            cells = Mosaic(cells.positions[kept], cells.types[kept], mosaic.n_types)
        radius = 2.5 * sigma
        source, head = summarize(cells.positions, mosaic, radius, COARSE_RATIO * sigma)

        def build(kernel):
            return gain_of[wavelength] * normalize_rows(pool(
                cells.positions, cells.types, source.positions, source.types, radius, kernel))

        blocks = []
        if index == 0:
            blocks.append(build(lambda dy, dx: gaussian(dy, dx, sigma)))
        for theta in thetas:
            for phase in (0.0, np.pi / 2.0):
                blocks.append(build(
                    lambda dy, dx: gabor_kernel(dy, dx, sigma, wavelength, theta, phase)))
        scales.append((head, blocks, cells.positions))
    n_cells = sum(block.shape[0] for _, blocks, _ in scales for block in blocks)
    shapes = (len(mosaic),), (n_cells,)
    positions = np.vstack([where for _, blocks, where in scales for _ in blocks])
    if not any(head for head, _, _ in scales):
        matrix = vstack([block for _, blocks, _ in scales for block in blocks]).tocsr()
        stage = SparseStage(name, matrix, *shapes)
        stage.cell_positions = positions
        return stage
    # Each scale is a term that fills its own rows of the output and no others.
    terms, start = [], 0
    for head, blocks, _ in scales:
        rows, columns = sum(block.shape[0] for block in blocks), blocks[0].shape[1]
        padded = vstack([csr_matrix((start, columns)), *blocks,
                         csr_matrix((n_cells - start - rows, columns))]).tocsr()
        terms.append(head + [padded])
        start += rows
    stage = FactoredStage(name, terms, *shapes)
    stage.cell_positions = positions
    return stage
