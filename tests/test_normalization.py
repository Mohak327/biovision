"""Divisive normalization (phase 4 of the human vision audit)."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, random as sparse_random

from biovision.core.decoder import Decoder
from biovision.core.field import VisualField
from biovision.core.pipeline import Pipeline
from biovision.core.regularizers import chroma, laplacian
from biovision.core.stage import PooledStage
from biovision.run import build_pipeline, run
from biovision.species.eye import normalize
from biovision.stages.color import ColorProjection
from biovision.stages.nonlinearity import DivisiveNormalization, OnOffPair
from biovision.stages.optics import OpticalBlur
from biovision.stages.sparse import FactoredStage, SparseStage, balance, overlap
from biovision.stages.spiking import PoissonSpikes

SIZE = 8
TYPICAL, SEMI = 0.5, 0.3


def cells(rng, n_cells=40, n_inputs=SIZE * SIZE * 2, mean_level=()):
    """Cells with balanced receptive fields (no response to a uniform input), each
    overlapping a few others; the cells in `mean_level` have positive weights only."""
    matrix = sparse_random(n_cells, n_inputs, density=0.08, random_state=1, format="csr")
    matrix.data = rng.standard_normal(matrix.nnz)
    for row in range(n_cells):
        weights = matrix.data[matrix.indptr[row]:matrix.indptr[row + 1]]
        weights -= weights.mean()
        if row in mean_level:
            weights[:] = np.abs(weights)
    return SparseStage("cortex", matrix, (n_inputs,), (n_cells,))


def test_balance_tells_contrast_cells_from_mean_level_cells(rng):
    stage = cells(rng, mean_level=(3, 7))
    expected = np.zeros(40)
    expected[[3, 7]] = 1.0
    np.testing.assert_allclose(balance(stage), expected, atol=1e-12)


def test_mean_level_cells_are_neither_pooled_nor_normalized(rng):
    plain = DivisiveNormalization(cells(rng), TYPICAL, SEMI)
    rng = np.random.default_rng(0)
    mixed = DivisiveNormalization(cells(rng, mean_level=(3,)), TYPICAL, SEMI)
    x = rng.standard_normal(40) * TYPICAL
    louder = x.copy()
    louder[3] *= 100.0
    out = mixed.forward(louder)
    assert out[3] == louder[3]
    np.testing.assert_allclose(out, mixed.forward(x) * (np.arange(40) != 3) + louder * (np.arange(40) == 3))
    np.testing.assert_allclose(mixed.inverse(out), louder, atol=1e-9 * TYPICAL)
    assert plain.forward(x)[3] != x[3]


def test_overlap_weighs_pairs_of_cells_by_the_inputs_they_share(rng):
    stage = cells(rng)
    dense = abs(stage.matrix).toarray()
    v = rng.random((40, 3))
    np.testing.assert_allclose(overlap(stage)(v), dense @ dense.T @ v)


def test_overlap_of_a_factored_stage_multiplies_the_magnitudes_of_its_factors(rng):
    first, second = (csr_matrix(rng.standard_normal(shape)) for shape in ((6, 10), (4, 6)))
    stage = FactoredStage("cortex", [[first, second]], (10,), (4,))
    product = abs(second.toarray()) @ abs(first.toarray())
    v = rng.random((4, 1))
    np.testing.assert_allclose(overlap(stage)(v), product @ product.T @ v)


def mean_pool(stage, v):
    """The pool of the normalization: the mean of v over the cells, weighted by overlap."""
    dense = abs(stage.matrix).toarray()
    weights = dense @ dense.T
    return weights @ v / weights.sum(axis=1)


def test_a_typical_pool_leaves_the_signal_as_it_is(rng):
    """Where the pool is `typical_pool` the gain is 1."""
    stage = DivisiveNormalization(cells(rng), TYPICAL, SEMI)
    x = np.full(40, TYPICAL) * np.where(rng.random(40) < 0.5, -1.0, 1.0)
    np.testing.assert_allclose(stage.forward(x), x)


def test_a_weaker_pool_raises_the_gain(rng):
    stage = DivisiveNormalization(cells(rng), TYPICAL, SEMI)
    x = np.full(40, 0.2 * TYPICAL)
    s = SEMI * TYPICAL
    np.testing.assert_allclose(stage.forward(x), x * (s + TYPICAL) / (s + 0.2 * TYPICAL))


def test_the_inverse_is_exact(rng):
    stage = DivisiveNormalization(cells(rng), TYPICAL, SEMI)
    x = rng.standard_normal((3, 40)) * TYPICAL * np.array([[0.2], [1.0], [3.0]])
    x[0, :5] = 0.0
    np.testing.assert_allclose(stage.inverse(stage.forward(x)), x, atol=1e-9 * TYPICAL)


def test_the_inverse_of_silence_is_silence(rng):
    stage = DivisiveNormalization(cells(rng), TYPICAL, SEMI)
    np.testing.assert_array_equal(stage.inverse(np.zeros(40)), 0.0)


def test_the_inverse_slope_is_the_gain_undone_with_the_pool_held(rng):
    receptive = cells(rng)
    stage = DivisiveNormalization(receptive, TYPICAL, SEMI)
    assert isinstance(stage, PooledStage)
    x = rng.standard_normal(40) * TYPICAL
    s = SEMI * TYPICAL
    pool = mean_pool(receptive, np.abs(x))
    np.testing.assert_allclose(stage.inverse_slope(stage.forward(x)), (s + pool) / (s + TYPICAL))


def test_normalization_rejects_bad_numbers(rng):
    for typical, semi in ((0.0, 0.3), (0.5, 0.0), (-1.0, 0.3)):
        with pytest.raises(ValueError):
            DivisiveNormalization(cells(rng), typical, semi)


def normalized_pipeline(rng, semi):
    blur = OpticalBlur(0.8, 2, SIZE)
    retina = cells(rng, mean_level=(0,))  # one cell sees the mean level, so the solve is posed
    return Pipeline("normalized", VisualField(SIZE, 60.0), (
        ColorProjection([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]], SIZE), blur, _flatten(), retina,
        DivisiveNormalization(retina, TYPICAL, semi), OnOffPair(100.0, 2.0, 1.0),
        PoissonSpikes(0.1)))


def _flatten():
    n = 2 * SIZE * SIZE
    return SparseStage("flatten", csr_matrix(np.eye(n)), (2, SIZE, SIZE), (n,))


def test_the_noise_estimate_is_of_the_normalized_signal(rng):
    """The decoder fits the normalization's output, so the noise is counted there."""
    pipeline = normalized_pipeline(rng, SEMI)
    code = pipeline.encode(rng.random((3, SIZE, SIZE)), rng)
    expected = np.mean(code.responses.sum(axis=-1)) / (0.1 * 100.0 * 2.0) ** 2
    assert Decoder(pipeline, 1.0).noise_variance(code) == pytest.approx(expected)


def test_the_decoder_fits_the_normalized_signal_weighted_by_its_gain(rng):
    """Solves (A^T G^2 A + lam P) x = A^T G r, G the gains at the recovered signal."""
    pipeline = normalized_pipeline(rng, SEMI)
    code = pipeline.encode(rng.random((3, SIZE, SIZE)), rng)
    normalization, rate, spikes = pipeline.pointwise_stages
    r = rate.inverse(spikes.inverse(code.responses))
    gain = 1.0 / normalization.inverse_slope(r)
    a, shape, lam = pipeline.linear_operator(), pipeline.in_shape, 1e-3
    unit = np.eye(a.shape[1])
    dense = np.column_stack([a.matvec(column) for column in unit])
    prior = np.column_stack([(-laplacian(c.reshape(shape)) + 0.1 * chroma(c.reshape(shape))).ravel()
                             for c in unit])
    expected = np.linalg.solve(dense.T @ (gain[:, None] ** 2 * dense) + lam * prior,
                               dense.T @ (gain * r))
    got = Decoder(pipeline, lam, max_iter=5000, tol=1e-10).decode(code).image
    np.testing.assert_allclose(got, np.clip(expected.reshape(shape), 0.0, 1.0), atol=1e-5)


def low_contrast(picture, contrast=0.2):
    return 0.5 + contrast * (picture - 0.5)


def test_normalize_puts_the_stage_before_the_rate_stage():
    eye = normalize(build_pipeline("human", 32, 60.0))
    names = [stage.name for stage in eye.stages]
    assert names[-3:] == ["normalization", "rate", "spikes"]


def test_an_eye_without_normalization_is_returned_as_it_is():
    for name in ("mouse", "fly"):
        eye = build_pipeline(name, 32, 60.0)
        assert normalize(eye) is eye


def test_a_run_is_not_normalized_by_default(sample):
    result = run(sample, "human", size_px=32)
    assert result.settings.normalized is False
    assert "normalization" not in result.code.intermediates


def test_with_ideal_neurons_normalization_loses_little(sample):
    """The noise-free code is fitted exactly, but each cell is weighed by its gain,
    so the prior's share differs from cell to cell: 30.23 to 29.77 dB measured."""
    plain = run(sample, "human", size_px=32, noise=False)
    normalized = run(sample, "human", size_px=32, noise=False, normalized=True)
    assert normalized.settings.normalized is True
    assert normalized.metrics["psnr_db"] == pytest.approx(plain.metrics["psnr_db"], abs=1.0)


def test_normalization_keeps_a_low_contrast_picture_firing(sample):
    """Without it a fifth of the contrast drives the contrast cells far less hard."""
    def drive(picture, normalized):
        result = run(picture, "human", size_px=32, noise=False, normalized=normalized)
        rate = result.pipeline.pointwise_stages[-2]
        contrast = balance(result.pipeline.linear_stages[-1]) <= 0.5
        return np.mean(np.abs(rate.inverse(result.code.intermediates["rate"]))[contrast])

    faint = low_contrast(sample)
    plain = drive(faint, False) / drive(sample, False)
    normalized = drive(faint, True) / drive(sample, True)
    assert normalized > 1.5 * plain


def test_a_normalized_run_reports_its_progress(sample):
    seen = []
    run(sample, "human", size_px=32, normalized=True, on_progress=seen.append)
    assert "normalization" in seen[0].stages
