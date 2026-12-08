"""Foveation of the cortex: more real cortical cells, so more spikes, at the centre of gaze."""
from dataclasses import replace

import numpy as np
import pytest

from biovision.core.decoder import Decoder
from biovision.core.field import VisualField
from biovision import species
from biovision.run import run
from biovision.species import human
from biovision.species.eye import assemble, foveate
from biovision.stages.gabor import cortical_magnification, gabor_bank
from biovision.stages.mosaic import all_types_at, square_lattice

SIZE = 32


def eye(foveated=False, **changes):
    params = replace(human.PARAMS, **changes)
    pipeline = assemble("human", VisualField(SIZE, 60.0), params, "", ())
    return foveate(pipeline) if foveated else pipeline


def test_magnification_falls_with_eccentricity_as_its_square_and_averages_one():
    eccentricity = np.array([0.0, 1.0, 9.0, 29.0])
    weights = cortical_magnification(eccentricity, e2=1.0)
    assert np.mean(weights) == pytest.approx(1.0)
    # M(E) is proportional to 1 / (E + e2); cells per unit area to M(E)^2.
    assert weights[0] / weights[1] == pytest.approx(4.0)
    assert weights[0] / weights[3] == pytest.approx(900.0)
    with pytest.raises(ValueError, match="e2 must be positive"):
        cortical_magnification(eccentricity, e2=0.0)


def test_a_gabor_bank_gives_the_position_of_each_of_its_cells():
    mosaic = all_types_at(square_lattice(SIZE, 1.0), 2)
    stage = gabor_bank(mosaic, SIZE, [8.0, 4.0])
    assert stage.cell_positions.shape == (stage.out_shape[0], 2)
    # A cell's position is where its receptive field is centred: a spot of
    # light there drives the cell's non-oriented and even cells most.
    centre = np.argmin(np.linalg.norm(stage.cell_positions - (SIZE - 1) / 2.0, axis=1))
    weights = stage.matrix[centre].toarray().ravel()
    peak = mosaic.positions[np.argmax(weights)]
    assert np.linalg.norm(peak - stage.cell_positions[centre]) < 1.0


def test_without_magnification_every_cortex_cell_shares_the_spikes_alike():
    rate = eye().pointwise_stages[0]
    assert np.ndim(rate.swing_hz) == 0 and np.ndim(rate.spontaneous_hz) == 0


def test_with_magnification_central_cells_fire_for_more_real_cells_and_the_total_is_kept():
    even, foveated = eye(), eye(foveated=True)
    flat, rate = even.pointwise_stages[0], foveated.pointwise_stages[0]
    assert rate.swing_hz.shape == foveated.out_shape
    assert np.mean(rate.swing_hz) == pytest.approx(flat.swing_hz)
    assert np.mean(rate.spontaneous_hz) == pytest.approx(flat.spontaneous_hz)
    positions = foveated.linear_stages[-1].cell_positions
    eccentricity = np.linalg.norm(positions - (SIZE - 1) / 2.0, axis=1)
    assert rate.swing_hz[np.argmin(eccentricity)] > 20 * rate.swing_hz[np.argmax(eccentricity)]
    assert foveated.out_shape == even.out_shape  # the same cells, only their spikes move


def test_ideal_neurons_rebuild_the_same_picture_with_or_without_magnification(rng):
    image = rng.random((3, SIZE, SIZE))
    pictures = [Decoder(p, 1e-3, tol=1e-9).decode(p.encode(image)).image
                for p in (eye(), eye(foveated=True))]
    np.testing.assert_allclose(pictures[0], pictures[1], atol=1e-6)


def test_the_noise_estimate_weights_each_cell_by_its_own_slope(rng):
    pipeline = eye(foveated=True)
    code = pipeline.encode(rng.random((3, SIZE, SIZE)), rng)
    rate, spikes = pipeline.pointwise_stages
    slope = 1.0 / (spikes.window_s * rate.swing_hz * rate.gain)  # one spike's drive
    expected = np.mean(code.responses[..., 0] * slope**2) + np.mean(code.responses[..., 1] * slope**2)
    assert Decoder(pipeline, 1.0).noise_variance(code) == pytest.approx(expected)


def test_the_human_eye_states_its_magnification_and_is_built_without_it():
    assert human.PARAMS.cortex_e2_deg == 0.75  # Horton & Hoyt 1991
    rate = eye().pointwise_stages[0]
    assert np.ndim(rate.swing_hz) == 0  # foveation is an option of the run, off by default


@pytest.mark.parametrize("name", ["mouse", "fly"])
def test_foveate_leaves_an_eye_without_a_stated_magnification_untouched(name):
    pipeline = species.get(name)(VisualField(SIZE, 60.0))
    assert foveate(pipeline) is pipeline


def test_a_foveated_run_moves_the_spikes_and_records_the_option():
    image = np.random.default_rng(0).random((SIZE, SIZE, 3))
    even = run(image, "human", size_px=SIZE)
    foveated = run(image, "human", size_px=SIZE, foveated=True)
    assert foveated.settings.foveated and not even.settings.foveated
    assert foveated.metrics["psnr_db"] != even.metrics["psnr_db"]


def test_a_foveated_run_of_an_eye_without_magnification_is_the_default_run():
    image = np.random.default_rng(0).random((SIZE, SIZE, 3))
    for name in ("mouse", "fly"):
        assert (run(image, name, size_px=SIZE, foveated=True).metrics["psnr_db"]
                == run(image, name, size_px=SIZE).metrics["psnr_db"])

def test_the_rate_plot_of_a_foveated_run_is_the_curve_of_the_average_cell():
    from biovision.run import PLOT_POINTS, stage_plots
    result = run(np.random.default_rng(0).random((SIZE, SIZE, 3)), "human", size_px=SIZE,
                 foveated=True)
    rates = stage_plots(result.pipeline, result.code)["rate"]["rates"]
    assert set(rates) == {"ON cells", "OFF cells"}
    assert all(len(curve) == PLOT_POINTS for curve in rates.values())
