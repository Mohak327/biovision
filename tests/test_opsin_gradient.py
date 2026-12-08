"""The mouse's opsin gradient: UV cones above the horizon, M cones below it."""
import numpy as np
import pytest

from biovision import species
from biovision.core.field import VisualField
from biovision.run import run
from biovision.species import fly, human, mouse
from biovision.species.eye import grade, run_options
from biovision.stages.mosaic import assign_types_each, graded_fractions

SIZE = 64


def test_graded_fractions_blend_from_below_to_above_the_horizon():
    elevation = np.array([-60.0, 0.0, 60.0])
    shares = graded_fractions(elevation, above=(0.9, 0.1), below=(0.1, 0.9), width_deg=5.0)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    np.testing.assert_allclose(shares[0], (0.1, 0.9), atol=1e-4)
    np.testing.assert_allclose(shares[1], (0.5, 0.5))
    np.testing.assert_allclose(shares[2], (0.9, 0.1), atol=1e-4)


def test_each_receptor_is_drawn_with_its_own_shares():
    rng = np.random.default_rng(0)
    certain = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert list(assign_types_each(certain, rng)) == [0, 1, 0]
    drawn = assign_types_each(np.tile([0.8, 0.2], (20000, 1)), rng)
    assert np.mean(drawn == 0) == pytest.approx(0.8, abs=0.02)


def test_only_the_mouse_states_an_opsin_gradient():
    assert mouse.PARAMS.opsin_gradient is not None
    assert human.PARAMS.opsin_gradient is None and fly.PARAMS.opsin_gradient is None
    assert "opsin_gradient" in run_options(mouse.PARAMS)
    assert "opsin_gradient" not in run_options(human.PARAMS) + run_options(fly.PARAMS)


def uv_share(pipeline, rows):
    mosaic = pipeline.metadata["mosaic"]
    inside = rows(mosaic.positions[:, 0])
    return np.mean(mosaic.types[inside] == 0)  # type 0 is the UV cone


def test_a_graded_mouse_has_uv_cones_at_the_top_and_m_cones_at_the_bottom():
    even = species.get("mouse")(VisualField(SIZE, 60.0))
    graded = grade(even)
    top, bottom = (lambda r: r < SIZE / 4), (lambda r: r > 3 * SIZE / 4)
    assert uv_share(graded, top) > 0.75 and uv_share(graded, bottom) < 0.2
    assert 0.3 < uv_share(even, top) < 0.7 and 0.3 < uv_share(even, bottom) < 0.7
    assert len(graded.metadata["mosaic"]) == len(even.metadata["mosaic"])  # same places


@pytest.mark.parametrize("name", ["human", "fly"])
def test_grade_leaves_an_eye_without_a_gradient_untouched(name):
    pipeline = species.get(name)(VisualField(32, 60.0))
    assert grade(pipeline) is pipeline


def test_a_graded_run_records_the_option_and_changes_the_mouse_only():
    image = np.random.default_rng(0).random((SIZE, SIZE, 3))
    graded = run(image, "mouse", size_px=SIZE, opsin_gradient=True)
    assert graded.settings.opsin_gradient
    assert graded.metrics["psnr_db"] != run(image, "mouse", size_px=SIZE).metrics["psnr_db"]
    assert (run(image, "fly", size_px=SIZE, opsin_gradient=True).metrics["psnr_db"]
            == run(image, "fly", size_px=SIZE).metrics["psnr_db"])
