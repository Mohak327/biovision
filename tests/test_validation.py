"""Validation against biology: gratings for a contrast sensitivity function, and
the information a reconstruction carries about the picture."""
import numpy as np
import pytest

from biovision.analysis import (contrast_threshold, dprime, grating, grating_contrast,
                                information_bits)

SIZE = 64
FOV = 60.0


def test_a_grating_has_the_asked_contrast_frequency_and_mean():
    picture = grating(SIZE, FOV, cpd=0.2, contrast=0.3)
    assert picture.shape == (SIZE, SIZE, 3)
    np.testing.assert_allclose(picture[..., 0], picture[..., 2])
    np.testing.assert_allclose(picture.mean(), 0.5, atol=1e-12)
    assert picture.max() == pytest.approx(0.5 * 1.3, rel=1e-3)
    # 0.2 cycles/degree across 60 degrees is 12 cycles: constant down each column
    spectrum = np.abs(np.fft.fft(picture[0, :, 0] - 0.5))
    assert np.argmax(spectrum[:SIZE // 2]) == 12
    np.testing.assert_allclose(picture[:, 5, 1], picture[0, 5, 1])


def test_the_grating_contrast_of_a_grating_is_its_contrast_and_of_a_blank_zero():
    assert grating_contrast(grating(SIZE, FOV, 0.3, 0.07), FOV, 0.3) == pytest.approx(0.07)
    assert grating_contrast(np.full((SIZE, SIZE, 3), 0.4), FOV, 0.3) == pytest.approx(0.0)
    # another frequency is invisible to it
    assert grating_contrast(grating(SIZE, FOV, 0.1, 0.5), FOV, 0.3) == pytest.approx(0.0,
                                                                                     abs=1e-12)


def test_dprime_is_the_mean_difference_over_the_pooled_spread(rng):
    blank = rng.normal(0.0, 2.0, 4000)
    signal = rng.normal(3.0, 2.0, 4000)
    assert dprime(signal, blank) == pytest.approx(1.5, abs=0.1)


def test_the_threshold_is_where_a_proportional_dprime_reaches_one():
    contrasts = np.array([0.01, 0.02, 0.04])
    assert contrast_threshold(contrasts, 50.0 * contrasts) == pytest.approx(0.02)


def test_information_is_near_zero_for_a_reconstruction_that_is_pure_noise(rng):
    bits = [information_bits(rng.random((SIZE, SIZE, 3)), rng.random((SIZE, SIZE, 3)))[1].sum()
            for _ in range(20)]
    assert np.mean(bits) < 0.01 * SIZE * SIZE


def test_information_grows_with_the_signal_to_noise_ratio(rng):
    picture = rng.random((SIZE, SIZE, 3))
    totals = []
    for noise in (1.0, 0.3, 0.1, 0.03):
        seen = picture + noise * rng.standard_normal(picture.shape)
        totals.append(information_bits(picture, seen)[1].sum())
    assert np.all(np.diff(totals) > 0)
    # luminance is the mean of three channels: signal variance 1/36 (uniform),
    # noise variance 0.01 / 3 at noise 0.1, so SNR 8.33 at every frequency
    expected = 0.5 * np.log2(1 + (1 / 36) / (0.01 / 3)) * (SIZE * SIZE - 1)
    assert totals[2] == pytest.approx(expected, rel=0.1)


def test_information_comes_per_band_of_spatial_frequency(rng):
    picture = rng.random((SIZE, SIZE, 3))
    frequencies, bits = information_bits(picture, picture + 0.1 * rng.standard_normal(picture.shape),
                                         fov_deg=FOV)
    assert frequencies.shape == bits.shape
    assert frequencies[0] > 0 and np.all(np.diff(frequencies) > 0)
    assert frequencies[-1] <= np.sqrt(2) * SIZE / (2 * FOV)  # the corner of the spectrum
