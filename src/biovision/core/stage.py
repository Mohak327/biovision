"""Stage interfaces. A pipeline is linear stages followed by pointwise stages."""
from abc import ABC, abstractmethod

import numpy as np


class Stage(ABC):
    """One step of a visual pipeline."""

    name: str


class LinearStage(Stage):
    """A linear map with an exact transpose."""

    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def adjoint(self, y: np.ndarray) -> np.ndarray: ...

    def encode(self, x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """What the stage passes on while an image is encoded.

        `forward`, for nearly every stage. A stage with noise of its own
        overrides this to add it when given a generator. The noise has zero
        mean, so `forward` stays the linear map the decoder inverts.
        """
        return self.forward(x)


class PointwiseStage(Stage):
    """An elementwise function with an elementwise inverse."""

    @abstractmethod
    def forward(self, x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray: ...

    @abstractmethod
    def inverse(self, y: np.ndarray) -> np.ndarray: ...


class PooledStage(PointwiseStage):
    """A pointwise stage whose output at each signal also depends on a pool of others.

    Its inverse is exact but not elementwise: it takes the whole code, with
    the signals on its last axes and any looks before them. Only the first
    pointwise stage may be pooled; the stages after it are elementwise.
    """

    @abstractmethod
    def inverse_slope(self, y: np.ndarray) -> np.ndarray:
        """For each signal, how far the input recovered from `y` moves per unit
        change of that signal's output alone, with the pool held fixed."""
