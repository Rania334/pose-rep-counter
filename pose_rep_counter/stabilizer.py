"""Make pose landmarks steady: smooth jitter and bridge short occlusions."""
from __future__ import annotations

import numpy as np


class LandmarkStabilizer:
    """Works on arrays of shape (landmarks, 4): x, y, z, visibility.

    - Visible landmarks are smoothed with an exponential moving average.
    - A hidden landmark keeps its last good position for up to `max_hold` frames.
      After that its visibility is set to 0, so later steps ignore it instead of
      trusting an old position.
    - `alpha` is the weight of the new frame: higher reacts faster, lower is smoother.
    """

    def __init__(self, alpha: float = 0.6, min_visibility: float = 0.5, max_hold: int = 10):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha, self.min_visibility, self.max_hold = alpha, min_visibility, max_hold
        self._state: np.ndarray | None = None
        self._hidden: np.ndarray | None = None

    def reset(self) -> None:
        self._state = self._hidden = None

    def update(self, landmarks: np.ndarray | None) -> np.ndarray | None:
        """Pass None when no person was found. Returns stabilised landmarks or None."""
        if landmarks is None:
            if self._state is None:
                return None
            landmarks = self._state.copy()
            landmarks[:, 3] = 0
        visible = landmarks[:, 3] >= self.min_visibility
        if self._state is None:
            self._state = landmarks.astype(float).copy()
            self._hidden = np.where(visible, 0, self.max_hold + 1)
        else:
            returning = visible & (self._hidden > self.max_hold)  # gone too long: start fresh
            smooth = visible & ~returning
            self._state[returning] = landmarks[returning]
            self._state[smooth, :3] += self.alpha * (landmarks[smooth, :3] - self._state[smooth, :3])
            self._state[smooth, 3] = landmarks[smooth, 3]
            self._hidden = np.where(visible, 0, self._hidden + 1)

        if (self._hidden > self.max_hold).all():
            self.reset()
            return None
        output = self._state.copy()
        output[self._hidden > self.max_hold, 3] = 0
        return output
