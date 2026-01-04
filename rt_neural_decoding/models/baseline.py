from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class RidgeDecoder:
    alpha: float = 1.0
    model: Ridge | None = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.model = Ridge(alpha=self.alpha)
        self.model.fit(features, targets)

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been fit.")
        return self.model.predict(features)
