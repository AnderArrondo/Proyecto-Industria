import json
from copy import deepcopy
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

SEED = 21

_REGRESORS = {
    "LinearRegression": LinearRegression,
    "RandomForest": RandomForestRegressor,
    "MLP": MLPRegressor,
    "GradientBoosting": GradientBoostingRegressor,
}

_TARGETS = ['GT_compressor_decay', 'GT_turbine_decay']


def _json(value):
    """Copia compatible con el dashboard y el Model Store."""
    return json.loads(json.dumps(value, allow_nan=False))


class BaseModel:

    def __init__(
        self,
        data: pd.DataFrame,
        algorithm: str,
        target: str,
        hyperparameters: dict | None = None,
        features: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.data = data

        if algorithm not in _REGRESORS:
            raise ValueError(f"Elige uno de {list(_REGRESORS)}")
        if target not in _TARGETS:
            raise ValueError(f"Elige un target de los disponibles {list(_TARGETS)}")
        if target not in data.columns:
            raise ValueError(f"Falta la columna objetivo: {target}")

        columns = data.columns if features is None else features
        self.features = [col for col in columns if col not in _TARGETS]

        if not self.features:
            raise ValueError("Selecciona al menos una variable")
        
        self._validate_columns(data)
        self.target = target
        self.algorithm = algorithm
        self.is_trained = False

        params = _json(hyperparameters or {})

        if algorithm != "LinearRegression":
            params.setdefault("random_state", SEED)

        if algorithm == "MLP" and isinstance(params.get("hidden_layer_sizes"), list):
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])

        estimator = _REGRESORS[algorithm]().set_params(**params)
        self.model = (make_pipeline(StandardScaler(), estimator)
                      if algorithm == "MLP" else estimator)

        self._metadata = {
            "algorithm": algorithm,
            "hyperparameters": _json(estimator.get_params(deep=False)),
            "custom": _json(metadata or {}),
            "features": self.features.copy(),
            "target": target,
            "metrics": {},
            "training": {},
        }

    @property
    def metadata(self) -> dict:
        return deepcopy(self._metadata)

    def _validate_columns(self, X: pd.DataFrame) -> None:
        missing = [col for col in self.features if col not in X.columns]
        if missing:
            raise ValueError(f"Faltan variables de entrada: {missing}")

    def train(self) -> dict:
        train_split = self._metadata["custom"].get("train_split", 0.8)

        X_train, X_val, y_train, y_val = train_test_split(
            self.data.loc[:, self.features],
            self.data[self.target],
            train_size=train_split,
            random_state=SEED,
        )

        candidate = clone(self.model)
        start = perf_counter()
        candidate.fit(X_train, y_train)
        elapsed = perf_counter() - start
        metrics = self._metrics(candidate, X_val, y_val)

        self.model = candidate
        self._metadata.update(
            metrics=metrics,
            training={
                "train_split": train_split,
                "train_samples": len(X_train),
                "validation_samples": len(X_val),
                "split_seed": SEED,
                "training_time_seconds": elapsed,
            },
        )
        self.is_trained = True
        return self.metadata

    @staticmethod
    def _metrics(model, X, y) -> dict:
        pred = model.predict(X)
        return {
            "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
        }


    def predict(self, X: pd.DataFrame) -> list[float]:
        if not self.is_trained:
            raise ValueError("Hay que entrenar el modelo primero")

        self._validate_columns(X)
        return self.model.predict(X.loc[:, self.features]).tolist()


