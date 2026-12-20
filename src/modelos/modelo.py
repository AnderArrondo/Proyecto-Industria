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

from sklearn.model_selection import KFold, cross_validate, train_test_split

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
        lever_position: float, # LP
        hyperparameters: dict | str | None = None,
        features: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.data = data

        if algorithm not in _REGRESORS:
            raise ValueError(f"Elige uno de {list(_REGRESORS)}")
        if lever_position not in data['lp'].unique():
            raise ValueError(f"Selecciona un lever-position válido. {list(data['lp'].unique())}")
        if target not in _TARGETS:
            raise ValueError(f"Elige un target de los disponibles {list(_TARGETS)}")
        if target not in data.columns:
            raise ValueError(f"Falta la columna objetivo: {target}")

        self.f_data = self.data.loc[self.data["lp"].eq(lever_position)]


        columns = self.data.columns if features is None else features
        self.features = [col for col in columns if col not in _TARGETS]

        if not self.features:
            raise ValueError("Selecciona al menos una variable")
        
        self._validate_columns(data)
        self.target = target
        self.algorithm = algorithm
        self.is_trained = False

        if isinstance(hyperparameters, str):
            try:
                hyperparameters = json.loads(hyperparameters)
            except json.JSONDecodeError as exc:
                raise ValueError("hyperparameters debe ser un objeto JSON o null") from exc
        if hyperparameters is not None and not isinstance(hyperparameters, dict):
            raise ValueError("hyperparameters debe ser un objeto JSON o null")
        params = _json(hyperparameters if hyperparameters is not None else {})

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
        custom = self._metadata["custom"]
        train_split = custom.get("train_split", 0.8)
        shuffle = custom.get("shuffle", True)
        use_cv = custom.get("cross_validation", False)
        folds = custom.get("cv_folds", 5)

        if not isinstance(shuffle, bool) or not isinstance(use_cv, bool):
            raise ValueError("shuffle y cross_validation deben ser booleanos")
        
        if not isinstance(train_split, (float, int)) or not 0 < train_split < 1:
            raise ValueError("train_split debe estar entre 0 y 1, sin incluirlos")
        
        seed = SEED if shuffle else None

        X_train, X_val, y_train, y_val = train_test_split(
            self.f_data.loc[:, self.features],
            self.f_data[self.target],
            train_size=train_split,
            shuffle=shuffle,
            random_state=seed,
        )

        if len(y_val) < 2:
            raise ValueError("R2 requiere al menos dos observaciones de validación")

        start = perf_counter()
        cv_metrics = {}
        if use_cv:
            maximum = len(X_train) // 2

            if type(folds) is not int or not 2 <= folds <= maximum:
                raise ValueError(f"cv_folds debe ser un entero entre 2 y {maximum}")
            
            scores = cross_validate(
                self.model, X_train, y_train,
                cv=KFold(n_splits=folds, shuffle=shuffle, random_state=seed),
                scoring={"mae": "neg_mean_absolute_error",
                         "rmse": "neg_root_mean_squared_error", "r2": "r2"},
                error_score="raise",
            )
            for metric in ("mae", "rmse", "r2"):
                values = scores[f"test_{metric}"]
                if metric != "r2":
                    values = -values
                cv_metrics[metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "folds": values.tolist(),
                }

        candidate = clone(self.model)
        candidate.fit(X_train, y_train)
        elapsed = perf_counter() - start
        metrics = self._metrics(candidate, X_val, y_val)

        self.model = candidate
        self._metadata.update(
            metrics=metrics,
            cv_metrics=cv_metrics,
            training={
                "train_split": train_split,
                "train_samples": len(X_train),
                "validation_samples": len(X_val),
                "split_seed": seed,
                "shuffle": shuffle,
                "cross_validation": use_cv,
                "cv_folds": folds if use_cv else None,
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