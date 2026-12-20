import bentoml
from bentoml.exceptions import InvalidArgument

from src.modelos.modelo import BaseModel

import pandas as pd

DATA_PATH = 'data/data_original.parquet'

def load_data(path):
    return pd.read_parquet(path)


@bentoml.service(workers=1)
class DecayCoefficientService:

    def __init__(self):
        self.data = load_data(DATA_PATH)
        self.model = None

    @bentoml.api
    def predict(
        self,
        data,
    ):

        if self.model is None:
            raise InvalidArgument("Hay que cargar un modelo.")

        X = pd.DataFrame(data)
        return self.model.predict(X)

    @bentoml.api
    def train(
        self,
        algorithm: str,
        hyperparameters,
        target: str,
        lever_position: float, # LP
        features = None,
        custom = None,
    ):
        self.model = BaseModel(
            data = self.data, 
            algorithm = algorithm, 
            target = target,
            lever_position = lever_position, # LP
            hyperparameters=hyperparameters,
            features=features,
            metadata=custom,
            )

        self.model.train()

        return self.model._metadata
