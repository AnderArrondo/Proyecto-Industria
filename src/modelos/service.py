import bentoml
from bentoml.exceptions import InvalidArgument

from modelo import BaseModel

import pandas as pd

DATA_PATH = ''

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
        features = None,
        custom = None,
    ):
        self.model = BaseModel(
            data = self.data, 
            algorithm = algorithm, 
            target = target,
            hyperparameters=hyperparameters,
            features=features,
            metadata=custom,
            )

        self.model.train()

        return self.model._metadata
