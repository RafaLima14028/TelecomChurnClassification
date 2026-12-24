import pickle

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from sklearn.pipeline import Pipeline

from .schemas import PredictionClasses, PredictionResponse
from .variables import CHURN, MAX_NUM_DECIMAL_PLACES, MODEL_PATH


class Prediction:
    def __init__(self):
        self._model: Pipeline | None = None

    def load_model(self) -> None:
        if self._model is None:
            try:
                with open(MODEL_PATH, "rb") as file:
                    model = pickle.load(file)

                if model is None or not isinstance(model, Pipeline):
                    self._model = None

                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Modelo do tipo errado",
                    )

                self._model = model
            except pickle.UnpicklingError as error:
                self._model = None

                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Não foi possível abrir o arquivo pickle com o modelo",
                ) from error

    def unload_model(self) -> None:
        if self._model is not None:
            self._model = None

    def predict(self, data_to_predict: pd.DataFrame) -> PredictionResponse:
        if self._model is None:
            self.load_model()

        prediction_value, prediction_class, prediction_probability = (
            self._predict_with_cast(data_to_predict)
        )

        return PredictionResponse(
            prediction_value=prediction_value,
            prediction_class=prediction_class,
            prediction_probability=prediction_probability,
        )

    def _predict_with_cast(
        self, data_to_predict: pd.DataFrame
    ) -> tuple[float, str, float]:
        pred = self._model.predict_proba(data_to_predict)[0]  # ty: ignore[missing-union-attribute]

        try:
            prediction_value = int(np.argmax(pred))

            prediction_probability = round(
                float(pred[prediction_value]), MAX_NUM_DECIMAL_PLACES
            )

            prediction_class = (
                PredictionClasses.CHURN.value
                if prediction_value == CHURN
                else PredictionClasses.NOT_CHURN.value
            )
        except TypeError as error:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Erro no cast dos valores",
            ) from error

        return prediction_value, prediction_class, prediction_probability

    def check_model_is_loaded(self) -> bool:
        return self._model is not None


_prediction = None


def get_prediction() -> Prediction:
    global _prediction

    if _prediction is None:
        _prediction = Prediction()

    return _prediction
