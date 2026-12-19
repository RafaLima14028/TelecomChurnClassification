import pickle

import pandas as pd
from fastapi import HTTPException, status
from sklearn.pipeline import Pipeline

from .schemas import PredictionClasses, PredictionResponse
from .variables import IS_CHURN, MAX_NUM_DECIMAL_PLACES, MODEL_PATH


class Prediction:
    def __init__(self):
        self.__model: Pipeline | None = None

    def load_model(self) -> None:
        if self.__model is None:
            try:
                with open(MODEL_PATH, "rb") as file:
                    model = pickle.load(file)

                if model is None or not isinstance(model, Pipeline):
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Modelo do tipo errado",
                    )

                self.__model = model
            except pickle.UnpicklingError as error:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Não foi possível abrir o arquivo pickle com o modelo",
                ) from error

    def unload_model(self) -> None:
        if self.__model is not None:
            self.__model = None

    def predict(self, data_to_predict: pd.DataFrame) -> PredictionResponse:
        if self.__model is None:
            self.load_model()

        self.__check_model_is_load()

        pred = self.__model.predict(data_to_predict)  # ty: ignore[missing-union-attribute]
        proba = self.__model.predict_proba(data_to_predict)[:, 1]  # ty: ignore[missing-union-attribute]

        prediction_value, prediction_class, prediction_probability = self.__cast_predict_response(
            pred, proba
        )

        return PredictionResponse(
            prediction_value=prediction_value,
            prediction_class=prediction_class,
            prediction_probability=prediction_probability,
        )

    def __cast_predict_response(self, pred, proba):
        try:
            prediction_value = int(pred[0])
            prediction_class = (
                PredictionClasses.CHURN
                if prediction_value == IS_CHURN
                else PredictionClasses.NOT_CHURN
            )
            prediction_probability = round(float(proba[0]), MAX_NUM_DECIMAL_PLACES)
        except TypeError as error:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Erro no cast dos valores",
            ) from error

        return prediction_value, prediction_class, prediction_probability

    def __check_model_is_load(self):
        if self.__model is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Modelo não carregado",
            )


_prediction = None


def get_prediction() -> Prediction:
    global _prediction

    if _prediction is None:
        _prediction = Prediction()

    return _prediction
