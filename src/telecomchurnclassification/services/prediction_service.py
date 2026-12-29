import pickle

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from sklearn.pipeline import Pipeline

from ..schemas import (
    FeaturesInputBatchRequest,
    FeaturesInputRequest,
    PredictionClasses,
    PredictionResponse,
)
from ..variables import CHURN, MAX_NUM_DECIMAL_PLACES, MODEL_PATH


class Prediction:
    """Serviço responsável pelo ciclo de vida do modelo e inferência de churn.

    Gerencia o carregamento e descarregamento de um pipeline scikit-learn
    serializado em pickle e realiza predições formatadas para resposta da API.
    """

    def __init__(self):
        """Inicializa o serviço sem nenhum modelo carregado em memória."""
        self._model: Pipeline | None = None

    def load_model(self) -> None:
        """Carrega o pipeline do modelo a partir do arquivo configurado.

        Se o modelo já estiver carregado, nenhuma ação é executada.

        Raises:
            HTTPException: Erro 500 se o objeto carregado for nulo, não for uma
                instância de ``sklearn.pipeline.Pipeline`` ou se falhar ao
                desserializar o arquivo pickle.
        """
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
        """Descarrega o modelo da memória, caso esteja carregado."""
        if self._model is not None:
            self._model = None

    def predict(self, feature: FeaturesInputRequest) -> PredictionResponse:
        """Realiza a predição de churn para os dados informados.

        Carrega o modelo automaticamente caso ainda não esteja em memória e
        converte as características recebidas em um DataFrame para inferência.

        Args:
            feature: Dados de entrada do cliente validados pelo schema
                ``FeaturesInputRequest``.

        Returns:
            Resposta estruturada com o índice da classe predita, o rótulo da classe
            e a probabilidade associada.
        """
        if self._model is None:
            self.load_model()

        df = feature.to_dataframe()

        prediction_value, prediction_class, prediction_probability = (
            self._predict_with_cast(df)
        )

        return PredictionResponse(
            prediction_value=prediction_value,
            prediction_class=prediction_class,
            prediction_probability=prediction_probability,
        )

    def predict_batch(self, features: FeaturesInputBatchRequest):
        """Realiza a predição de churn em lote para múltiplos clientes.

        Executa a predição individual de cada item da requisição utilizando o
        método ``predict``.

        Args:
            features: Requisição em lote contendo a lista de características dos
                clientes a serem avaliados.

        Returns:
            Lista de objetos ``PredictionResponse`` com o índice da classe predita,
            o rótulo da classe e a probabilidade associada para cada cliente.
        """
        list_of_response = []

        for feat in features.items:
            pred = self.predict(feat)
            list_of_response.append(pred)

        return list_of_response

    def _predict_with_cast(
        self, data_to_predict: pd.DataFrame
    ) -> tuple[float, str, float]:
        """Executa ``predict_proba`` e converte a saída para tipos primitivos.

        Args:
            data_to_predict: DataFrame contendo as features esperadas pelo pipeline.

        Returns:
            Tupla com ``(prediction_value, prediction_class, prediction_probability)``,
            onde o valor é o índice inteiro da classe mais provável, a classe é o
            rótulo textual de churn e a probabilidade é arredondada para
            ``MAX_NUM_DECIMAL_PLACES`` casas decimais.

        Raises:
            HTTPException: Erro 500 caso ocorra ``TypeError`` durante a conversão
                dos valores retornados pelo modelo.
        """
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
        """Indica se o modelo está atualmente carregado em memória.

        Returns:
            ``True`` se houver um modelo carregado; ``False`` caso contrário.
        """
        return self._model is not None

    def get_pipeline(self) -> Pipeline | None:
        """Retorna o pipeline scikit-learn atualmente carregado em memória.

        Returns:
            Instância de ``Pipeline`` carregada ou ``None`` caso o modelo não
            esteja carregado.
        """
        return self._model


_prediction = None


def get_prediction() -> Prediction:
    """Retorna a instância singleton do serviço de predição.

    Cria uma nova instância de ``Prediction`` na primeira chamada e a reutiliza
    nas chamadas subsequentes.

    Returns:
        Instância única de ``Prediction``.
    """
    global _prediction

    if _prediction is None:
        _prediction = Prediction()

    return _prediction
