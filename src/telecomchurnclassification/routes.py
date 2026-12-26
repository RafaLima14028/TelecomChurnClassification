from fastapi import APIRouter, Request

from src.telecomchurnclassification.schemas import FeaturesInputBatchRequest

from .schemas import FeaturesInputRequest, PredictionResponse

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict_with_ml(feature: FeaturesInputRequest, request: Request):
    """Executa a predição de churn a partir dos dados do cliente.

    Delega a inferência dos dados recebidos ao serviço de predição armazenado
    no estado da aplicação.

    Args:
        feature: Dados de entrada do cliente validados pelo schema da requisição.
        request: Objeto de requisição HTTP do FastAPI com acesso ao estado da app.

    Returns:
        Objeto ``PredictionResponse`` com o valor, a classe e a probabilidade da
        predição.
    """
    pred_response = request.app.state.prediction.predict(feature)

    return pred_response


@router.post("/predict/batch")
def predict_with_ml_in_batch(features: FeaturesInputBatchRequest, request: Request):
    """Executa a predição de churn em lote para múltiplos clientes.

    Delega a inferência de cada item recebido ao serviço de predição armazenado
    no estado da aplicação.

    Args:
        features: Lote de dados de entrada dos clientes validados pelo schema da requisição.
        request: Objeto de requisição HTTP do FastAPI com acesso ao estado da app.

    Returns:
        Lista de objetos ``PredictionResponse`` com o valor, a classe e a
        probabilidade da predição para cada cliente enviado.
    """
    return request.app.state.prediction.predict_batch(features)
