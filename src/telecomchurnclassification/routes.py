from fastapi import APIRouter, Query, Request, Response

from .schemas import FeaturesInputBatchRequest, FeaturesInputRequest, PredictionResponse
from .services.explain_service import Explain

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


@router.post("/predict/explain")
def explication_prediction(
    feature: FeaturesInputRequest,
    request: Request,
    max_display: int = Query(default=15, gt=0),
):
    """Gera uma explicação visual (SHAP) para a predição de churn do cliente.

    Recupera o pipeline carregado no estado da aplicação, calcula os valores SHAP
    locais para a classe de churn e retorna um gráfico de barras horizontais em PNG.

    Args:
        feature: Dados de entrada do cliente validados pelo schema da requisição.
        request: Objeto de requisição HTTP do FastAPI com acesso ao estado da app.
        max_display: Quantidade máxima de features mais impactantes exibidas no
            gráfico (deve ser maior que zero).

    Returns:
        Objeto ``Response`` contendo os bytes do gráfico em formato ``image/png``.
    """
    pipeline = request.app.state.prediction.get_pipeline()

    explain = Explain(pipeline=pipeline)
    img_bytes = explain.explain(feature, max_display)

    return Response(content=img_bytes, media_type="image/png")
