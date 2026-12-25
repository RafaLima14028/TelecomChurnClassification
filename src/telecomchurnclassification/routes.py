from fastapi import APIRouter, Request

from .schemas import FeaturesInputRequest, PredictionResponse

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict_with_ml(features: FeaturesInputRequest, request: Request):
    """Executa a predição de churn a partir dos dados do cliente.

    Converte as features recebidas em um DataFrame e delega a inferência ao
    serviço de predição armazenado no estado da aplicação.

    Args:
        features: Dados de entrada do cliente validados pelo schema da requisição.
        request: Objeto de requisição HTTP do FastAPI com acesso ao estado da app.

    Returns:
        Objeto ``PredictionResponse`` com o valor, a classe e a probabilidade da
        predição.
    """
    df = features.to_dataframe()

    pred_response = request.app.state.prediction.predict(df)

    return pred_response
