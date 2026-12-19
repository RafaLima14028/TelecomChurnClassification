from fastapi import APIRouter, Request

from .schemas import FeaturesInputRequest, PredictionResponse

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict_with_ml(features: FeaturesInputRequest, request: Request):
    df = features.to_dataframe()

    pred_response = request.app.state.prediction.predict(df)

    return pred_response
