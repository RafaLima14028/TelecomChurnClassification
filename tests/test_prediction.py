from fastapi import status
from fastapi.testclient import TestClient

from telecomchurnclassification.schemas import PredictionClasses, PredictionResponse
from telecomchurnclassification.variables import CHURN, NOT_CHURN


def test_prediction_churn_valid_payload(client: TestClient):
    payload = {
        "senior_citizen": 0,
        "partner": 1,
        "dependents": 0,
        "tenure_months": 6,
        "phone_service": 1,
        "multiple_lines": 0,
        "internet_service": "Fiber optic",
        "online_security": 0,
        "online_backup": 0,
        "device_protection": 0,
        "tech_support": 0,
        "streaming_tv": 1,
        "streaming_movies": 1,
        "contract": "Month-to-month",
        "paperless_billing": 1,
        "payment_method": "Electronic check",
        "monthly_charges": 89.85,
        "total_charges": 539.10,
        "is_male": 1,
        "num_additional_services": 2,
        "historical_avg_monthly_charge": 89.85,
        "monthly_charge_per_service": 29.95,
        "has_family": 1,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == status.HTTP_200_OK

    assert set(response.json().keys()) == set(PredictionResponse.model_fields.keys())


def test_prediction_high_risk_customer(client: TestClient):
    payload = {
        "senior_citizen": 1,
        "partner": 0,
        "dependents": 0,
        "tenure_months": 1,
        "phone_service": 1,
        "multiple_lines": 1,
        "internet_service": "Fiber optic",
        "online_security": 0,
        "online_backup": 0,
        "device_protection": 0,
        "tech_support": 0,
        "streaming_tv": 1,
        "streaming_movies": 1,
        "contract": "Month-to-month",
        "paperless_billing": 1,
        "payment_method": "Electronic check",
        "monthly_charges": 105.50,
        "total_charges": 105.50,
        "is_male": 1,
        "num_additional_services": 2,
        "historical_avg_monthly_charge": 105.50,
        "monthly_charge_per_service": 35.17,
        "has_family": 0,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    prediction_value = data["prediction_value"]
    prediction_class = data["prediction_class"]
    prediction_probability = data["prediction_probability"]

    assert prediction_value == CHURN
    assert prediction_class == PredictionClasses.CHURN.value
    assert prediction_probability >= 0.5


def test_prediction_low_risk_customer(client: TestClient):
    payload = {
        "senior_citizen": 0,
        "partner": 1,
        "dependents": 1,
        "tenure_months": 72,
        "phone_service": 1,
        "multiple_lines": 1,
        "internet_service": "DSL",
        "online_security": 1,
        "online_backup": 1,
        "device_protection": 1,
        "tech_support": 1,
        "streaming_tv": 1,
        "streaming_movies": 1,
        "contract": "Two year",
        "paperless_billing": 0,
        "payment_method": "Bank transfer (automatic)",
        "monthly_charges": 84.00,
        "total_charges": 6048.00,
        "is_male": 1,
        "num_additional_services": 6,
        "historical_avg_monthly_charge": 84.00,
        "monthly_charge_per_service": 12.00,
        "has_family": 1,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    prediction_value = data["prediction_value"]
    prediction_class = data["prediction_class"]
    prediction_probability = data["prediction_probability"]

    assert prediction_value == NOT_CHURN
    assert prediction_class == PredictionClasses.NOT_CHURN.value
    assert prediction_probability < 0.5


def test_prediction_invalid_payload(client: TestClient):
    invalid_payload = {
        "senior_citizen": 0,
        "partner": 1,
        "dependents": 0,
        "tenure_months": 6,
        "phone_service": 1,
        "multiple_lines": 0,
        "internet_service": "Fiber optic",
        "online_security": 0,
        "online_backup": 0,
        "device_protection": 0,
        "tech_support": 0,
        "streaming_tv": 1,
        "streaming_movies": 1,
        "contract": "Month-to-month",
        "paperless_billing": 1,
        "payment_method": "Electronic check",
        "monthly_charges": "invalid_value",
        "total_charges": 539.10,
        "is_male": 1,
        "num_additional_services": 2,
        "historical_avg_monthly_charge": 89.85,
        "monthly_charge_per_service": 29.95,
        "has_family": 1,
    }

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
