import enum
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

BinaryFlag = Literal[0, 1]


class PredictionClasses(enum.Enum):
    CHURN = "Churn"
    NOT_CHURN = "Not Churn"


class FeaturesInputRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    senior_citizen: BinaryFlag = Field(alias="Senior Citizen")
    partner: BinaryFlag = Field(alias="Partner")
    dependents: BinaryFlag = Field(alias="Dependents")
    tenure_months: int = Field(ge=0, alias="Tenure Months")
    phone_service: BinaryFlag = Field(alias="Phone Service")
    multiple_lines: BinaryFlag = Field(alias="Multiple Lines")
    internet_service: str = Field(alias="Internet Service")
    online_security: BinaryFlag = Field(alias="Online Security")
    online_backup: BinaryFlag = Field(alias="Online Backup")
    device_protection: BinaryFlag = Field(alias="Device Protection")
    tech_support: BinaryFlag = Field(alias="Tech Support")
    streaming_tv: BinaryFlag = Field(alias="Streaming TV")
    streaming_movies: BinaryFlag = Field(alias="Streaming Movies")
    contract: str = Field(alias="Contract")
    paperless_billing: BinaryFlag = Field(alias="Paperless Billing")
    payment_method: str = Field(alias="Payment Method")
    monthly_charges: float = Field(ge=0.0, alias="Monthly Charges")
    total_charges: float = Field(ge=0.0, alias="Total Charges")
    is_male: BinaryFlag = Field(alias="Is Male")
    num_additional_services: int = Field(ge=0, alias="Num Additional Services")
    historical_avg_monthly_charge: float = Field(ge=0.0, alias="Historical AVG Monthly Charge")
    monthly_charge_per_service: float = Field(ge=0.0, alias="Monthly Charge per Service")
    has_family: BinaryFlag = Field(alias="Has Family")

    def to_dataframe(self) -> pd.DataFrame:
        data = self.model_dump(by_alias=True)
        df = pd.DataFrame([data])

        binary_cols = [
            "Senior Citizen",
            "Partner",
            "Dependents",
            "Phone Service",
            "Multiple Lines",
            "Online Security",
            "Online Backup",
            "Device Protection",
            "Tech Support",
            "Streaming TV",
            "Streaming Movies",
            "Paperless Billing",
            "Is Male",
            "Has Family",
        ]

        df[binary_cols] = df[binary_cols].astype("int64")

        return df


class PredictionResponse(BaseModel):
    prediction_value: int
    prediction_class: PredictionClasses
    prediction_probability: float
