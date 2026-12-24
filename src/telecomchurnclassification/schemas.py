import enum
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, computed_field

InternetTypes = Literal["DSL", "Fiber optic", "No"]
ContractTypes = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodsTypes = Literal[
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]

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
    internet_service: InternetTypes = Field(alias="Internet Service")
    online_security: BinaryFlag = Field(alias="Online Security")
    online_backup: BinaryFlag = Field(alias="Online Backup")
    device_protection: BinaryFlag = Field(alias="Device Protection")
    tech_support: BinaryFlag = Field(alias="Tech Support")
    streaming_tv: BinaryFlag = Field(alias="Streaming TV")
    streaming_movies: BinaryFlag = Field(alias="Streaming Movies")
    contract: ContractTypes = Field(alias="Contract")
    paperless_billing: BinaryFlag = Field(alias="Paperless Billing")
    payment_method: PaymentMethodsTypes = Field(alias="Payment Method")
    monthly_charges: float = Field(ge=0.0, alias="Monthly Charges")
    total_charges: float = Field(ge=0.0, alias="Total Charges")
    is_male: BinaryFlag = Field(alias="Is Male")

    @computed_field(alias="Num Additional Services")
    @property
    def num_additional_services(self) -> int:
        return int(
            self.online_security
            + self.device_protection
            + self.tech_support
            + self.streaming_tv
            + self.streaming_movies
        )

    @computed_field(alias="Historical AVG Monthly Charge")
    @property
    def historical_avg_monthly_charge(self) -> float | None:
        if self.tenure_months <= 0:
            return 0.0

        return self.total_charges / self.tenure_months

    @computed_field(alias="Monthly Charge per Service")
    @property
    def monthly_charge_per_service(self) -> float:
        return self.total_charges / max(self.num_additional_services, 1)

    @computed_field(alias="Has Family")
    @property
    def has_family(self) -> BinaryFlag:
        return min(self.partner + self.dependents, 1)  # ty: ignore[invalid-explicit-return]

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
