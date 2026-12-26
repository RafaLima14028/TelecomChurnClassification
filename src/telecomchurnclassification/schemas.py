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
    """Rótulos textuais possíveis para a classificação de churn.

    Attributes:
        CHURN: Indica que o cliente possui previsão de cancelamento.
        NOT_CHURN: Indica que o cliente possui previsão de permanência.
    """

    CHURN = "Churn"
    NOT_CHURN = "Not Churn"


class FeaturesInputRequest(BaseModel):
    """Schema de entrada com as características do cliente para predição.

    Aceita os nomes dos campos em snake_case ou seus respectivos aliases originais
    e calcula automaticamente features derivadas via campos computados.

    Attributes:
        senior_citizen: Indicador binário se o cliente é idoso (0 ou 1).
        partner: Indicador binário se o cliente possui parceiro(a) (0 ou 1).
        dependents: Indicador binário se o cliente possui dependentes (0 ou 1).
        tenure_months: Tempo de permanência do cliente em meses (>= 0).
        phone_service: Indicador binário de serviço telefônico (0 ou 1).
        multiple_lines: Indicador binário de múltiplas linhas telefônicas (0 ou 1).
        internet_service: Tipo de serviço de internet contratado.
        online_security: Indicador binário de segurança online (0 ou 1).
        online_backup: Indicador binário de backup online (0 ou 1).
        device_protection: Indicador binário de proteção de dispositivo (0 ou 1).
        tech_support: Indicador binário de suporte técnico (0 ou 1).
        streaming_tv: Indicador binário de streaming de TV (0 ou 1).
        streaming_movies: Indicador binário de streaming de filmes (0 ou 1).
        contract: Tipo de contrato vigente.
        paperless_billing: Indicador binário de fatura digital (0 ou 1).
        payment_method: Método de pagamento utilizado pelo cliente.
        monthly_charges: Valor cobrado mensalmente (>= 0.0).
        total_charges: Valor total acumulado cobrado (>= 0.0).
        is_male: Indicador binário se o cliente é do sexo masculino (0 ou 1).
    """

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
        """Calcula a quantidade de serviços adicionais contratados.

        Soma os indicadores de segurança online, backup online, proteção de
        dispositivo, suporte técnico, streaming de TV e streaming de filmes.

        Returns:
            Número inteiro de serviços adicionais ativos (entre 0 e 6).
        """
        return int(
            self.online_security
            + self.online_backup
            + self.device_protection
            + self.tech_support
            + self.streaming_tv
            + self.streaming_movies
        )

    @computed_field(alias="Historical AVG Monthly Charge")
    @property
    def historical_avg_monthly_charge(self) -> float | None:
        """Calcula a cobrança mensal média histórica do cliente.

        Returns:
            Razão entre ``total_charges`` e ``tenure_months``, ou ``0.0`` caso
            ``tenure_months`` seja menor ou igual a zero.
        """
        if self.tenure_months <= 0:
            return 0.0

        return self.total_charges / self.tenure_months

    @computed_field(alias="Monthly Charge per Service")
    @property
    def monthly_charge_per_service(self) -> float:
        """Calcula a razão entre cobrança mensal e quantidade de serviços adicionais.

        Utiliza o mínimo de 1 serviço no divisor para evitar divisão por zero.

        Returns:
            Valor de ``monthly_charges`` dividido por ``max(num_additional_services, 1)``.
        """
        return self.monthly_charges / max(self.num_additional_services, 1)

    @computed_field(alias="Has Family")
    @property
    def has_family(self) -> BinaryFlag:
        """Indica se o cliente possui vínculo familiar (parceiro ou dependentes).

        Returns:
            ``1`` se ``partner`` ou ``dependents`` for 1; ``0`` caso contrário.
        """
        return min(self.partner + self.dependents, 1)  # ty: ignore[invalid-explicit-return]

    def to_dataframe(self) -> pd.DataFrame:
        """Converte os dados da requisição em um DataFrame de uma única linha.

        Exporta os campos (incluindo os computados) usando os aliases e força o
        tipo ``int64`` nas colunas binárias esperadas pelo modelo.

        Returns:
            DataFrame pronto para inferência no pipeline de machine learning.
        """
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


class FeaturesInputBatchRequest(BaseModel):
    """Schema de entrada para predição de churn em lote.

    Attributes:
        items: Lista de objetos com as características dos clientes para predição.
    """

    items: list[FeaturesInputRequest]


class PredictionResponse(BaseModel):
    """Schema de resposta da predição de churn.

    Attributes:
        prediction_value: Valor inteiro da classe predita pelo modelo (0 ou 1).
        prediction_class: Rótulo textual correspondente à classe predita.
        prediction_probability: Probabilidade associada à classe predita.
    """

    prediction_value: int
    prediction_class: PredictionClasses
    prediction_probability: float
