from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, status

from .prediction_service import get_prediction
from .routes import router as ml_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    app.state.prediction = get_prediction()

    print("Carregando o modelo...")
    app.state.prediction.load_model()
    print("Modelo carregado")

    yield

    print("Descarregando modelo...")
    app.state.prediction.unload_model()
    print("Modelo descarregado")


app = FastAPI(
    title="Telecom Churn Classification",
    version="1.0.0",
    summary="API para classificação de churn em telecomunicações.",
    description=(
        "Esta API disponibiliza endpoints para realizar previsões de churn "
        "de clientes de telecomunicações e verificar a saúde do serviço."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    redirect_slashes=True,
)

app.include_router(ml_router)


@app.get("/health", status_code=status.HTTP_200_OK)
def health():
    return {"status": "ok"}
