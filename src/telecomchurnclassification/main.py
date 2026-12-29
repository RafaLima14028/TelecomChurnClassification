from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status

from .routes import router as ml_router
from .services.prediction_service import get_prediction


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Gerencia o ciclo de vida da aplicação FastAPI.

    Inicializa o serviço de predição e carrega o modelo na inicialização,
    garantindo o descarregamento do modelo durante o encerramento.

    Args:
        app: Instância da aplicação FastAPI.

    Yields:
        Controle de execução para a aplicação enquanto o modelo permanece em memória.
    """
    print("Aplicação inicializando...")

    app.state.prediction = get_prediction()

    print("Carregando o modelo...")
    app.state.prediction.load_model()
    print("Modelo carregado")

    yield

    print("Descarregando modelo...")
    app.state.prediction.unload_model()
    print("Modelo descarregado")

    print("Aplicação finalizando...")


app = FastAPI(
    title="Telecom Churn Classification",
    version="1.0.0",
    summary="API para classificação de churn em telecomunicações.",
    description=(
        "Esta API disponibiliza endpoints para realizar previsões de churn "
        "de clientes de telecomunicações, gerar explicações visuais com SHAP "
        "e verificar a saúde do serviço."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    redirect_slashes=True,
)

app.include_router(ml_router)


@app.get("/healthy", status_code=status.HTTP_200_OK)
def healthy(request: Request):
    """Verifica o status de saúde da API e se o modelo está carregado.

    Args:
        request: Objeto de requisição HTTP do FastAPI com acesso ao estado da app.

    Returns:
        Dicionário contendo a chave ``status`` com valor ``"healthy"`` se o modelo
        estiver carregado ou ``"unhealthy"`` caso contrário.
    """
    is_model_loaded = request.app.state.prediction.check_model_is_loaded()

    return {"status": "healthy" if is_model_loaded else "unhealthy"}
