# Predição de Churn em Telecom - Tech Challenge - Fase 1 (PosTech FIAP)

## Sumário

1. [Como Rodar](#como-rodar)
2. [Entregáveis](#entregáveis)
3. [Dataset](#dataset)
4. [Tecnologias usadas](#tecnologias-usadas)
5. [Estrutura do projeto](#estrutura-do-projeto)
6. [Endpoints](#endpoints)
7. [Documentação](#documentação)
8. [Resultados](#resultados)

## Como rodar

1. Instale o Python (versão 3.13 ou superior)

    Baixe o instalador em [python.org](https://www.python.org/downloads/) e, no Windows, marque a opção **Add Python to PATH** durante a instalação. Confira a versão instalada:

    ```bash
    python --version
    ```

    Se o comando `python` não estiver disponível no Windows, use `py --version`.

2. Instale o `uv`

    O `uv` é usado para criar o ambiente virtual e instalar as dependências do projeto. No Windows PowerShell, execute:

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    Em macOS ou Linux, execute:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    Feche e abra o terminal novamente, se necessário, e verifique a instalação:

    ```bash
    uv --version
    ```

3. Instale o Git

    Baixe e instale o Git em [git-scm.com](https://git-scm.com/downloads). Depois, confirme que ele está disponível no terminal:

    ```bash
    git --version
    ```

4. Verifique as instalações

    Antes de continuar, confirme que Python, `uv` e Git estão instalados:

    ```bash
    python --version
    uv --version
    git --version
    ```

    O Python deve estar na versão 3.13 ou superior.

5. Ative o ambiente virtual

    Na raiz do projeto, crie o ambiente virtual com o `uv`:

    ```bash
    uv venv
    ```

    No Windows PowerShell, ative-o com:

    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```

    No macOS ou Linux, use:

    ```bash
    source .venv/bin/activate
    ```

    Quando o ambiente estiver ativo, o nome `.venv` aparecerá no início da linha do terminal.

6. Clone o repositório para sua máquina local

    No terminal, navegue até a pasta em que deseja salvar o projeto e execute o comando abaixo, substituindo `<URL_DO_REPOSITORIO>` pela URL do repositório no GitHub:

    ```bash
    git clone https://github.com/RafaLima14028/TelecomChurnClassification
    cd TelecomChurnClassification
    ```

7. Instale as dependências do projeto

    Na pasta do projeto, instale as dependências de produção e de desenvolvimento usando o `uv`:

    ```bash
    uv sync --dev
    ```

    O comando também garante que o ambiente virtual e o arquivo `uv.lock` estejam sincronizados com o projeto.

8. Executando o projeto

## Entregáveis

| Etapas  | Onde está                                                                                                                                                                                  |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Etapa 1 | ML Canvas: [docs/ml_canvas.md](./docs/ml_canvas.md)<br>Notebook de EDA: [notebooks/eda.ipynb](./notebooks/eda.ipynb)<br>Definição de Mátricas: [docs/ml_canvas.md](./docs/ml_canvas.md#5-métricas-e-avaliação)<br>Baseline de regressão logística: [notebooks/logistic_regression.ipynb](./notebooks/logistic_regression.ipynb) |
| Etapa 2 | Árvore de Decisão: [notebooks/random_forest.ipynb](./notebooks/random_forest.ipynb)<br>MLPClassifier: [notebooks/mlp.ipynb](./notebooks/mlp.ipynb)<br>Experimentos: [MLFlow](mlflow.db)<br>Modelo final treinado: [model/model.pkl](./model/model.pkl)<br>Comparação entre modelos: [docs/model_comparison.md](./docs/model_comparison.md)                                                                                                                                |
| Etapa 3 | Criação e refatoração da API em FastAPI: [src/telecomchurnclassification/](./src/telecomchurnclassification/)<br>Testes Pytest: [tests](./tests)                                           |
| Etapa 4 | Finalização do README: [este arquivo](./README.md)<br>Model Card: [docs/model_card.md](./docs/model_card.md)<br>Gravação do Vídeo: [docs/video.md](./docs/video.md)                                                                                            |

## O que foi realizado

- [x] Repositório no GitHub
- [x] Construção da estrutura de pastas
- [x] Uso do pyproject.toml e .gitignore
- Etapa 1:
    - [x] Preencher ML Canvas
    - [x] EDA
    - [x] Definição das métricas
    - [x] Treinamento do modelo de regressão logística (Scikit-Learn)
- Etapa 2:
    - [x] Treinamento do modelo de árvore de decisão ou ensembles
    - [x] Treinamento do modelo de MLPClassifier
    - [x] Aplicação de validação cruzada
    - [x] Registro dos resultados (MLFlow)
    - [x] Comparação do desempenho dos modelos
- Etapa 3:
    - [x] Refatoração para a pasta `/src`
    - [x] Construção da API
    - [x] Criação de testes unitários
- Etapa 4:
    - [x] Criação do Model Card
    - [ ] Finalização do `README.md`
- [ ] Gravação do vídeo (método STAR)
- Opcionais:
    - [ ] Criação do Dockerfile e .dockerignore

## Dataset

Para esse projeto foi utilizado o dataset [Telco Customer Churn da IBM](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset) nas etapas de pré-processamento, treinamento e valiação dos modelos testados. Os datasets foram colocados na pasta [data](./data/) e existem o mesmo dataset nos formatos [Excel](./data/Telco_customer_churn.xlsx) e [CSV](./data/Telco_customer_churn.csv)

## Tecnologias usadas

- [Python 3.12.2](https://www.python.org/)
- [uv 0.13.1](https://github.com/astral-sh/uv)
- [Jupyter Notebook](https://jupyter.org/)
- [Scikit-Learn](https://scikit-learn.org/stable/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Pytest](https://pytest.org/en/stable/)

## Estrutura do projeto

```text
.
├── data/
│   ├── Telco_customer_churn.csv             # Dataset original em formato CSV
│   ├── Telco_customer_churn.xlsx            # Dataset original em formato Excel
│   └── Telco_customer_churn_eda.csv         # Dataset processado após a EDA
├── docs/
│   ├── ml_canvas.md                         # ML Canvas e definição de métricas
│   ├── model_card.md                        # Model Card do modelo campeão
│   └── model_comparison.md                  # Comparação entre os modelos
├── models/
│   └── model.pkl                            # Modelo final treinado (Pipeline)
├── notebooks/
│   ├── mlruns/                              # Artefatos registrados pelo MLflow
│   ├── download_champion_model.ipynb        # Download do modelo campeão do MLflow
│   ├── eda.ipynb                            # Análise exploratória dos dados (EDA)
│   ├── logistic_regression.ipynb            # Baseline com Regressão Logística
│   ├── mlp.ipynb                            # Experimento com MLPClassifier
│   └── random_forest.ipynb                  # Experimento com Random Forest
├── src/
│   └── telecomchurnclassification/
│       ├── __init__.py                      # Inicialização do pacote
│       ├── main.py                          # App FastAPI, lifespan e /healthy
│       ├── prediction_service.py            # Carregamento do modelo e predição
│       ├── routes.py                        # Rotas da API (endpoint /predict)
│       ├── schemas.py                       # Schemas Pydantic de entrada e saída
│       └── variables.py                     # Constantes e caminho do modelo
├── tests/
│   ├── conftest.py                          # Fixtures do Pytest (TestClient)
│   └── test_prediction.py                   # Testes do endpoint /predict
├── .gitignore                               # Arquivos ignorados pelo Git
├── .python-version                          # Versão padrão do Python
├── mlflow.db                                # Banco SQLite de experimentos do MLflow
├── pyproject.toml                           # Configurações e dependências do projeto
├── README.md                                # Documentação principal
└── uv.lock                                  # Versões fixadas das dependências
```

- `data/`: armazena os datasets originais e o arquivo tratado após a análise exploratória.
- `docs/`: reúne a documentação complementar (`ml_canvas.md`, `model_card.md` e `model_comparison.md`).
- `models/`: armazena o pipeline/modelo final serializado (`model.pkl`).
- `notebooks/`: contém os notebooks de EDA, treinamento/avaliação, download do modelo campeão e os artefatos locais do MLflow (`mlruns/`).
- `src/`: concentra o código-fonte da API FastAPI, organizado como pacote Python.
- `tests/`: contém as fixtures e testes automatizados com Pytest.
- `mlflow.db`: banco de dados SQLite com o registro dos experimentos e métricas do MLflow.

## Endpoints

- `GET /health`: verifica se a aplicação está em execução;
- `POST /predict`: recebe os dados do cliente e retorna a propensão a churn.

## Documentação

## Resultados
