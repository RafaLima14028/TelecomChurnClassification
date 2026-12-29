# Predição de Churn em Telecom - Tech Challenge - Fase 1 (PosTech FIAP)

## Sumário

1. [Como rodar](#como-rodar)
2. [Entregáveis](#entregáveis)
3. [O que foi realizado](#o-que-foi-realizado)
4. [Dataset](#dataset)
5. [Tecnologias usadas](#tecnologias-usadas)
6. [Estrutura do projeto](#estrutura-do-projeto)
7. [Endpoints](#endpoints)
8. [Documentação](#documentação)
9. [Resultados](#resultados)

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

5. Clone o repositório para sua máquina local

    No terminal, navegue até a pasta em que deseja salvar o projeto e execute:

    ```bash
    git clone https://github.com/RafaLima14028/TelecomChurnClassification
    cd TelecomChurnClassification
    ```

6. Crie e ative o ambiente virtual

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

7. Instale as dependências do projeto

    Na pasta do projeto, instale as dependências de produção e de desenvolvimento usando o `uv`:

    ```bash
    uv sync --dev
    ```

    O comando também garante que o ambiente virtual e o arquivo `uv.lock` estejam sincronizados com o projeto.

8. Executando o projeto

    **Iniciar a API (modo desenvolvimento):**

    ```bash
    uv run task dev
    ```

    Ou diretamente com o Uvicorn:

    ```bash
    uv run uvicorn telecomchurnclassification.main:app --host 0.0.0.0 --port 8000 --reload
    ```

    Com o servidor em execução:
    - API: `http://localhost:8000`
    - Swagger UI: `http://localhost:8000/docs`
    - ReDoc: `http://localhost:8000/redoc`

    **Executar os testes automatizados:**

    ```bash
    uv run pytest
    ```

    **Executar verificação e correção de estilo (Ruff):**

    ```bash
    uv run task ruff
    ```

    **Visualizar experimentos no MLflow:**

    ```bash
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
    ```

## Entregáveis

| Etapas  | Onde está                                                                                                                                                                                                                                                                                                                                                |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Etapa 1 | ML Canvas: [docs/ml_canvas.md](./docs/ml_canvas.md)<br>Notebook de EDA: [notebooks/eda.ipynb](./notebooks/eda.ipynb)<br>Definição de Métricas: [docs/ml_canvas.md](./docs/ml_canvas.md#5-métricas-e-avaliação)<br>Baseline de regressão logística: [notebooks/logistic_regression.ipynb](./notebooks/logistic_regression.ipynb)                          |
| Etapa 2 | Random Forest (ensemble): [notebooks/random_forest.ipynb](./notebooks/random_forest.ipynb)<br>MLPClassifier: [notebooks/mlp.ipynb](./notebooks/mlp.ipynb)<br>Experimentos: [mlflow.db](./mlflow.db)<br>Modelo final treinado: [models/model.pkl](./models/model.pkl)<br>Comparação entre modelos: [docs/model_comparison.md](./docs/model_comparison.md) |
| Etapa 3 | Criação e refatoração da API em FastAPI: [src/telecomchurnclassification/](./src/telecomchurnclassification/)<br>Testes Pytest: [tests/](./tests/)                                                                                                                                                                                                       |
| Etapa 4 | Finalização do README: [este arquivo](./README.md)<br>Model Card: [docs/model_card.md](./docs/model_card.md)<br>Gravação do vídeo: _pendente_                                                                                                                                                                                                            |

## O que foi realizado

- [x] Repositório no GitHub
- [x] Construção da estrutura de pastas
- [x] Uso do `pyproject.toml` e `.gitignore`
- Etapa 1:
    - [x] Preencher ML Canvas
    - [x] EDA
    - [x] Definição das métricas
    - [x] Treinamento do modelo de regressão logística (Scikit-Learn)
- Etapa 2:
    - [x] Treinamento do modelo de árvore de decisão ou ensembles
    - [x] Treinamento do modelo de MLPClassifier
    - [x] Aplicação de validação cruzada
    - [x] Registro dos resultados (MLflow)
    - [x] Comparação do desempenho dos modelos
- Etapa 3:
    - [x] Refatoração para a pasta `/src`
    - [x] Construção da API
    - [x] Criação de testes unitários
- Etapa 4:
    - [x] Criação do Model Card
    - [x] Finalização do `README.md`
- [ ] Gravação do vídeo (método STAR)
- Opcionais:
    - [x] Criação do Dockerfile e .dockerignore
    - [x] Predição em lote (`POST /predict/batch`)
    - [x] GitHub Actions (`ruff` + `pytest` + build Docker)
    - [x] Explicabilidade com SHAP (notebook/API)

## Dataset

Para esse projeto foi utilizado o dataset [Telco Customer Churn da IBM](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset) nas etapas de pré-processamento, treinamento e avaliação dos modelos testados.

- Arquivos originais em [data/](./data/): [Telco_customer_churn.xlsx](./data/Telco_customer_churn.xlsx) e [Telco_customer_churn.csv](./data/Telco_customer_churn.csv) (`7.043` linhas × `33` colunas).
- Arquivo tratado após a EDA: [Telco_customer_churn_eda.csv](./data/Telco_customer_churn_eda.csv) (`7.043` linhas × `24` colunas: `23` features + variável alvo `Target`).
- Distribuição das classes: desbalanceada — `5.174` registros de retenção (`73,46%`, classe `0`) e `1.869` registros de churn (`26,54%`, classe `1`).
- Divisão estratificada dos dados: `80%` treino (`5.634` amostras) e `20%` teste hold-out (`1.409` amostras, sendo `1.035` retenções e `374` churns).

## Tecnologias usadas

- [Python 3.13+](https://www.python.org/)
- [uv 0.13.1](https://github.com/astral-sh/uv)
- [Jupyter Notebook](https://jupyter.org/)
- [Scikit-Learn](https://scikit-learn.org/stable/)
- [Pandas](https://pandas.pydata.org/)
- [MLflow](https://mlflow.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Pydantic](https://docs.pydantic.dev/)
- [SHAP](https://shap.readthedocs.io/)
- [Matplotlib](https://matplotlib.org/)
- [Uvicorn](https://www.uvicorn.org/)
- [Pytest](https://pytest.org/en/stable/)
- [Ruff](https://docs.astral.sh/ruff/)
- [Taskipy](https://github.com/taskipy/taskipy)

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
│       ├── services/
│       │   ├── explain_service.py           # Explicabilidade local com SHAP e geração de gráfico PNG
│       │   └── prediction_service.py        # Carregamento do modelo e predição
│       ├── __init__.py                      # Inicialização do pacote
│       ├── main.py                          # App FastAPI, lifespan e /healthy
│       ├── routes.py                        # Rotas da API (/predict, /predict/batch e /predict/explain)
│       ├── schemas.py                       # Schemas Pydantic de entrada e saída
│       └── variables.py                     # Constantes e caminho do modelo
├── tests/
│   ├── conftest.py                          # Fixtures do Pytest (TestClient)
│   ├── test_prediction.py                   # Testes do endpoint /predict
│   └── test_prediction_service.py           # Testes do serviço de predição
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

A API também disponibiliza documentação interativa em `GET /docs` (Swagger UI) e `GET /redoc` (ReDoc).

### `GET /healthy`

Verifica se a aplicação está em execução e se o modelo foi carregado em memória.

**Exemplo de resposta (`200 OK`):**

```json
{
    "status": "healthy"
}
```

### `POST /predict`

Recebe os dados do cliente e retorna a classe prevista e a probabilidade associada a essa classe. Os campos de entrada devem ser enviados em `snake_case` (ou utilizando os aliases originais das colunas).

**Exemplo de requisição:**

```json
{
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
    "total_charges": 539.1,
    "is_male": 1
}
```

**Regras de validação dos campos de entrada:**

- **Flags binárias (`0` ou `1`):** `senior_citizen`, `partner`, `dependents`, `phone_service`, `multiple_lines`, `online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies`, `paperless_billing` e `is_male`.
- **Valores numéricos não negativos (`>= 0`):** `tenure_months` (`int`), `monthly_charges` (`float`) e `total_charges` (`float`).
- **`internet_service`:** `"DSL"`, `"Fiber optic"` ou `"No"`.
- **`contract`:** `"Month-to-month"`, `"One year"` ou `"Two year"`.
- **`payment_method`:** `"Bank transfer (automatic)"`, `"Credit card (automatic)"`, `"Electronic check"` ou `"Mailed check"`.

**Campos derivados calculados automaticamente:**

Os atributos abaixo não precisam ser enviados na requisição — eles são gerados internamente pela API via `@computed_field` em [schemas.py](./src/telecomchurnclassification/schemas.py):

| Campo                           | Tipo     | Cálculo                                                                                                |
| ------------------------------- | -------- | ------------------------------------------------------------------------------------------------------ |
| `num_additional_services`       | `int`    | `online_security + online_backup + device_protection + tech_support + streaming_tv + streaming_movies` |
| `historical_avg_monthly_charge` | `float`  | `total_charges / tenure_months` (ou `0.0` quando `tenure_months <= 0`)                                 |
| `monthly_charge_per_service`    | `float`  | `monthly_charges / max(num_additional_services, 1)`                                                    |
| `has_family`                    | `0 \| 1` | `min(partner + dependents, 1)`                                                                         |

**Formato da resposta (`200 OK`):**

| Campo                    | Tipo    | Descrição                                                                  |
| ------------------------ | ------- | -------------------------------------------------------------------------- |
| `prediction_value`       | `int`   | `1` para churn e `0` para não churn                                        |
| `prediction_class`       | `str`   | `"Churn"` ou `"Not Churn"`                                                 |
| `prediction_probability` | `float` | Probabilidade associada à classe predita (arredondada em 4 casas decimais) |

### `POST /predict/batch`

Recebe uma lista de clientes no campo `items` e retorna as predições de churn em lote. Cada item da lista segue o mesmo schema, as mesmas regras de validação e os mesmos campos derivados calculados automaticamente descritos em [`POST /predict`](#post-predict).

**Exemplo de requisição:**

```json
{
    "items": [
        {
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
            "total_charges": 539.1,
            "is_male": 1
        },
        {
            "senior_citizen": 0,
            "partner": 1,
            "dependents": 1,
            "tenure_months": 48,
            "phone_service": 1,
            "multiple_lines": 1,
            "internet_service": "DSL",
            "online_security": 1,
            "online_backup": 1,
            "device_protection": 1,
            "tech_support": 1,
            "streaming_tv": 0,
            "streaming_movies": 0,
            "contract": "Two year",
            "paperless_billing": 0,
            "payment_method": "Credit card (automatic)",
            "monthly_charges": 65.5,
            "total_charges": 3144.0,
            "is_male": 0
        }
    ]
}
```

**Formato da resposta (`200 OK`):**

Retorna uma lista JSON (`list`), em que cada elemento segue o mesmo formato de resposta de `POST /predict` (`prediction_value`, `prediction_class` e `prediction_probability`), preservando a ordem dos itens enviados em `items`.

```json
[
    {
        "prediction_value": 1,
        "prediction_class": "Churn",
        "prediction_probability": 0.7842
    },
    {
        "prediction_value": 0,
        "prediction_class": "Not Churn",
        "prediction_probability": 0.9125
    }
]
```

### `POST /predict/explain`

Recebe os dados de um cliente, calcula os valores SHAP locais para a classe de churn (`1`) e retorna um gráfico de barras horizontais em formato PNG indicando os fatores de maior impacto na predição. O corpo da requisição segue o mesmo schema, as mesmas regras de validação e os mesmos campos derivados calculados automaticamente descritos em [`POST /predict`](#post-predict).

**Parâmetros de consulta (*query params*):**

| Parâmetro     | Tipo  | Obrigatório | Padrão | Validação | Descrição                                                                                                                                     |
| ------------- | ----- | ----------- | ------ | --------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_display` | `int` | Não         | `15`   | `> 0`     | Quantidade máxima de features mais impactantes exibidas no gráfico. Caso existam mais features, o restante é agrupado em `"Outras N features"`. |

**Exemplo de requisição:**

```bash
curl -X POST "http://localhost:8000/predict/explain?max_display=10" \
    -H "Content-Type: application/json" \
    -d '{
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
        "total_charges": 539.1,
        "is_male": 1
    }' \
    --output explain.png
```

**Formato da resposta (`200 OK`):**

- **`Content-Type`:** `image/png`
- **Corpo:** imagem PNG (`180 DPI`) contendo:
    - Título (`"Fatores de Impacto na Predição (SHAP)"`), valor base e probabilidade final;
    - Barras horizontais ordenadas pelo impacto absoluto, destacando contribuições positivas (`#16A34A`, verde) e negativas (`#DC2626`, vermelho) com o respectivo valor da feature e contribuição SHAP;
    - Agrupamento automático das features excedentes em `"Outras N features"` quando o total de features transformadas ultrapassar `max_display`.

## Documentação

- [ML Canvas](./docs/ml_canvas.md): contexto de negócio, definição da tarefa de ML, métricas, riscos e premissas.
- [Comparativo de Modelos](./docs/model_comparison.md): metodologia de avaliação, hiperparâmetros, comparação entre modelos e justificativa da escolha do campeão.
- [Model Card](./docs/model_card.md): detalhes técnicos do modelo campeão, métricas por subgrupo, benchmark de inferência, limitações e considerações éticas.
- [Experimentos MLflow](./mlflow.db): banco SQLite com parâmetros, métricas e artefatos das execuções.

## Resultados

Avaliação no conjunto de teste hold-out (`1.409` amostras, sendo `374` casos reais de churn e `1.035` de retenção), com limiar padrão `0.50`:

| Modelo                                |   Accuracy   | Recall (Churn) | Precision (Churn) |   F1-Score   |    PR-AUC    | Falsos Negativos | Falsos Positivos |
| :------------------------------------ | :----------: | :------------: | :---------------: | :----------: | :----------: | :--------------: | :--------------: |
| **Random Forest** _(campeão)_         |   `0.7615`   |    `0.7914`    |     `0.5343`      | **`0.6379`** | **`0.6600`** |       `78`       |      `258`       |
| **MLPClassifier** _(limiar `0.2980`)_ | **`0.7672`** |    `0.7674`    |   **`0.5436`**    |   `0.6364`   |   `0.6531`   |       `87`       |    **`241`**     |
| **Regressão Logística** _(baseline)_  |   `0.7445`   |  **`0.7968`**  |     `0.5120`      |   `0.6234`   |   `0.6473`   |     **`76`**     |      `284`       |

- **Modelo campeão:** **Random Forest** (`models/model.pkl`), selecionado pelo melhor equilíbrio geral no conjunto de teste (**F1-Score `0.6379`**, **PR-AUC `0.6600`** e **ROC-AUC `0.8534`**), mantendo alto **Recall (`79,14%`)** com menos falsos positivos que o baseline de Regressão Logística (`258` vs. `284`) e superando o MLPClassifier em **PR-AUC** (`0.6600` vs. `0.6531`) e **Recall** (`79,14%` vs. `76,74%`).
- **Observação:** a meta inicial de F1-Score de `0.95` definida no [ML Canvas](./docs/ml_canvas.md#55-critério-de-sucesso) não foi atingida com os dados disponíveis. Análises detalhadas de trade-offs, subgrupos, limiar de decisão e limitações estão em [docs/model_comparison.md](./docs/model_comparison.md) e [docs/model_card.md](./docs/model_card.md).
