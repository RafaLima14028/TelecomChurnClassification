# Model Card: Previsão de Churn de Clientes

## 1. Detalhes do Modelo

- **Nome do Modelo:** `telecomchurnclassification`
- **Versão da API:** `v1.0.0` (definida em `FastAPI`; pacote em `pyproject.toml`: `0.1.0`)
- **Data de Treinamento:** 25/12/2026
- **Rastreamento MLflow:** Experimento `random_forest` (`id=2`), run `8ac15ea4d5124b348954460e36d2ed10`, modelo `m-76beee04530e425583ad9e2095c25979` ([mlflow.db](../mlflow.db))
- **Autor(es):** Rafael Alves de Lima
- **Tipo / Arquitetura:** Classificação binária supervisionada (`Pipeline` `scikit-learn` com `ColumnTransformer` + `RandomForestClassifier`)
- **Ambiente de Referência:** `Python 3.13.2`, `scikit-learn 1.9.1`, `pandas 3.1.0`, `numpy 2.5.4`, `FastAPI >=0.162.2`
- **Artefato:** Modelo `m-76beee04530e425583ad9e2095c25979` no MLflow (`1.013.304 bytes` / `0,97 MB`, formato `pickle`), para exportação em [models/model.pkl](../models/model.pkl) *(nota: o arquivo local `models/model.pkl` ainda mantém a versão anterior de `09/12/2026` até nova exportação via `notebooks/download_champion_model.ipynb`)*.

---

## 2. Uso Pretendido (_Intended Use_)

- **Objetivo Principal:** Estimar a probabilidade e a classe de cancelamento (_churn_) de clientes de telecomunicações com base em dados contratuais, de serviços e de cobrança, permitindo que as equipes priorizem ações preventivas de retenção.
- **Usuários-alvo e Stakeholders:** Times de CRM, Marketing, Retenção / Customer Success, Diretoria e Área Financeira (detalhado em [ml_canvas.md](./ml_canvas.md)).
- **Usos Fora de Escopo (_Out-of-Scope_):**
    - Decisões automatizadas punitivas ou bloqueio/cancelamento de serviço sem revisão humana.
    - Estimativa causal (_uplift_) de qual oferta de retenção converte melhor — o modelo estima risco de churn, não efeito do tratamento.
    - Implantação produtiva direta sem validação em dados reais recentes, controles de LGPD e substituição do formato `pickle` por serialização segura (ex.: `skops`).

---

## 3. Dados de Treino e Avaliação

- **Dataset de Origem:** [Telco Customer Churn (IBM / Kaggle)](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset) — bruto em [Telco_customer_churn.csv](../data/Telco_customer_churn.csv) (`7.043` linhas × `33` colunas) e tratado na EDA ([eda.ipynb](../notebooks/eda.ipynb)) em [Telco_customer_churn_eda.csv](../data/Telco_customer_churn_eda.csv) (`7.043` linhas × `24` colunas: 23 features + `Target`).
- **Divisão dos Dados:** Separação estratificada (`train_test_split`, `test_size=0.2`, `stratify=y`, `random_state=42`):
    - **Treino:** `5.634` amostras (`4.139` retenção / `1.495` churn).
    - **Teste (Hold-out):** `1.409` amostras (`1.035` retenção / `374` churn).
    - **Validação Cruzada (apenas no treino):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Variável Alvo:** `Target` (originada de `Churn Value`; binária: `0` = permaneceu / `Not Churn`, `1` = cancelou / `Churn`).
- **Distribuição de Classes:** Desbalanceada — `5.174` registros classe `0` (`73,46%`) vs. `1.869` registros classe `1` (`26,54%`).
- **Variáveis de Entrada (23 features brutas → 30 colunas após _One-Hot Encoding_):**
    - _Numéricas (6):_ `Tenure Months`, `Monthly Charges`, `Total Charges`, `Num Additional Services`, `Historical AVG Monthly Charge`, `Monthly Charge per Service`.
    - _Binárias `0`/`1` (14):_ `Senior Citizen`, `Partner`, `Dependents`, `Phone Service`, `Multiple Lines`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Paperless Billing`, `Is Male`, `Has Family`.
    - _Categóricas (3 → 10 colunas OHE):_
        - `Internet Service`: `DSL`, `Fiber optic`, `No`.
        - `Contract`: `Month-to-month`, `One year`, `Two year`.
        - `Payment Method`: `Bank transfer (automatic)`, `Credit card (automatic)`, `Electronic check`, `Mailed check`.
- **Limpeza e Engenharia de Atributos (EDA):**
    - Imputação dos `11` valores ausentes de `Total Charges` pela média da coluna.
    - Conversão de flags (`Yes`/`No`/`No internet service`/`No phone service`) para `1`/`0` e `Gender` para `Is Male`.
    - Remoção de colunas com _data leakage_ (`Churn Score`, `CLTV`, `Churn Reason`), alvo duplicado (`Churn Label`) e colunas identificadoras/geográficas (`CustomerID`, `Count`, `Country`, `City`, `State`, `Zip Code`, `Lat Long`, `Latitude`, `Longitude`).
    - Criação de 4 features derivadas:
        - `Num Additional Services`: soma dos 6 serviços adicionais contratados.
        - `Historical AVG Monthly Charge`: `Total Charges / Tenure Months` (substituindo `0` por `NaN` e preenchendo com `0`).
        - `Monthly Charge per Service`: `Monthly Charges / max(Num Additional Services, 1)`.
        - `Has Family`: `1` se `Partner == 1` ou `Dependents == 1`, senão `0`.
- **Pré-processamento no `Pipeline`:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` nas 3 colunas categóricas e `remainder="passthrough"` nas demais (sem `StandardScaler`, pois modelos baseados em árvores são invariantes à escala). O desbalanceamento é compensado com `class_weight="balanced"`.

---

## 4. Arquitetura e Hiperparâmetros

- **Pipeline Final (MLflow `m-76beee04530e425583ad9e2095c25979`):**
    1. `preprocessor`: `ColumnTransformer(transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Internet Service", "Contract", "Payment Method"])], remainder="passthrough")`
    2. `model`: `RandomForestClassifier(bootstrap=True, class_weight="balanced", max_depth=10, min_samples_leaf=5, min_samples_split=100, n_estimators=100, n_jobs=-1, random_state=42)`
- **Estrutura da Floresta Treinada:** `100` árvores, profundidade mín/média/máx de `9` / `10,0` / `10`, e número de folhas mín/média/máx de `48` / `58,6` / `70`.
- **Seleção de Hiperparâmetros:** `GridSearchCV` com `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring="f1"` e `refit=True` ([random_forest.ipynb](../notebooks/random_forest.ipynb)), atingindo **F1-Score médio em CV de `0,6495`** (`0.649483`).
- **Melhores Hiperparâmetros do Modelo Campeão:**
    ```json
    {
        "model__n_estimators": 100,
        "model__bootstrap": true,
        "model__max_depth": 10,
        "model__min_samples_leaf": 5,
        "model__min_samples_split": 100,
        "model__class_weight": "balanced",
        "model__criterion": "gini",
        "model__max_features": "sqrt",
        "model__n_jobs": -1,
        "model__random_state": 42
    }
    ```
- **Top 10 Features por Importância (Gini):**

| Feature (pós-transformação)                | Importância |
| ------------------------------------------ | :---------: |
| `cat__Contract_Month-to-month`             |  `0.1886`   |
| `remainder__Monthly Charge per Service`    |  `0.1288`   |
| `remainder__Tenure Months`                 |  `0.1225`   |
| `cat__Contract_Two year`                   |  `0.0792`   |
| `remainder__Dependents`                    |  `0.0749`   |
| `remainder__Total Charges`                 |  `0.0617`   |
| `cat__Internet Service_Fiber optic`        |  `0.0572`   |
| `remainder__Monthly Charges`               |  `0.0558`   |
| `cat__Payment Method_Electronic check`     |  `0.0515`   |
| `remainder__Historical AVG Monthly Charge` |  `0.0435`   |

- **Limiar de Decisão (_Threshold_):** `0.50` (padrão de `model.predict()`). Análise de sensibilidade no conjunto de teste:

|      Threshold       |   Accuracy   |  Precision   |    Recall    |   F1-Score   |
| :------------------: | :----------: | :----------: | :----------: | :----------: |
|        `0.30`        |   `0.6586`   |   `0.4335`   |   `0.9332`   |   `0.5920`   |
|        `0.35`        |   `0.6941`   |   `0.4614`   |   `0.9118`   |   `0.6128`   |
|        `0.40`        |   `0.7211`   |   `0.4857`   |   `0.8636`   |   `0.6218`   |
|        `0.45`        |   `0.7388`   |   `0.5049`   |   `0.8316`   |   `0.6283`   |
| **`0.50`** _(atual)_ | **`0.7615`** | **`0.5343`** | **`0.7914`** | **`0.6379`** |
|        `0.55`        |   `0.7743`   |   `0.5558`   |   `0.7460`   |   `0.6370`   |
|        `0.60`        |   `0.7835`   |   `0.5779`   |   `0.6845`   |   `0.6267`   |
|        `0.65`        |   `0.7956`   |   `0.6156`   |   `0.6123`   |   `0.6139`   |
|        `0.70`        |   `0.8041`   |   `0.6561`   |   `0.5508`   |   `0.5988`   |

---

## 5. Desempenho e Métricas (Qualidade Preditiva)

> **Nota:** Como o dataset é desbalanceado (`26,54%` de churn), **F1-Score**, **Recall** e **PR-AUC** são priorizados frente à acurácia. Comparativo completo entre Regressão Logística, Random Forest e MLPClassifier disponível em [model_comparison.md](./model_comparison.md).

### Métricas Globais (Conjunto de Teste: `n = 1.409`, `374` churns / `1.035` retenções)

| Métrica                               |  Valor   | Observação                                                               |
| ------------------------------------- | :------: | ------------------------------------------------------------------------ |
| **ROC-AUC**                           | `0.8534` | Capacidade geral de ordenação das classes                                |
| **PR-AUC** (`auc(recall, precision)`) | `0.6600` | Foco na classe minoritária (`Target = 1`); _Average Precision_: `0.6607` |
| **Precision**                         | `0.5343` | Dos `554` previstos como churn, `296` realmente cancelaram               |
| **Recall**                            | `0.7914` | Dos `374` churns reais, o modelo capturou `296` (`78` falsos negativos)  |
| **F1-Score**                          | `0.6379` | Superior ao MLPClassifier (`0.6364`) e à Regressão Logística (`0.6234`)  |
| **Acurácia**                          | `0.7615` | Referência geral (`1.073` acertos em `1.409` amostras)                   |
| **Log Loss**                          | `0.4736` | Qualidade probabilística das predições                                   |
| **Brier Score**                       | `0.1580` | Erro quadrático médio das probabilidades estimadas                       |

- **Matriz de Confusão (Teste, limiar `0.50`):** VN = `777`, FP = `258`, FN = `78`, VP = `296`.
- **Aderência à Meta Inicial:** O [ml_canvas.md](./ml_canvas.md) estabeleceu como critério de sucesso um F1-Score de `0,95`, meta **não atingida** pelo modelo atual (`0,6379`) e que deve ser recalibrada junto aos stakeholders considerando os dados disponíveis e o retorno financeiro real.

### Desempenho por Subgrupos (Análise de Fatias no Teste)

| Subgrupo                                       | Volume (n) | Churn Real (n / %) |  Recall  | Precision | F1-Score | ROC-AUC  |
| ---------------------------------------------- | :--------: | :----------------: | :------: | :-------: | :------: | :------: |
| Contrato `Month-to-month`                      |   `773`    |  `329` (`42,6%`)   | `0.8845` | `0.5369`  | `0.6682` | `0.7564` |
| Contrato `One year` / `Two year`               |   `636`    |   `45` (`7,1%`)    | `0.1111` | `0.4167`  | `0.1754` | `0.8540` |
| Contrato `One year`                            |   `300`    |   `36` (`12,0%`)   | `0.1389` | `0.4167`  | `0.2083` | `0.8045` |
| Contrato `Two year`                            |   `336`    |    `9` (`2,7%`)    | `0.0000` | `0.0000`  | `0.0000` | `0.8281` |
| Clientes novos (`Tenure Months <= 6`)          |   `311`    |  `173` (`55,6%`)   | `0.9364` | `0.6353`  | `0.7570` | `0.7579` |
| Clientes intermediários (`Tenure Months 7–23`) |   `323`    |   `96` (`29,7%`)   | `0.8125` | `0.4815`  | `0.6047` | `0.7844` |
| Clientes antigos (`Tenure Months >= 24`)       |   `775`    |  `105` (`13,5%`)   | `0.5333` | `0.4088`  | `0.4628` | `0.8501` |
| Idosos (`Senior Citizen == 1`)                 |   `222`    |   `98` (`44,1%`)   | `0.8980` | `0.6241`  | `0.7364` | `0.7813` |
| Não idosos (`Senior Citizen == 0`)             |   `1187`   |  `276` (`23,3%`)   | `0.7536` | `0.5036`  | `0.6038` | `0.8572` |
| `Is Male == 1`                                 |   `722`    |  `181` (`25,1%`)   | `0.8177` | `0.5139`  | `0.6311` | `0.8559` |
| `Is Male == 0`                                 |   `687`    |  `193` (`28,1%`)   | `0.7668` | `0.5564`  | `0.6449` | `0.8516` |
| Internet `Fiber optic`                         |   `613`    |  `252` (`41,1%`)   | `0.8810` | `0.5550`  | `0.6810` | `0.7957` |
| Internet `DSL`                                 |   `484`    |   `97` (`20,0%`)   | `0.6495` | `0.5081`  | `0.5701` | `0.8372` |
| Internet `No`                                  |   `312`    |   `25` (`8,0%`)    | `0.4400` | `0.3667`  | `0.4000` | `0.8877` |
| Pagamento `Electronic check`                   |   `474`    |  `206` (`43,5%`)   | `0.8883` | `0.5666`  | `0.6919` | `0.7860` |
| Outros meios de pagamento                      |   `935`    |  `168` (`18,0%`)   | `0.6726` | `0.4892`  | `0.5664` | `0.8621` |

---

## 6. Desempenho Computacional (Velocidade de Predição em CPU)

> **Nota:** Os tempos de inferência abaixo foram medidos sobre o artefato anterior `models/model.pkl` (`500` árvores, `3,61 MB`, `n_jobs=-1`). O novo modelo campeão no MLflow (`m-76beee04530e425583ad9e2095c25979`) possui `100` árvores (`0,97 MB`) e ainda não foi re-executado neste benchmark após exportação.

### Ambiente de Benchmark

- **CPU:** `Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz` (`8` threads lógicos)
- **Sistema Operacional:** Windows 11 (`64-bit`)
- **Stack:** `Python 3.13.2`, `scikit-learn 1.9.1`, `pandas 3.1.0`, `numpy 2.5.4`
- **Tamanho do Artefato (`models/model.pkl`):** `3,61 MB`
- **Tempo de Carregamento (`pickle.load`, 5 execuções):** média `76,55 ms` (mín `18,43 ms` / máx `300,49 ms`)

### Latência e _Throughput_ com o Modelo Atual (`n_jobs=-1`)

As medições abaixo foram realizadas após _warm-up_ do pipeline em CPU:

| Cenário                                                                         | Execuções | Média (ms) | p50 (ms) | p95 (ms) | p99 (ms) |   Mín / Máx (ms)    |      Throughput      |
| ------------------------------------------------------------------------------- | :-------: | :--------: | :------: | :------: | :------: | :-----------------: | :------------------: |
| `batch=1`: `predict()` + `predict_proba()` _(atual em `prediction_service.py`)_ |   `100`   |  `207,40`  | `179,65` | `327,47` | `439,06` | `151,78` / `474,55` |   `4,8 amostras/s`   |
| `batch=1`: somente `predict_proba()`                                            |   `100`   |  `103,26`  | `90,34`  | `161,06` | `202,32` | `74,05` / `263,88`  |   `9,7 amostras/s`   |
| `batch=1`: Pydantic + `to_dataframe()` + `predict()` + `predict_proba()`        |   `100`   |  `214,62`  | `184,58` | `310,50` | `489,85` | `154,27` / `682,13` |   `4,7 amostras/s`   |
| `POST /predict` via FastAPI `TestClient`                                        |   `50`    |  `173,42`  | `171,86` | `185,24` | `216,40` | `156,68` / `235,69` |     `5,8 req/s`      |
| `batch=10`: `predict()` + `predict_proba()`                                     |   `50`    |  `188,82`  | `181,69` | `243,19` | `269,10` | `169,31` / `285,41` |  `53,0 amostras/s`   |
| `batch=100`: `predict()` + `predict_proba()`                                    |   `50`    |  `179,10`  | `177,56` | `193,02` | `207,38` | `166,75` / `216,37` |  `558,3 amostras/s`  |
| `batch=500`: `predict()` + `predict_proba()`                                    |   `20`    |  `250,07`  | `244,99` | `275,59` | `277,09` | `232,15` / `277,46` | `1.999,5 amostras/s` |
| `batch=1.000`: `predict()` + `predict_proba()`                                  |   `20`    |  `260,89`  | `257,13` | `289,71` | `291,24` | `237,96` / `291,62` | `3.833,0 amostras/s` |
| `batch=1.409` (teste completo): `predict()` + `predict_proba()`                 |   `20`    |  `254,12`  | `251,32` | `267,49` | `298,55` | `241,17` / `306,32` | `5.544,7 amostras/s` |

### Diagnóstico de Gargalos e Oportunidades de Otimização (Medido em Memória)

Para inferência em CPU com 500 árvores relativamente rasas (profundidade média `9,5`), **o custo dominante não é a árvore em si, mas o overhead de paralelismo (`n_jobs=-1`) do `joblib` e a dupla chamada ao modelo**:

| Cenário Comparativo (`n_jobs=-1` vs. `n_jobs=1`) |    `n_jobs=-1` (atual)    | `n_jobs=1` (single-thread) |         Ganho         |
| ------------------------------------------------ | :-----------------------: | :------------------------: | :-------------------: |
| `batch=1`: `predict()` + `predict_proba()`       |   `207,40 ms` (`4,8/s`)   |   `74,43 ms` (`13,4/s`)    | **~2,8× mais rápido** |
| `batch=1`: somente `predict_proba()`             |   `103,26 ms` (`9,7/s`)   |   `37,11 ms` (`26,9/s`)    | **~2,8× mais rápido** |
| `batch=100`: `predict()` + `predict_proba()`     |  `179,10 ms` (`558,3/s`)  |  `82,07 ms` (`1.218,5/s`)  | **~2,2× mais rápido** |
| `batch=1.409`: `predict()` + `predict_proba()`   | `254,12 ms` (`5.544,7/s`) | `166,51 ms` (`8.462,0/s`)  | **~1,5× mais rápido** |

1. **Eliminar a dupla execução da floresta:** Em [prediction_service.py](../src/telecomchurnclassification/prediction_service.py), `predict()` e `predict_proba()` são chamados em sequência, avaliando as 500 árvores **duas vezes por requisição**. Substituir por uma única chamada a `predict_proba()` e derivar a classe por `proba >= threshold` reduz a latência pela metade imediatamente.
2. **Alterar `n_jobs=1` para inferência:** Combinando _single-thread_ + chamada única a `predict_proba()`, o tempo médio em `batch=1` cai de **`207,40 ms` para `37,11 ms` (~5,6× mais rápido, ~26,9 req/s por worker em CPU)**, além de reduzir variância (`std` caiu de `57,52 ms` para `1,37 ms`!) e evitar contenção de threads em servidores FastAPI com múltiplos workers.
3. **Execução em lote:** Mesmo com o modelo atual, processar `1.409` clientes de uma vez leva apenas `~254 ms` (`~167 ms` com `n_jobs=1`), atendendo com folga o cenário semanal em lote descrito no ML Canvas.

---

## 7. Limitações Conhecidas

- **Baixa sensibilidade em segmentos de menor taxa base:** Contratos `One year` (recall `13,89%`), `Two year` (recall `0,00%`) e clientes sem internet (recall `44,00%`) ficam sub-detectados com o limiar global `0,50`.
- **Imputação pré-split na EDA:** Os `11` valores nulos de `Total Charges` foram preenchidos com a média global em [eda.ipynb](../notebooks/eda.ipynb) antes do `train_test_split`, gerando um leve risco de vazamento estatístico (o ideal é mover a imputação para dentro do `Pipeline`).
- **Validação de categorias na API:** Em [schemas.py](../src/telecomchurnclassification/schemas.py), `internet_service`, `contract` e `payment_method` estão tipados como `str` genérico (não `Literal`). Categorias inéditas ou com erro de digitação não são rejeitadas com HTTP `422` — são silenciosamente zeradas pelo `OneHotEncoder(handle_unknown="ignore")`.
- **Features derivadas fornecidas pelo cliente:** `num_additional_services`, `historical_avg_monthly_charge`, `monthly_charge_per_service` e `has_family` são recebidas diretamente no payload em vez de calculadas no servidor, permitindo divergências entre o envio e a definição da EDA.
- **Latência unitária acima do ideal em CPU:** O combo `n_jobs=-1` + dupla chamada `predict()`/`predict_proba()` gera `~173–215 ms` por requisição individual (facilmente otimizável para `~37 ms`, conforme Seção 6).
- **Dados estáticos e ausência de variáveis externas:** O modelo não captura quedas de rede regionais, ofertas da concorrência ou histórico de atendimento/suporte.
- **Inconsistências menores no repositório:** A rota de saúde implementada em [main.py](../src/telecomchurnclassification/main.py) é `GET /healthy`, enquanto [README.md](../README.md) e [Dockerfile](../Dockerfile) referenciam `/health`; além disso, [pyproject.toml](../pyproject.toml) exige `>=3.13` enquanto o `Dockerfile` utiliza `python:3.12-slim-bookworm`.

---

## 8. Possíveis Vieses e Considerações Éticas

- **Viés de seleção e histórico:** Os dados refletem clientes e políticas de retenção passadas no estado da Califórnia. Outros estados ou países podem ter padrões diferentes.
- **Atributos sensíveis:** No conjunto de teste, clientes com `Senior Citizen == 1` apresentam _recall_ maior (`89,80%` vs. `75,36%` para `0`) e _precision_ maior (`62,41%` vs. `50,36%`), acompanhando uma taxa real de churn quase duas vezes maior (`44,1%` vs. `23,3%`). Entre `Is Male == 1` e `0`, os resultados são próximos (recall `81,77%` vs. `76,68%`).
- **LGPD / Privacidade:** Embora colunas identificadoras (`CustomerID`, `Zip Code`, `Latitude`, `Longitude`, etc.) tenham sido removidas do treino, a operação real requer anonimização, controle de acesso e rastreamento de consentimento.
