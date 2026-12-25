# Comparativo de Modelos e Seleção do Modelo Campeão

Este documento registra os resultados dos experimentos realizados nas **Etapas 1 e 2** para o pipeline preditivo de Churn, comparando três abordagens distintas registradas nos notebooks da pasta `notebooks/` e rastreadas via **MLflow** (`mlflow.db`).

---

## 1. Metodologia de Avaliação

* **Divisão dos Dados (Hold-out):** Separação estratificada (`train_test_split`, `test_size=0.2`, `stratify=y`, `random_state=42`) sobre o dataset tratado na EDA (`data/Telco_customer_churn_eda.csv`), isolando **20%** dos dados (1.409 amostras, sendo 374 casos reais de Churn e 1.035 de Retenção) exclusivamente para avaliação final.
* **Estratégia de Validação e Otimização:** `GridSearchCV` aplicado exclusivamente no conjunto de treino para evitar *data leakage*, com `scoring="f1"` e `refit=True`. No **Random Forest** e no **MLPClassifier**, foi utilizada Validação Cruzada Estratificada explícita (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`). No **MLPClassifier**, após o `GridSearchCV`, aplicou-se também ajuste de limiar de decisão (`TunedThresholdClassifierCV`, `scoring="f1"`, `cv=cv`) para compensar o desbalanceamento das classes (já que o `MLPClassifier` não possui `class_weight="balanced"`). Já no **Baseline (Regressão Logística)** (`logistic_regression_baseline`), utilizou-se `cv=None` no `GridSearchCV` (comportamento padrão de 5 partições estratificadas, sem embaralhamento controlado por `random_state=42`).
* **Pré-processamento (encapsulado em `Pipeline` + `ColumnTransformer`):**
  * Valores ausentes e engenharia de atributos (`Num Additional Services`, `Historical AVG Monthly Charge`, `Monthly Charge per Service`, `Has Family`) tratados previamente na etapa de EDA (`notebooks/eda.ipynb`).
  * `StandardScaler` aplicado às 6 variáveis numéricas (`Tenure Months`, `Monthly Charges`, `Total Charges`, `Num Additional Services`, `Historical AVG Monthly Charge`, `Monthly Charge per Service`) na **Regressão Logística** e no **MLPClassifier** (no **Random Forest**, modelos de árvore são invariantes à escala e não utilizam `StandardScaler`).
  * `OneHotEncoder` aplicado às 3 variáveis categóricas (`Internet Service`, `Contract`, `Payment Method`), com `drop="first"` na **Regressão Logística** (para evitar colinearidade perfeita no modelo linear) e `handle_unknown="ignore", sparse_output=False` nos três modelos, mantendo `remainder="passthrough"` para as demais colunas binárias.
* **Métrica Principal de Negócio/Técnica:** **F1-Score** (usado na seleção da busca em grade) e **Recall** (classe positiva: Churn), apoiados por **PR-AUC** (Precision-Recall AUC), **Precision** e **Accuracy**. *Justificativa: Em telecomunicações (~26,5% de churn no dataset), as classes são desbalanceadas; por isso a **PR-AUC** é mais informativa que a AUC-ROC, e o custo de perder um cliente sem agir (Falso Negativo) é superior ao custo de oferecer uma ação de retenção a um cliente que não cancelaria (Falso Positivo).*

---

## 2. Tabela Comparativa de Performance (Validação Cruzada e Treino)

Os notebooks registraram no MLflow o melhor **F1-Score médio** obtido no `GridSearchCV` (`best_cv_f1_score`) e o tempo total de execução da busca em grade + registro do experimento:

| Modelo | Tipo | Melhor F1-Score (`GridSearchCV`) | Tempo Total do Experimento (`GridSearchCV` + MLflow) |
| :--- | :--- | :---: | :---: |
| **Random Forest** | Ensemble (Árvores) | **`0.6495`** | `3984.66s` (~66m 25s) |
| **MLPClassifier** *(com `TunedThresholdClassifierCV`)* | Rede Neural | `0.6487` | `780.37s` (~13m 00s) |
| **Regressão Logística** *(Baseline - `cv=None`)* | Linear | `0.6474` | `150.53s` (~2m 31s) |

### Melhores Hiperparâmetros Encontrados

| Modelo | Notebook | Parâmetro | Valor |
| :--- | :--- | :--- | :--- |
| **Regressão Logística** | `notebooks/logistic_regression.ipynb` | `model__C` | `1.0` |
| | | `model__max_iter` | `1000` |
| | | `model__solver` | `'lbfgs'` |
| | | `class_weight` *(fixo)* | `'balanced'` |
| **Random Forest** | `notebooks/random_forest.ipynb` | `n_estimators` | `100` |
| | | `max_depth` | `10` |
| | | `min_samples_leaf` | `5` |
| | | `min_samples_split` | `100` |
| | | `bootstrap` | `True` |
| | | `class_weight` *(fixo)* | `'balanced'` |
| **MLPClassifier** | `notebooks/mlp.ipynb` | `hidden_layer_sizes` | `(16,)` |
| | | `activation` | `'relu'` |
| | | `solver` | `'adam'` |
| | | `alpha` | `1e-05` |
| | | `learning_rate_init` | `0.003` |
| | | `batch_size` | `64` |
| | | `early_stopping` | `True` |
| | | `n_iter_no_change` | `15` |
| | | `max_iter` | `500` |
| | | `shuffle` | `True` |
| | | `best_threshold` *(`TunedThresholdClassifierCV`)* | `0.2980` |

---

## 3. Avaliação no Conjunto de Teste (Hold-out)

Após o `refit` com os melhores hiperparâmetros em todo o conjunto de treino, os modelos foram avaliados no conjunto de teste inédito (20% dos dados - 1.409 amostras, 374 casos de Churn), ordenados abaixo de forma decrescente por **F1-Score** e **PR-AUC**:

| Modelo | Accuracy | Recall (Churn) | Precision (Churn) | F1-Score | PR-AUC | Falsos Negativos (Clientes perdidos) | Falsos Positivos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.7615` (76,15%) | `0.7914` (79,14%) | `0.5343` (53,43%) | **`0.6379`** | **`0.6600`** | `78` *(296 VP / 777 VN)* | `258` |
| **MLPClassifier** *(limiar `0.2980`)* | **`0.7672`** (76,72%) | `0.7674` (76,74%) | **`0.5436`** (54,36%) | `0.6364` | `0.6531` | `87` *(287 VP / 794 VN)* | **`241`** |
| **Regressão Logística** *(Baseline)* | `0.7445` (74,45%) | **`0.7968`** (79,68%) | `0.5120` (51,20%) | `0.6234` | `0.6473` | **`76`** *(298 VP / 751 VN)* | `284` |

---

## 4. Análise de Trade-offs para Produção

Em um ambiente produtivo (servido via FastAPI), a escolha do modelo considera métricas estatísticas, custo de erro e características operacionais:

1. **Regressão Logística (Baseline):**
   * **Prós:** Leve, inferência muito rápida, alta interpretabilidade (pesos das features explicam diretamente o churn) e obteve o maior **Recall** no teste (`79,68%`, apenas 76 falsos negativos) graças ao `class_weight='balanced'`, convergindo sem *warnings* com `lbfgs` e `max_iter=1000`.
   * **Contras:** Menor precisão (`51,20%`, 284 falsos positivos) e menor capacidade de capturar relações não lineares complexas.
2. **Random Forest:**
   * **Prós:** Captura não linearidades e interações entre variáveis, fornece *Feature Importance* nativa, apresentou o melhor equilíbrio geral no teste (**F1-Score `0.6379`** e **PR-AUC `0.6600`**) com boa generalização frente à validação cruzada (`0.6495`), reduzindo os falsos positivos em relação ao baseline (de 284 para 258) e mantendo **Recall** alto (`79,14%`), com artefato compacto de `100` árvores (`0,97 MB`).
   * **Contras:** Busca em grade custosa (~66 min no experimento).
3. **MLPClassifier (Rede Neural com `TunedThresholdClassifierCV`):**
   * **Prós:** Maior **Accuracy** (`76,72%`) e maior **Precision** (`54,36%`, apenas 241 falsos positivos), alcançando **F1-Score (`0.6364`)** e **Recall (`76,74%`)** muito próximos ao Random Forest após o ajuste de limiar (`0.2980`).
   * **Contras:** Requer etapa adicional de calibração de limiar (`TunedThresholdClassifierCV`), apresentou **PR-AUC (`0.6531`)** e **Recall** ligeiramente inferiores ao Random Forest (87 vs. 78 falsos negativos) e possui baixa explicabilidade direta ("caixa-preta").

---

## 5. Decisão: Modelo Campeão

* **Modelo Selecionado:** **Random Forest** (`RandomForestClassifier` com `Pipeline` completo de pré-processamento)
* **Artefato e Rastreamento:** Modelo registrado no **MLflow** (`mlflow.db`, experimento `random_forest` / `notebooks/mlruns/2`, modelo `m-76beee04530e425583ad9e2095c25979`), para exportação em `models/model.pkl` e consumo pela API FastAPI.
* **Justificativa da Escolha:** O **Random Forest** alcançou o melhor **F1-Score (`0.6379`)** e a maior **PR-AUC (`0.6600`)** no conjunto de teste inédito, demonstrando boa generalização frente à validação cruzada (`0.6495`). Em relação ao baseline de Regressão Logística, manteve um **Recall** elevado (`79,14%`, 296 de 374 churns detectados, apenas 2 falsos negativos a mais que o baseline) enquanto elevou a **Precision** (`53,43%`) e reduziu os falsos positivos de `284` para `258`; frente ao **MLPClassifier**, entregou maior **PR-AUC** (`0.6600` vs. `0.6531`), maior **Recall** (`79,14%` vs. `76,74%`, 9 falsos negativos a menos) e maior interpretabilidade via *Feature Importance* para orientar o time de retenção.
