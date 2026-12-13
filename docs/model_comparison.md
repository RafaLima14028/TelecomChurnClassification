# Comparativo de Modelos e Seleção do Modelo Campeão

Este documento registra os resultados dos experimentos realizados nas **Etapas 1 e 2** para o pipeline preditivo de Churn, comparando três abordagens distintas registradas nos notebooks da pasta `notebooks/` e rastreadas via **MLflow** (`mlflow.db`).

---

## 1. Metodologia de Avaliação

* **Divisão dos Dados (Hold-out):** Separação estratificada (`train_test_split`, `test_size=0.2`, `stratify=y`, `random_state=42`) sobre o dataset tratado na EDA (`data/Telco_customer_churn_eda.csv`), isolando **20%** dos dados (1.409 amostras, sendo 374 casos reais de Churn e 1.035 de Retenção) exclusivamente para avaliação final.
* **Estratégia de Validação e Otimização:** `GridSearchCV` aplicado exclusivamente no conjunto de treino para evitar *data leakage*, com `scoring="f1"` e `refit=True`. No **Random Forest** e no **MLPClassifier**, foi utilizada Validação Cruzada Estratificada explícita (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`). Já no último treinamento do **Baseline (Regressão Logística)** (`logistic_regression_baseline - Without CV` no MLflow), não foi configurado `StratifiedKFold` explícito via parâmetro `cv` (utilizando apenas o comportamento padrão interno do `GridSearchCV`, sem embaralhamento controlado por `random_state=42`).
* **Pré-processamento (encapsulado em `Pipeline` + `ColumnTransformer`):**
  * Valores ausentes e engenharia de atributos (`Num Additional Services`, `Historical AVG Monthly Charge`, `Monthly Charge per Service`, `Has Family`) tratados previamente na etapa de EDA (`notebooks/eda.ipynb`).
  * `StandardScaler` aplicado às 6 variáveis numéricas (`Tenure Months`, `Monthly Charges`, `Total Charges`, `Num Additional Services`, `Historical AVG Monthly Charge`, `Monthly Charge per Service`).
  * `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` aplicado às 3 variáveis categóricas (`Internet Service`, `Contract`, `Payment Method`), com `remainder="passthrough"` para as demais colunas binárias.
  * Na **Regressão Logística**, o `Pipeline` inclui ainda seleção de atributos com `SelectKBest(score_func=f_classif)`.
    * *Por que apenas na Regressão Logística?* Por ser um modelo linear, a Regressão Logística é mais sensível a ruído e colinearidade, e o teste ANOVA F-value (`f_classif`) avalia justamente a relação linear univariada com o `Target` (testando $k \in \{5, 10, 15, 20, 24\}$ no `GridSearchCV` para reduzir dimensionalidade sem perder sinal). Já o **Random Forest** realiza seleção implícita de atributos nas divisões das árvores e o **MLPClassifier** aprende interações não lineares nas camadas ocultas (controlando complexidade com regularização `alpha` e `early_stopping`); aplicar um filtro linear univariado antes desses dois modelos poderia descartar variáveis úteis apenas em combinações não lineares.
* **Métrica Principal de Negócio/Técnica:** **F1-Score** (usado na seleção da busca em grade) e **Recall** (classe positiva: Churn), apoiados por **PR-AUC** (Precision-Recall AUC), **Precision** e **Accuracy**. *Justificativa: Em telecomunicações (~26,5% de churn no dataset), as classes são desbalanceadas; por isso a **PR-AUC** é mais informativa que a AUC-ROC, e o custo de perder um cliente sem agir (Falso Negativo) é superior ao custo de oferecer uma ação de retenção a um cliente que não cancelaria (Falso Positivo).*

---

## 2. Tabela Comparativa de Performance (Validação Cruzada e Treino)

Os notebooks registraram no MLflow o melhor **F1-Score médio** obtido no `GridSearchCV` (`best_cv_f1_score`) e o tempo total de execução da busca em grade + registro do experimento:

| Modelo | Tipo | Melhor F1-Score (`GridSearchCV`) | Tempo Total do Experimento (`GridSearchCV` + MLflow) |
| :--- | :--- | :---: | :---: |
| **Regressão Logística** *(Baseline - sem `cv` explícito)* | Linear | **`0.6474`** | `428.91s` (~7m 09s) |
| **Random Forest** | Ensemble (Árvores) | `0.6464` | `4684.90s` (~78m 05s) |
| **MLPClassifier** | Rede Neural | `0.6337` | `1003.12s` (~16m 43s) |

### Melhores Hiperparâmetros Encontrados

| Modelo | Notebook | Parâmetro | Valor |
| :--- | :--- | :--- | :--- |
| **Regressão Logística** | `notebooks/logistic_regression.ipynb` | `selector__k` | `24` |
| | | `model__C` | `10` |
| | | `model__class_weight` | `'balanced'` |
| | | `model__max_iter` | `20` |
| | | `model__solver` | `'saga'` |
| **Random Forest** | `notebooks/random_forest.ipynb` | `n_estimators` | `500` |
| | | `max_depth` | `None` |
| | | `min_samples_leaf` | `50` |
| | | `min_samples_split` | `10` |
| | | `bootstrap` | `True` |
| | | `class_weight` *(fixo)* | `'balanced'` |
| **MLPClassifier** | `notebooks/mlp.ipynb` | `hidden_layer_sizes` | `(32, 16)` |
| | | `activation` | `'tanh'` |
| | | `solver` | `'adam'` |
| | | `alpha` | `0.0001` |
| | | `learning_rate_init` | `0.01` |
| | | `batch_size` | `64` |
| | | `early_stopping` | `True` |
| | | `n_iter_no_change` | `15` |
| | | `max_iter` | `500` |
| | | `shuffle` | `True` |

---

## 3. Avaliação no Conjunto de Teste (Hold-out)

Após o `refit` com os melhores hiperparâmetros em todo o conjunto de treino, os modelos foram avaliados no conjunto de teste inédito (20% dos dados - 1.409 amostras, 374 casos de Churn), ordenados abaixo de forma decrescente por **F1-Score** e **PR-AUC**:

| Modelo | Accuracy | Recall (Churn) | Precision (Churn) | F1-Score | PR-AUC | Falsos Negativos (Clientes perdidos) | Falsos Positivos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.7573` (75,73%) | `0.7914` (79,14%) | `0.5286` (52,86%) | **`0.6338`** | **`0.6559`** | `78` *(296 VP / 771 VN)* | `264` |
| **Regressão Logística** *(Baseline)* | `0.7480` (74,80%) | **`0.7968`** (79,68%) | `0.5165` (51,65%) | `0.6267` | `0.6537` | **`76`** *(298 VP / 756 VN)* | `279` |
| **MLPClassifier** | **`0.7991`** (79,91%) | `0.5615` (56,15%) | **`0.6383`** (63,83%) | `0.5974` | `0.6428` | `164` *(210 VP / 916 VN)* | **`119`** |

---

## 4. Análise de Trade-offs para Produção

Em um ambiente produtivo (servido via FastAPI), a escolha do modelo considera métricas estatísticas, custo de erro e características operacionais:

1. **Regressão Logística (Baseline):**
   * **Prós:** Leve, inferência muito rápida, alta interpretabilidade (pesos das features explicam diretamente o churn) e obteve o maior **Recall** no teste (`79,68%`, apenas 76 falsos negativos) graças ao `class_weight='balanced'`.
   * **Contras:** Menor precisão (`51,65%`, 279 falsos positivos), não captura relações não lineares complexas e a melhor combinação do grid apresentou `ConvergenceWarning` com `max_iter=20` no solver `saga`.
2. **Random Forest:**
   * **Prós:** Captura não linearidades e interações entre variáveis, fornece *Feature Importance* nativa, apresentou o melhor equilíbrio geral no teste (**F1-Score `0.6338`** e **PR-AUC `0.6559`**) com baixa queda entre CV (`0.6464`) e teste (`0.6338`), reduzindo os falsos positivos em relação ao baseline (de 279 para 264) mantendo **Recall** alto (`79,14%`).
   * **Contras:** Busca em grade custosa (~78 min no experimento) e artefato serializado com 500 árvores tende a ocupar mais memória em disco/RAM do que o modelo linear.
3. **MLPClassifier (Rede Neural):**
   * **Prós:** Maior **Accuracy** (`79,91%`) e maior **Precision** (`63,83%`, apenas 119 falsos positivos), útil caso o orçamento de retenção seja muito restrito.
   * **Contras:** Como o `MLPClassifier` do scikit-learn não possui parâmetro `class_weight`, sem ajuste de limiar (*threshold tuning*) ele teve **Recall** baixo (`56,15%`), deixando passar **164** clientes que cancelaram (mais que o dobro de falsos negativos dos outros dois modelos), além de baixa explicabilidade direta ("caixa-preta").

---

## 5. Decisão: Modelo Campeão

* **Modelo Selecionado:** **Random Forest** (`RandomForestClassifier` com `Pipeline` completo de pré-processamento)
* **Artefato e Rastreamento:** Modelo registrado no **MLflow** (`mlflow.db`, experimento `random_forest` / `notebooks/mlruns/2`), com exportação planejada para `models/churn_model_v1.joblib` para consumo pela API FastAPI.
* **Justificativa da Escolha:** O **Random Forest** alcançou o melhor **F1-Score (`0.6338`)** e a maior **PR-AUC (`0.6559`)** no conjunto de teste inédito, demonstrando boa generalização frente à validação cruzada (`0.6464`). Em relação ao baseline de Regressão Logística, manteve um **Recall** elevado (`79,14%`, 296 de 374 churns detectados, apenas 2 falsos negativos a mais que o baseline) enquanto elevou a **Precision** (`52,86%`) e reduziu os falsos positivos de `279` para `264`, além de superar amplamente o MLPClassifier na detecção de churn (78 vs. 164 falsos negativos) e permitir extração de *Feature Importance* para orientar o time de retenção.
