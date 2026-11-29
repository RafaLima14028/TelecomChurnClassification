# ML Canvas — Churn de Clientes (Telecom)

## 1. Contexto e Valor de Negócio

### 1.1 Problema de negócio

Uma empresa de telecomunicações dos Estados Unidos está enfrentando muitos cancelamentos de serviços (churn) no estado da Califórnia. Isso reduz sua receita e aumenta os gastos com a aquisição de novos clientes. Atualmente, as tentativas de retenção só ocorrem quando o cliente solicita o cancelamento.

### 1.2 Proposta de valor

O retorno sobre o investimento (ROI) do projeto será obtido por meio da redução do churn. Com menos cancelamentos, a empresa poderá aumentar sua receita, pois conquistar novos clientes costuma ser mais caro do que reter os atuais.

### 1.3 Stakeholders e usuários finais

Os stakeholders deste projeto seriam:
- Diretoria executiva, diretoria comercial, CEO ou responsável pela aprovação do orçamento;
- Área financeira, para validar o cálculo do ROI, o valor do cliente e o custo das ações de retenção;
- Equipes usuárias (usuários finais):
  - CRM: recebe os clientes em risco e executa ações para evitar o churn;
  - Marketing: cria campanhas e ofertas, segmenta clientes e mede os resultados.

## 2. Definição da Tarefa de ML

### 2.1 Tarefa de ML (tipo de problema)

O problema é de classificação binária, com duas classes. A saída esperada indica se o cliente cancelará ou não o serviço. Um modelo de ML pode identificar padrões nos dados e antecipar essa possibilidade. Assim, a empresa pode agir antes do cancelamento e aumentar a retenção de clientes.

### 2.2 Variável-alvo (target)

O dataset possui duas colunas que indicam se o cliente cancelou o serviço: *Churn Label* e *Churn Value*. A primeira é textual, com as classes *Yes* (sim) e *No* (não), enquanto a segunda é numérica, com os valores 1 (churn) e 0 (retenção). Para o modelo de ML, pode ser utilizada apenas a coluna *Churn Value*.

Além disso, o dataset é desbalanceado: 26,5% dos clientes realizaram churn e 73,5% permaneceram na empresa.

## 3. Dados

### 3.1 Fontes de dados

Os dados foram extraídos do dataset [Telco customer churn: IBM dataset no Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset). O dataset contém dados de uma empresa fictícia de telecomunicações, com serviços de telefonia fixa e internet, localizada na Califórnia, nos Estados Unidos. Ele possui 7.043 observações (linhas) e 33 variáveis (colunas).

| Coluna | Descrição |
| :--- | :--- |
| **CustomerID** | ID exclusivo que identifica cada cliente. |
| **Count** | Valor utilizado em relatórios e dashboards para somar o número de clientes em um conjunto filtrado. |
| **Country** | País da residência principal do cliente. |
| **State** | Estado da residência principal do cliente. |
| **City** | Cidade da residência principal do cliente. |
| **Zip Code** | Código postal (CEP) da residência principal do cliente. |
| **Lat Long** | Combinação da latitude e longitude da residência principal do cliente. |
| **Latitude** | Latitude da residência principal do cliente. |
| **Longitude** | Longitude da residência principal do cliente. |
| **Gender** | Gênero do cliente: masculino (*Male*) ou feminino (*Female*). |
| **Senior Citizen** | Indica se o cliente tem 65 anos ou mais: sim (*Yes*) ou não (*No*). |
| **Partner** | Indica se o cliente tem cônjuge ou parceiro(a): sim (*Yes*) ou não (*No*). |
| **Dependents** | Indica se o cliente mora com dependentes: sim (*Yes*) ou não (*No*). Os dependentes podem ser filhos, pais, avós, entre outros. |
| **Tenure Months** | Total de meses que o cliente permaneceu na empresa até o final do trimestre especificado. |
| **Phone Service** | Indica se o cliente assina o serviço de telefonia fixa da empresa: sim (*Yes*) ou não (*No*). |
| **Multiple Lines** | Indica se o cliente assina múltiplas linhas telefônicas com a empresa: sim (*Yes*) ou não (*No*). |
| **Internet Service** | Indica se o cliente assina o serviço de internet: não (*No*), DSL, fibra óptica (*Fiber Optic*) ou cabo (*Cable*). |
| **Online Security** | Indica se o cliente assina um serviço adicional de segurança online: sim (*Yes*) ou não (*No*). |
| **Online Backup** | Indica se o cliente assina um serviço adicional de backup online: sim (*Yes*) ou não (*No*). |
| **Device Protection** | Indica se o cliente assina um plano adicional de proteção para seus equipamentos: sim (*Yes*) ou não (*No*). |
| **Tech Support** | Indica se o cliente assina um plano adicional de suporte técnico, com tempos de espera reduzidos: sim (*Yes*) ou não (*No*). |
| **Streaming TV** | Indica se o cliente utiliza sua conexão de internet para assistir à programação de um provedor terceirizado: sim (*Yes*) ou não (*No*). A empresa não cobra uma taxa adicional por esse serviço. |
| **Streaming Movies** | Indica se o cliente utiliza sua conexão de internet para assistir a filmes de um provedor terceirizado: sim (*Yes*) ou não (*No*). A empresa não cobra uma taxa adicional por esse serviço. |
| **Contract** | Tipo de contrato atual do cliente: mensal (*Month-to-Month*), um ano (*One Year*) ou dois anos (*Two Year*). |
| **Paperless Billing** | Indica se o cliente optou pela fatura digital, sem papel: sim (*Yes*) ou não (*No*). |
| **Payment Method** | Método de pagamento da fatura: débito bancário (*Bank Withdrawal*), cartão de crédito (*Credit Card*) ou cheque enviado pelo correio (*Mailed Check*). |
| **Monthly Charge** | Cobrança mensal total do cliente por todos os serviços contratados. |
| **Total Charges** | Cobrança total acumulada do cliente até o final do trimestre especificado. |
| **Churn Label** | Rótulo de cancelamento: *Yes* = o cliente deixou a empresa no trimestre; *No* = o cliente permaneceu na empresa. Está diretamente relacionado ao *Churn Value*. |
| **Churn Value** | Valor binário de churn: 1 = o cliente deixou a empresa no trimestre; 0 = o cliente permaneceu na empresa. Está diretamente relacionado ao *Churn Label*. |
| **Churn Score** | Pontuação de 0 a 100, calculada pela ferramenta preditiva IBM SPSS Modeler com base em múltiplos fatores de risco. Quanto maior a pontuação, maior a propensão ao churn. |
| **CLTV** | *Customer Lifetime Value* (valor do tempo de vida do cliente). Valor previsto com base em fórmulas corporativas e dados históricos. Quanto maior o valor, mais valioso é o cliente. |
| **Churn Reason** | Motivo específico informado pelo cliente para cancelar o serviço. Está diretamente relacionado à categoria de churn (*Churn Category*). |

### 3.2 Features candidatas

As principais features candidatas são **Tenure Months**, **Contract**, **Phone Service**, **Internet Service**, **Online Security**, **Online Backup**, **Device Protection**, **Tech Support**, **Monthly Charge**, **Total Charges** e **Payment Method**. Clientes com pouco tempo de relacionamento, contratos mensais, cobranças mais altas e menor adesão a serviços adicionais podem apresentar maior propensão ao churn. Variáveis de perfil, como **Senior Citizen**, **Partner**, **Dependents** e **City**, também podem ajudar a identificar diferentes padrões de cancelamento.

### 3.3 Qualidade dos dados e limitações

O dataset não apresenta valores faltantes, com exceção da coluna **Churn Reason**, que não é preenchida para clientes que não realizaram churn. Inicialmente, não foram identificadas inconsistências relevantes nos dados. O target é desbalanceado: 26,5% dos clientes realizaram churn e 73,5% permaneceram na empresa. Para preservar essa proporção nos conjuntos de treino e teste, será utilizada validação cruzada k-fold estratificada. Também existe risco de vazamento de dados caso o dataset não seja dividido corretamente.

## 4. Decisões e Uso da Previsão

### 4.1 Como a previsão vira ação

O modelo atribuirá a cada cliente uma probabilidade de churn. Os clientes serão classificados em faixas de risco, e a equipe de CRM receberá a lista dos clientes acima do limiar definido. A prioridade também poderá considerar o **CLTV**, direcionando primeiro as ações aos clientes com maior risco e maior valor para a empresa.

### 4.2 Ações de retenção

As ações poderão incluir contato ativo, ofertas personalizadas, descontos temporários, revisão do plano e suporte prioritário. A abordagem será definida de acordo com o perfil e o nível de risco do cliente. Os custos devem ser estimados para cada ação, considerando descontos, benefícios concedidos e o tempo da equipe. A ação será realizada apenas quando o custo de retenção for menor que o valor esperado de manter o cliente.

### 4.3 Frequência de previsão

O modelo será executado semanalmente, pois essa frequência permite identificar novos clientes em risco sem gerar ações repetidas em um intervalo muito curto. A execução poderá ser ajustada conforme o comportamento do churn e a capacidade de atendimento das equipes de CRM e Marketing.

### 4.4 Integração com o processo atual

Os resultados poderão ser disponibilizados no CRM ou em um dashboard, com o score de risco, o **CLTV** e a ação recomendada para cada cliente. A equipe de CRM utilizará essa lista para realizar os contatos, enquanto o Marketing poderá criar campanhas segmentadas. Os resultados das ações deverão ser registrados para acompanhar a retenção e aprimorar o modelo.

## 5. Métricas e Avaliação

### 5.1 Métricas de negócio

O sucesso será avaliado pela redução da taxa de churn em relação ao período anterior ou a um grupo de referência. Também serão acompanhados o valor da receita retida, a taxa de conversão das ações de retenção, o custo das campanhas e o ROI. Essas métricas permitem verificar se as previsões estão gerando impacto financeiro positivo para a empresa.

### 5.2 Métricas de modelo

Serão utilizadas as métricas **recall**, **precision**, **F1-score** e **PR-AUC**. O recall indica a capacidade de identificar clientes que realmente realizarão churn, enquanto a precision mostra a proporção de clientes sinalizados que de fato cancelarão o serviço. O F1-score equilibra essas duas métricas, e a PR-AUC avalia a capacidade do modelo de diferenciar clientes com e sem risco de churn. A acurácia, sozinha, pode ser enganosa em um dataset desbalanceado, pois o modelo pode acertar a maioria dos casos apenas por prever a classe majoritária.

### 5.3 Custo dos erros

Existem dois tipos de erro: falso positivo e falso negativo.

- **Falso negativo:** o modelo indica que o cliente não cancelará o serviço, mas ele acaba realizando o churn. Nesse caso, a empresa perde a oportunidade de agir preventivamente.
- **Falso positivo:** o modelo indica que o cliente cancelará o serviço, mas ele permanece na empresa. Nesse caso, a empresa pode ter gastos desnecessários com ações de retenção, como descontos e contatos adicionais.

### 5.4 Baseline

O modelo de baseline será uma **Regressão Logística** para classificar o churn dos clientes, pois seu treinamento é rápido e o modelo é simples e explicável.

### 5.5 Critério de sucesso

O desempenho mínimo esperado é um F1-score de 95%.

## 6. Construção e Operação

### 6.1 Estratégia de modelagem

Pretende-se seguir a seguinte ordem para a construção dos modelos:
1. Regressão Logística;
2. Árvore de Decisão ou modelos de ensemble;
3. Rede Neural simples (MLP);
4. Comparação dos modelos para selecionar o melhor desempenho.

Para lidar com o desbalanceamento, será dada maior importância aos clientes que realizaram churn durante o treinamento. A avaliação será feita mantendo a proporção original entre as classes.

As features serão escolhidas de acordo com sua relação com o churn e com a disponibilidade no momento da previsão. Serão consideradas variáveis de perfil, serviços contratados, cobrança, contrato e tempo de relacionamento. Campos identificadores ou relacionados diretamente ao cancelamento, como **CustomerID**, **Churn Label**, **Churn Reason** e **Churn Score**, não serão utilizados.

### 6.2 Estratégia de validação

Os dados serão divididos em conjuntos de treino e teste, mantendo a proporção entre clientes que realizaram churn e os que permaneceram na empresa. Durante o treinamento, será utilizada validação cruzada estratificada para avaliar o modelo em diferentes partes dos dados. O conjunto de teste será utilizado apenas na avaliação final, evitando resultados superestimados e vazamento de informações.

### 6.3 Requisitos técnicos

O modelo deve apresentar resultados fáceis de interpretar, para que as equipes de negócio entendam os principais fatores associados ao risco de churn. Também deve gerar as previsões em tempo adequado para o trabalho das equipes de CRM e Marketing. No escopo acadêmico, serão utilizados os dados disponíveis e ferramentas adequadas para treinar, avaliar e apresentar os resultados do modelo.

### 6.4 Monitoramento e retreinamento

Após a implementação, serão acompanhados o desempenho do modelo, a taxa de churn prevista e a distribuição dos dados. O modelo deverá ser retreinado quando seu desempenho cair, quando o comportamento dos clientes mudar ou quando novos dados relevantes estiverem disponíveis. No escopo acadêmico, esse processo será apresentado como uma proposta de acompanhamento.

## 7. Riscos, Premissas e Restrições

### 7.1 Premissas

- O comportamento passado representa o comportamento futuro;
- O rótulo de churn está correto;
- As features utilizadas estarão disponíveis no momento da previsão, e não apenas após o cancelamento.

### 7.2 Riscos

| Risco | Possíveis mitigações |
| :--- | :--- |
| Desbalanceamento de classes | Utilizar métricas adequadas, pesos de classe e reamostragem. |
| Overfitting | Utilizar validação cruzada, conjunto de teste isolado e um modelo mais simples como baseline. |
| Dados incompletos ou de baixa qualidade | Tratar valores ausentes e realizar auditorias de qualidade. |
| Concept drift (mudança no comportamento do cliente ao longo do tempo) | Realizar monitoramento e retreinamento periódico. |
| Baixa adesão da área de negócio | Envolver os stakeholders desde o início e garantir a interpretabilidade. |
| Ofertas mal direcionadas (falsos positivos) | Calibrar o limiar com base no custo dos erros. |
| Riscos de LGPD | Anonimizar os dados. |

### 7.3 Restrições

- **Dados:** utilizar apenas o dataset disponível, sem coletar novas variáveis;
- **Escopo acadêmico:** não haverá implantação real, grupo de controle ou dados financeiros reais; portanto, o ROI será simulado;
- **Orçamento de retenção:** o limite de gastos com ofertas restringe a quantidade de clientes que podem ser abordados.
