# CreditRisk ML

Pipeline de scoring de crédito que estima a **probabilidade de inadimplência (PD)** de um tomador e converte esse número em uma decisão de aprovação auditável.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![CI](https://github.com/rafaelcaetite/credit-risk-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/rafaelcaetite/credit-risk-ml/actions/workflows/ci.yml)
![XGBoost](https://img.shields.io/badge/model-XGBoost%20%2B%20isotonic-orange)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.868-brightgreen)
![Tests](https://img.shields.io/badge/tests-80%20passing-brightgreen)
![Architecture](https://img.shields.io/badge/architecture-hexagonal-lightgrey)

---

## Sumário

- [Por que este projeto existe](#por-que-este-projeto-existe)
- [Resultados](#resultados)
- [Arquitetura](#arquitetura)
- [Início rápido](#início-rápido)
- [Dataset](#dataset)
- [O pipeline em detalhe](#o-pipeline-em-detalhe)
- [Garantias de qualidade](#garantias-de-qualidade)
- [Artefatos gerados](#artefatos-gerados)
- [Testes](#testes)
- [Decisões arquiteturais](#decisões-arquiteturais)
- [Fora de escopo](#fora-de-escopo)

---

## Por que este projeto existe

Plataformas de crédito e BNPL precisam aprovar ou recusar uma transação em milissegundos, sem elevar a taxa de inadimplência. Dois problemas derrubam a maioria dos pipelines antes da produção:

1. **Data leakage** — uma mediana calculada antes do split, um cap de outlier aprendido no dataset inteiro, e a métrica offline deixa de prever o comportamento online.
2. **Score não calibrado** — se o modelo devolve apenas uma ordenação, `PD = 0.08` não significa "8 em cada 100 inadimplem". Sem esse significado absoluto, nenhum corte de política de crédito é defensável.

Este projeto trata os dois como requisitos de primeira classe, não como detalhes de implementação: o leakage é barrado pela arquitetura, e a calibração tem gate automatizado na suíte de testes.

---

## Resultados

Medidos sobre o conjunto **test** held-out (30.000 tomadores, split estratificado 80/20, `seed=42`) do dataset real GMSC.

### Gates de aceite

| Critério | Exigido | Medido | Status |
| --- | --- | --- | --- |
| ROC-AUC (test) | >= 0.80 | **0.8680** | aprovado |
| Calibração — gap entre PD médio e default observado | <= 1.00 p.p. | **0.037 p.p.** | aprovado |
| Latência de scoring, p95 | < 10 ms | **6.30 ms** | aprovado |
| Reprodutibilidade — execuções repetidas | idênticas | idênticas | aprovado |

### Diagnósticos

| Métrica | Valor | Leitura |
| --- | --- | --- |
| KS (Kolmogorov-Smirnov) | 0.5800 | separação entre as distribuições de bons e maus |
| Gini | 0.7359 | `2 × AUC − 1` |
| Brier Score | 0.04910 | erro quadrático médio da probabilidade |
| ROC-AUC, CV 5-fold no train | 0.8628 ± 0.0027 | variância, não seleção de modelo |
| Latência de scoring, p50 | 4.14 ms | |
| Tempo de treino completo | ~14 s | CPU, sem GPU |

O AUC de test (0.8680) fica dentro de um desvio-padrão da média da cross-validation no train (0.8628 ± 0.0027) — não há sinal de overfitting.

### Matriz de confusão no threshold de política (PD >= 0.08 recusa)

|  | Predito adimplente | Predito inadimplente |
| --- | --- | --- |
| **Real adimplente** | 22.184 | 5.811 |
| **Real inadimplente** | 426 | 1.579 |

Precisão 21,4% · Recall 78,8% · F1 0,336 · base rate 6,68%.

O threshold é deliberadamente conservador: captura 78,8% dos inadimplentes ao custo de recusar falsos positivos. Em crédito, o custo de um falso negativo (perda do principal) supera em muito o de um falso positivo (margem perdida). A curva de custo que torna essa razão explícita é trabalho planejado, não entregue — ver [Fora de escopo](#fora-de-escopo).

### Fatores de risco globais (`ModelRiskDrivers`)

| Feature | Importância |
| --- | --- |
| `TotalDelinquencies` | 0.665 |
| `RevolvingUtilizationOfUnsecuredLines` | 0.166 |
| `NumberRealEstateLoansOrLines` | 0.039 |
| `NumberOfOpenCreditLinesAndLoans` | 0.030 |
| `age` | 0.029 |
| `DebtRatio` | 0.022 |
| `MonthlyIncome` | 0.020 |
| `NumberOfDependents` | 0.015 |
| `HasDependents` | 0.014 |

Importância **global** do modelo, refletindo o ganho ponderado das árvores.

### Explicabilidade Local Regulatória (*Adverse Action Reasons*)

Em conformidade com diretrizes regulatórias e de transparência em crédito (BACEN / LGPD art. 20 / ECOA), decisões de recusa ou tomadores com risco elevado (`MODERATE`, `HIGH`, `CRITICAL`) exigem fundamentação auditável dos fatores determinantes.

O serviço de scoring calcula em tempo de inferência (`p95 < 10ms`) as contribuições locais via projeção TreeSHAP nativa em C++ (`pred_contribs`), identificando os principais motivos individuais que elevaram o risco do tomador:

```bash
python -m src.cli score --models-dir models --id tomador-risco --age 28 --income 2500 --debt-ratio 0.85 --utilization 0.95 --late-90 2 --late-30-59 3
```

```text
Tomador: tomador-risco
ProbabilityOfDefault: 0.6266
RiskBand: CRITICAL
Decisao: REJECT
Fatores determinantes (Adverse Action): TotalDelinquencies, RevolvingUtilizationOfUnsecuredLines, age
```

---

## Arquitetura

Arquitetura hexagonal (Ports & Adapters). O domínio não conhece Pandas, XGBoost nem o sistema de arquivos; os adapters entram nos services por injeção no construtor.

```mermaid
flowchart LR
    CSV[(GMSC CSV)] --> LOADER[DataLoaderPort<br/>KaggleCreditLoader · PostgresCreditLoader]
    PG[(Postgres<br/>gmsc_borrowers)] --> LOADER
    LOADER --> SPLIT{{train_test_split<br/>estratificado 80/20}}
    SPLIT -->|train| FIT[CreditFeatureTransformer<br/>fit_transform]
    SPLIT -->|test| TFM[CreditFeatureTransformer<br/>transform]
    FIT --> MODEL[XGBoostCreditModel<br/>booster + isotônica]
    MODEL --> TFM
    TFM --> EVAL[FinancialMetricsEvaluator]
    MODEL --> ART[(models/)]
    ART --> SCORE[ScoringService<br/>p95 6.30ms]
    SCORE --> DEC[CreditDecision<br/>PD · RiskBand · approved]
```

```
src/
├── domain/            # Entidades e regras puras — zero dependência externa
│   ├── entities.py      # BorrowerProfile, CreditDecision, RiskBand, APPROVAL_THRESHOLD
│   └── exceptions.py    # ModelNotFittedException, DataValidationError
├── ports/             # Contratos (typing.Protocol)
│   ├── data_loader.py
│   ├── feature_pipeline.py
│   ├── model_runner.py
│   └── evaluator.py
├── adapters/          # Implementações concretas
│   ├── data/            # gmsc_schema.py, kaggle_credit_loader.py, postgres_credit_loader.py
│   ├── features/        # credit_feature_transformer.py
│   ├── models/          # xgboost_credit_model.py
│   └── evaluation/      # financial_metrics_evaluator.py
├── services/          # Orquestração
│   ├── training_service.py
│   └── scoring_service.py
└── cli.py             # Entrypoint: train | score

sql/
├── 001_schema.sql     # DDL de gmsc_borrowers + carga via \copy
└── 002_analytics.sql  # Consultas de perfilamento do dataset
```

A separação não é decorativa: é o que impede leakage. `TrainingService` recebe o pipeline já construído e nunca lê arquivo por conta própria, então não existe caminho de código em que o transformer veja o conjunto test antes do split.

### Modelo de domínio

`RiskBand` é derivada do PD por cortes **absolutos** — não por quantis da população. Isso só faz sentido porque o PD é calibrado:

| Banda | Faixa de PD | Decisão |
| --- | --- | --- |
| `LOW` | PD < 3% | aprovar |
| `MODERATE` | 3% <= PD < 8% | aprovar |
| `HIGH` | 8% <= PD < 20% | recusar |
| `CRITICAL` | PD >= 20% | recusar |

---

## Início rápido

### Requisitos

Python 3.10 ou superior. Nenhuma GPU — o treino completo leva cerca de 14 segundos em CPU.

### Instalação

```bash
git clone <url-do-repositorio>
cd credit-risk-ml

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### Obter o dataset

```bash
# Requer a CLI do Kaggle autenticada e as regras da competição aceitas
kaggle competitions download -c GiveMeSomeCredit -p data/
unzip data/GiveMeSomeCredit.zip -d data/
```

Sem o CSV o pipeline **não falha**: o loader cai automaticamente em um gerador sintético de schema idêntico, e o relatório declara `sintético: gate de AUC não aplicável`. Isso permite rodar a suíte de testes sem credenciais.

### Treinar

```bash
python -m src.cli train --data data/cs-training.csv --models-dir models
```

Imprime o relatório de métricas e grava os artefatos em `models/`.

### Scorear um tomador

```bash
python -m src.cli score \
  --id cliente-001 \
  --age 45 \
  --income 6500 \
  --debt-ratio 0.35 \
  --utilization 0.42 \
  --open-lines 8 \
  --late-30-59 1
```

```
Tomador: cliente-001
ProbabilityOfDefault: 0.0600
RiskBand: MODERATE
Decisao: APPROVE
```

### Uso como biblioteca

```python
import joblib
from src.adapters.models.xgboost_credit_model import XGBoostCreditModel
from src.services.scoring_service import ScoringService

model = XGBoostCreditModel()
model.load("models/model.joblib")
service = ScoringService(model, joblib.load("models/pipeline.joblib"))

decision = service.score_borrower({
    "borrower_id": "cliente-001",
    "RevolvingUtilizationOfUnsecuredLines": 0.42,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 1,
    "DebtRatio": 0.35,
    "MonthlyIncome": 6500.0,
    "NumberOfOpenCreditLinesAndLoans": 8,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 0,
})

print(decision.probability_of_default, decision.risk_band, decision.approved)
```

Carregue os artefatos uma única vez e reutilize o `ScoringService` — o orçamento de latência de 10 ms pressupõe modelo e pipeline já em memória.

---

## Dataset

**Kaggle — Give Me Some Credit (GMSC)**: 150.000 tomadores, 10 features brutas, taxa de default de 6,68%.

Escolhido em [ADR 0001](docs/adr/0001-give-me-some-credit-como-dataset-base.md). O alvo `SeriousDlqin2yrs` marca inadimplência grave nos 24 meses seguintes ao score.

Uma armadilha do GMSC merece destaque: os valores **96** e **98** nas colunas de atraso não são contagens, são códigos de erro do dataset. Tratados como números, um punhado de registros passa a dominar `TotalDelinquencies`. O transformer os imputa como 0 antes de derivar a feature.

O diretório `data/` é gitignored — o dataset não é redistribuído aqui.

### Origem alternativa: Postgres

O CSV é o caminho padrão, não o único. `DataLoaderPort` é um contrato, e `PostgresCreditLoader` é uma segunda implementação dele: mesma tupla `(X, y)`, mesma validação de schema, mesmo pipeline a jusante.

```bash
pip install -e ".[postgres]"

# Sobe o Postgres e aplica sql/001_schema.sql no primeiro boot
docker compose up -d

export CREDIT_DB_DSN="postgresql://credito:dev@localhost:5432/risco"
psql "$CREDIT_DB_DSN" -c "\copy gmsc_borrowers FROM 'data/cs-training.csv' WITH (FORMAT csv, HEADER true, NULL 'NA')"

python -m src.cli train --source postgres
psql "$CREDIT_DB_DSN" -f sql/002_analytics.sql
```

O `docker-compose.yml` provisiona só o banco. Não há Dockerfile da aplicação: o projeto expõe uma CLI, e conteinerizar uma CLI não resolve problema nenhum aqui. A carga do CSV fica fora do initdb de propósito — o dataset é gitignored e não é redistribuível.

Nem o feature pipeline, nem o modelo, nem o avaliador, nem o `TrainingService` mudam uma linha entre `--source csv` e `--source postgres`. A troca acontece inteiramente em `src/cli.py`, no único ponto que sabe quais adapters existem. É o teste prático da arquitetura hexagonal: se ela fosse decorativa, a troca vazaria para as outras camadas.

Três decisões do adapter merecem nota:

- **`ORDER BY borrower_id` na query.** Sem ordem estável, o mesmo banco devolve as linhas em ordens diferentes entre execuções, o split de seed fixa cai em outro lugar e a reprodutibilidade do RNF-03 morre em silêncio.
- **`dataset_sha256` sobre o conteúdo, não sobre o arquivo.** Uma tabela não tem arquivo para hashear. O adapter faz o hash das linhas efetivamente lidas, o que identifica melhor o dado que treinou o modelo do que qualquer caminho de origem.
- **DSN nunca vai para o disco.** `metadata.json` recebe `postgresql://host/banco#tabela`, com usuário e senha removidos.

O schema vive em [`sql/001_schema.sql`](sql/001_schema.sql). `MonthlyIncome` e `NumberOfDependents` são deliberadamente nullable: preencher no banco seria imputar longe do split de treino — exatamente o leakage que o projeto proíbe. A imputação por mediana pertence ao `CreditFeatureTransformer`, que só vê o conjunto train.

### Perfilamento em SQL

[`sql/002_analytics.sql`](sql/002_analytics.sql) traz seis consultas que respondem o que o modelo não responde — se o dado tem o sinal esperado e onde ele está quebrado:

| # | Pergunta | Técnica |
| --- | --- | --- |
| 1 | Base rate e completude | `FILTER (WHERE ...)` |
| 2 | Onde estão os códigos sentinela 96/98 | CTE com `UNION ALL` |
| 3 | Default por decil de utilização | `NTILE(10)` |
| 4 | Default por faixa etária | `GROUP BY` sobre faixa derivada |
| 5 | Default por quartil de renda | `NTILE(4)` |
| 6 | Renda ausente é sinal? | agregação sobre `IS NULL` |

A consulta 2 existe pelo motivo descrito acima: os códigos 96 e 98 não são contagens. A 6 é o argumento empírico para tratar a ausência de renda como informação em vez de buraco.

---

## O pipeline em detalhe

> Versão longa em [`docs/pipeline.md`](docs/pipeline.md): cada etapa com a justificativa
> da escolha e o que quebraria na alternativa convencional.

### Feature engineering

Nove features finais, derivadas das dez colunas brutas:

- **Imputação por mediana do train** para toda coluna sem regra própria. Sem isso, um `DebtRatio` nulo cairia para 0 na normalização final — dívida zero, o perfil *menos* arriscado possível, invertendo o sinal da variável.
- **Piso de idade** em 18 anos, via `np.fmax` e não `np.maximum` (este último devolve `nan` quando a entrada é `nan`).
- **Capping de outliers no percentil 99** das variáveis de taxa, com o corte aprendido exclusivamente no train.
- **`TotalDelinquencies`** — agregação ponderada dos três horizontes de atraso (30-59, 60-89, 90+ dias), após o saneamento dos códigos 96/98.
- **`HasDependents`** — indicador binário.

### Modelo e calibração

```python
XGBClassifier(
    n_estimators=100, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="auc", random_state=42,
)
```

Hiperparâmetros fixos e defensáveis, sem busca. Justificativa em [Fora de escopo](#fora-de-escopo).

A calibração tem duas partes, e ambas são obrigatórias:

**1. Nenhuma reponderação de classe.** O modelo não usa `scale_pos_weight` nem `class_weight`. Reponderar melhora o AUC marginalmente e desloca sistematicamente as probabilidades preditas para cima — o que destrói exatamente o significado absoluto de que os cortes de `RiskBand` dependem. O desbalanceamento é endereçado no threshold de decisão, não nos pesos de treino. Registrado em [ADR 0002](docs/adr/0002-proibicao-de-scale-pos-weight-em-favor-de-calibracao.md).

**2. Calibração isotônica pós-hoc.** Remover a reponderação é necessário mas não suficiente: árvores com boosting produzem probabilidades enviesadas por construção. O train é dividido internamente — o booster ajusta em 80%, e uma regressão isotônica ajusta nos 20% restantes, que o booster nunca viu:

```python
CalibratedClassifierCV(FrozenEstimator(booster), method="isotonic")
```

Holdout e não `cv=5`: cross-fitting treinaria cinco boosters e multiplicaria por cinco o custo de cada predição, estourando o orçamento de latência. O artefato serializado é o modelo **calibrado**.

O conjunto test não participa de nenhuma das duas etapas.

---

## Garantias de qualidade

### Ausência de data leakage

Auditada em todos os pontos de cruzamento de estado:

| Ponto | Garantia |
| --- | --- |
| Split externo | `train_test_split` estratificado antes de qualquer `fit` |
| Imputação | medianas aprendidas apenas no train |
| Capping de outliers | percentil 99 calculado apenas no train |
| Aplicação no test | `transform`, nunca `fit_transform` |
| Holdout de calibração | recortado de dentro do train, jamais do test |
| Folds de CV | `deepcopy` do pipeline e do modelo por fold |
| Caminho de scoring | `predict_proba` valida nomes **e ordem** das colunas |

**Leakage temporal:** `SeriousDelinquency` (alvo, futuro) e `DelinquencyHistory90Plus` (feature, passado) descrevem o mesmo tipo de evento em janelas opostas. Confundi-los é o erro clássico deste dataset. O domínio do projeto os separa por definição canônica, e o alvo nunca entra no conjunto de features.

### Reprodutibilidade

Toda execução de treino grava `models/metadata.json` com:

- `dataset_sha256` do CSV de entrada
- hiperparâmetros completos, incluindo `class_reweighting: null`
- todas as métricas obtidas
- `random_seed`, `test_size`, `is_synthetic`
- `library_versions` (scikit-learn, XGBoost) — a semântica dos artefatos serializados depende delas
- `git_commit` do código que produziu os artefatos

Como o treino é determinístico dado seed e dataset, cada linha de `models/history.jsonl` (append a cada execução) basta para reconstruir qualquer modelo antigo — não é preciso versionar binários.

---

## Artefatos gerados

Produzidos em `models/` (gitignored) a cada `train`:

| Arquivo | Conteúdo |
| --- | --- |
| `model.joblib` | Modelo calibrado e nomes ordenados de features |
| `pipeline.joblib` | Transformer ajustado (medianas, caps, posições de coluna) |
| `metadata.json` | Proveniência da execução mais recente |
| `history.jsonl` | Uma linha por execução, append-only |

---

## Testes

```bash
pytest
```

80 testes cobrindo domínio, imputação, adapters de carga (CSV e Postgres), adapter de modelo, avaliador de métricas, latência de scoring e treino end-to-end.

Os gates de aceite são asserções na suíte, não números em um relatório:

```python
assert report.metrics["roc_auc"] >= 0.80
assert report.metrics["mean_pd_gap"] <= 0.01     # calibração
assert p95 < 0.010                               # latência
```

O gate de calibração foi verificado por mutação: baixando o limite para `1e-7` e confirmando que o teste efetivamente falha, antes de restaurar o valor.

Os testes que dependem do CSV real são pulados quando ele não está presente; o restante da suíte roda contra o gerador sintético. O adapter Postgres é testado com uma conexão injetada — o que se verifica ali é o contrato (query emitida, validação de schema, mapeamento de erro, rejeição de identificador fora da allowlist, rótulo sem credencial), e nada disso precisa de rede. O teste de integração contra um servidor real só roda com `CREDIT_DB_DSN` definida.

---

## Decisões arquiteturais

| ADR | Decisão |
| --- | --- |
| [0001](docs/adr/0001-give-me-some-credit-como-dataset-base.md) | Give Me Some Credit como dataset base |
| [0002](docs/adr/0002-proibicao-de-scale-pos-weight-em-favor-de-calibracao.md) | Proibição de `scale_pos_weight` em favor de calibração |
| [0003](docs/adr/0003-postgres-como-segunda-implementacao-do-dataloaderport.md) | Postgres como segunda implementação do `DataLoaderPort` |

Documento de apoio: [`docs/pipeline.md`](docs/pipeline.md) (o percurso detalhado do pipeline etapa por etapa, com a justificativa técnica de cada decisão).

---

## Fora de escopo

Decisões explícitas, não pendências esquecidas:

- **Busca de hiperparâmetros.** Com 0.868 de AUC contra um teto de aproximadamente 0.869 no leaderboard privado do GMSC, o ganho disponível não paga o custo de complexidade nem o risco de overfitting no test.
- **SHAP local com relatórios visuais completos.** O modelo calcula Adverse Action Reasons (TreeSHAP nativo em C++) para tomadores de risco em tempo real; gráficos de cascata (waterfall) completos ficam para interfaces analíticas dedicadas.
- **API REST.** O MVP opera via CLI e como módulo Python.
- **Monitoramento de drift.** MLOps de fases posteriores.
- **Curva de custo por threshold.** Especificada e priorizada, ainda não implementada. Qualquer alteração no `APPROVAL_THRESHOLD` exigirá ADR: escolher política a partir do conjunto test violaria o requisito de zero leakage.

---

Dataset sujeito às regras da competição Kaggle *Give Me Some Credit*. Projeto de portfólio, sem uso em produção.
