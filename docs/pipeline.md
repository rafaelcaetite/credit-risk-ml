# O pipeline, etapa por etapa

Este documento existe para uma finalidade: permitir defender cada escolha do projeto sem
consultar o código. Cada seção descreve **o que a etapa faz**, **por que ela é feita
assim** e **o que quebraria se fosse feita do jeito convencional**.

O `README.md` traz a versão resumida. Os ADRs em `docs/adr/` registram três decisões
isoladas em profundidade. Este arquivo é a linha completa, do CSV à decisão de crédito.

Números citados vêm de `models/metadata.json` da última execução sobre o GMSC real.

---

## Visão geral

```
carga → split → feature engineering → treino → calibração → avaliação → persistência
                                                                            ↓
                                                              inferência (score de 1 tomador)
```

Sete etapas de treino, uma de inferência. A ordem entre a primeira e a terceira é a única
coisa no projeto que não pode ser negociada — ver "Etapa 2".

---

## Etapa 1 — Carga

**Onde:** `src/adapters/data/`, atrás do `DataLoaderPort`.
**O que faz:** devolve `(X, y)` — um DataFrame de 10 colunas brutas e uma Series binária.

Três caminhos para o mesmo contrato:

| Adapter | Origem | Quando |
| --- | --- | --- |
| `KaggleCreditLoader` | `data/cs-training.csv` | padrão |
| `KaggleCreditLoader` (fallback) | gerador sintético | CSV ausente |
| `PostgresCreditLoader` | tabela `gmsc_borrowers` | `--source postgres` |

### Por que existe um fallback sintético

Sem ele, clonar o repo e rodar `pytest` exige credencial do Kaggle e aceite das regras da
competição. O gerador produz o mesmo schema com sinal declarado — coeficientes explícitos
em `kaggle_credit_loader.py` — e taxa base de 7%, o valor do RF-01.

O intercepto `-3.5973` não é arbitrário: é a raiz de `mean(sigmoid(1.65 * risco + b)) =
0.07`. Um prior deslocado ensinaria o modelo a superestimar risco de forma sistemática, e
**nenhuma calibração posterior desfaz isso**, porque a distorção está nos rótulos e não no
booster.

10.000 linhas, não 2.000: o rótulo sai de um sorteio de Bernoulli, então a taxa observada
oscila. Com 10 mil o desvio dessa oscilação é 0,25 ponto percentual; com 2 mil passava de
meio ponto, e o prior aprendido deixava de bater com o RF-01.

### Por que a validação de schema vive fora dos adapters

`gmsc_schema.py` descreve o *dataset*, não a origem dele. CSV e Postgres entregam o mesmo
contrato; duplicar a validação nos dois faria eles divergirem no primeiro ajuste, e um
adapter importando o outro seria acoplamento pior que o problema.

A validação falha alto em três casos: alvo ausente, coluna renomeada, coluna não numérica.
Falhar aqui é barato; falhar três camadas adiante, dentro do sklearn, custa uma hora de
depuração.

### Detalhes do caminho Postgres

Cobertos em profundidade no
[ADR 0003](adr/0003-postgres-como-segunda-implementacao-do-dataloaderport.md). Resumo
defensável:

- **`ORDER BY borrower_id`** — sem ordem estável, o mesmo banco devolve linhas em ordens
  diferentes conforme plano de execução, e o split de seed fixa cai em outra partição. A
  reprodutibilidade morre sem emitir erro.
- **Hash do conteúdo, não do caminho** — tabela não tem arquivo. O hash das linhas lidas
  identifica melhor o dado que treinou o modelo do que a origem dele.
- **DSN nunca vai para o disco** — `metadata.json` recebe `postgresql://host/banco#tabela`.
- **Allowlist de identificador** — nome de tabela não pode entrar por placeholder de
  driver (placeholder liga valor), então entra por interpolação, e a allowlist é a única
  barreira contra injeção.

---

## Etapa 2 — Split

**Onde:** `TrainingService.train`, imediatamente após a carga.
**O que faz:** `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`.

### Por que antes de tudo

Esta é a linha que impede leakage. Se qualquer mediana, percentil ou codificação fosse
calculada antes daqui, ela carregaria informação do test para dentro do train, e o
ROC-AUC reportado seria otimista por um motivo que nenhuma métrica revela.

O `TrainingService` **recebe** o pipeline já construído por injeção no construtor e nunca
lê arquivo por conta própria (RNF-01). Não é preferência de estilo: é o que garante que
não existe caminho de código em que o transformer veja o test antes do split.

### Por que estratificado

6,68% de default. Um split aleatório simples pode entregar proporções diferentes entre
train e test só por sorteio, e aí a comparação entre PD médio predito e taxa observada —
o gate de calibração — mede ruído de amostragem em vez de calibração.

### Por que 80/20 e seed 42

80/20 deixa ~30 mil linhas no test, o suficiente para o ROC-AUC ter erro-padrão pequeno.
A seed é constante única em `src/config.py` e vai para o `metadata.json` de cada
execução — sem ela, dois treinos do mesmo código produzem números diferentes e nenhuma
comparação é válida.

---

## Etapa 3 — Feature engineering

**Onde:** `src/adapters/features/credit_feature_transformer.py`.
**O que faz:** 10 colunas brutas entram, 9 features saem.

`fit_transform` no train aprende os parâmetros; `transform` no test apenas os aplica.
**Nunca** `fit_transform` no test — é a metade "de transformação" do RNF-02.

### As transformações, na ordem em que rodam

**1. Códigos sentinela, antes de qualquer derivação.** Os valores **96** e **98** nas três
colunas de atraso não são contagens — são códigos de erro do GMSC. Tratados como números,
um punhado de registros passa a dominar `TotalDelinquencies` e distorce o modelo inteiro.
São zerados. Esta é a armadilha mais cara do dataset e a razão de existir a consulta 2 em
`sql/002_analytics.sql`.

**2. Imputação por mediana**, aprendida só no train, para toda coluna sem regra própria.
A generalidade é deliberada: sem ela, o `nan_to_num` no fim zerava o que sobrasse, e um
`DebtRatio` nulo virava dívida zero — o valor **menos** arriscado possível, invertendo o
sinal da feature.

`NumberOfDependents` é a exceção e vira 0, porque ali a ausência tem leitura natural: não
declarar dependentes é diferente de ter a mediana deles.

**3. Capping no percentil 99** em `RevolvingUtilizationOfUnsecuredLines` e `DebtRatio`.
Ambas têm caudas absurdas no GMSC (utilização acima de 50.000). O percentil é aprendido no
train.

**4. Piso de idade em 18.** `np.fmax`, não `np.maximum`: `maximum(nan, 18)` devolve `nan`.
A imputação anterior já cobre o caso, e `fmax` mantém a rede se a ordem das etapas mudar.

**5. Derivadas.**
- `TotalDelinquencies` — soma ponderada dos atrasos, pesos 1 / 2 / 3 para 30-59, 60-89 e
  90+ dias. Um atraso de 90 dias não vale o mesmo que um de 30. É a feature de maior
  importância no modelo final: **0,6654**.
- `HasDependents` — indicador binário derivado de `NumberOfDependents`.

As três colunas brutas de atraso saem do conjunto final: a informação delas está em
`TotalDelinquencies`, e mantê-las junto seria colinearidade sem ganho.

### Por que ndarray e não DataFrame

As transformações rodam sobre `np.ndarray`; o DataFrame é montado uma única vez, no
retorno. Pandas cobra um custo fixo por chamada que independe do número de linhas, e o
caminho de inferência processa **uma linha por vez** (RF-06). Em numpy as mesmas operações
custam microssegundos. É otimização com motivo medido, não por reflexo.

---

## Etapa 4 — Treino

**Onde:** `src/adapters/models/xgboost_credit_model.py`.
**O que faz:** `XGBClassifier` com hiperparâmetros fixos.

```python
n_estimators=100, max_depth=5, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8, eval_metric="auc", random_state=42
```

### Por que fixos e não otimizados

RF-04. Busca de hiperparâmetros contra o test é a forma mais comum de vazar o conjunto de
avaliação sem perceber, e o ganho esperado no GMSC é de terceira casa decimal — o teto
público do dataset é ROC-AUC ~0,869 e este modelo entrega **0,8680**. Otimizar aqui
compraria ruído ao preço da disciplina do projeto.

`max_depth=5` com `learning_rate=0.05` e 100 árvores é a combinação conservadora padrão
para tabular desbalanceado. `subsample` e `colsample_bytree` em 0,8 são regularização por
amostragem.

### Por que XGBoost

Gradient boosting captura interações não lineares que uma regressão logística exigiria
construir à mão, e é o padrão de fato para tabular desbalanceado.

---

## Etapa 5 — Calibração

**Onde:** o mesmo adapter, dentro de `fit`.
**O que faz:** divide o train em 80/20 estratificado, o booster ajusta nos 80%, uma
regressão isotônica ajusta nos 20% restantes, que o booster nunca viu.

```python
CalibratedClassifierCV(FrozenEstimator(booster), method="isotonic")
```

Esta é a decisão mais distintiva do projeto, registrada no
[ADR 0002](adr/0002-proibicao-de-scale-pos-weight-em-favor-de-calibracao.md).

### Por que `scale_pos_weight` é proibido

Alvo raro em XGBoost tem uma resposta convencional: ligar `scale_pos_weight`. Qualquer
pessoa que abra o repo vai sugerir isso de novo.

Quebraria o produto. Aqui o `ProbabilityOfDefault` **não** é um score de ordenação — tem
significado absoluto. Os cortes de `RiskBand` e o `APPROVAL_THRESHOLD` de 0,08 são valores
fixos de política de crédito. Um PD de 10% precisa significar que 1 em cada 10 tomadores
daquele grupo realmente inadimple.

`scale_pos_weight` otimiza uma perda reponderada, e as probabilidades que saem dela são
probabilidades sob a distribuição reponderada, não sob a real — empurradas para cima. **O
ROC-AUC não muda**, porque ordenação é invariante a transformação monotônica. As métricas
de discriminação passam limpas enquanto todo tomador perto do corte é mal classificado. É
um modo de falha silencioso: só aparece na curva de calibração e na comparação entre PD
médio predito e taxa observada.

O desbalanceamento é endereçado onde pertence: no threshold de decisão.

### Por que a isotônica ainda é necessária

Remover a reponderação elimina uma fonte de distorção, mas não é suficiente — árvores com
boosting produzem probabilidades enviesadas por construção, e a base rate de 6,68% agrava
o efeito. A etapa isotônica corrige o viés que o próprio boosting introduz.

Resultado: `mean_pd_gap` de **0,00037** — o PD médio predito está a 0,04 ponto percentual
da taxa observada no test.

### Por que holdout e não `cv=5`

`cv=5` treinaria cinco boosters e rodaria os cinco a cada predição, multiplicando por
cinco o custo de inferência e estourando o teto de 10 ms do RF-06. Um booster mais a
isotônica cabe no orçamento com folga.

O preço é que a isotônica ajusta sobre 20% do train em vez de sobre todo ele, o que a
deixa mais ruidosa em amostras pequenas. Foi por isso que a fixture de teste do adapter
precisou de 4.000 linhas e não 600 — com 600 linhas a 7%, sobram uns 16 positivos para
ajustar a isotônica.

Nota de versão: `cv='prefit'` saiu do scikit-learn na 1.6; a forma atual é
`sklearn.frozen.FrozenEstimator`.

---

## Etapa 6 — Avaliação

**Onde:** `src/adapters/evaluation/financial_metrics_evaluator.py`, sobre o conjunto
**test** held-out.

| Métrica | Valor | Papel |
| --- | --- | --- |
| ROC-AUC | 0,8680 | gate, >= 0,80 |
| Gini | 0,7359 | diagnóstico |
| KS | 0,5800 | diagnóstico |
| Brier Score | 0,0491 | diagnóstico |
| `mean_pd_gap` | 0,00037 | gate, <= 0,01 |
| ROC-AUC em folds (train) | 0,8628 ± 0,0027 | estabilidade |

Matriz de confusão no threshold de política (PD >= 0,08 recusa):

|  | Predito adimplente | Predito inadimplente |
| --- | --- | --- |
| **Real adimplente** | 22.184 | 5.811 |
| **Real inadimplente** | 426 | 1.579 |

Recall 0,7875, precisão 0,2137, F1 0,3361.

### Como defender uma precisão de 21%

Não é um defeito, é a política. Com base rate de 6,68%, um corte em 0,08 é deliberadamente
conservador: captura 78,75% dos inadimplentes ao custo de recusar 5.811 bons pagadores.

A pergunta certa não é "por que a precisão é baixa" e sim "qual dos dois erros custa
mais". Um falso negativo é uma perda de crédito inteira; um falso positivo é margem
perdida em um cliente. Enquanto a razão de custos favorecer o primeiro, o corte está
certo. Mover o threshold move os dois números em direções opostas — é um botão de política,
não de modelo.

### Por que a curva de calibração usa bins por quantil

10 bins **por quantil**, não de largura igual. Com esta base rate, bins de largura igual
ficam quase vazios na faixa CRITICAL, e a curva vira ruído nas pontas.

### Por que o K-Fold não é o número oficial

O Stratified K-Fold roda sobre o **train** com finalidade exclusiva de medir a variância do
ROC-AUC (RF-04). Não seleciona hiperparâmetros e não produz o número do gate — esse vem do
test held-out, que nada tocou. O desvio de 0,0027 diz que o 0,8680 não é sorte de partição.

---

## Etapa 7 — Persistência e proveniência

**Onde:** `TrainingService._persist`.

| Arquivo | Conteúdo |
| --- | --- |
| `model.joblib` | modelo calibrado, booster e nomes ordenados de features |
| `pipeline.joblib` | transformer ajustado — medianas, caps, posições de coluna |
| `metadata.json` | proveniência da execução mais recente |
| `history.jsonl` | uma linha por execução, append-only |

`metadata.json` grava `dataset_sha256`, `git_commit`, `random_seed`, `library_versions`,
hiperparâmetros efetivos e todas as métricas.

### Por que isso importa

Sem esse registro não há como saber a que dado um `model.joblib` corresponde. Com ele, o
treino é determinístico dado seed e hash, então **uma linha do `history.jsonl` basta para
reconstruir qualquer modelo antigo** — por isso `metadata.json` pode ser sobrescrito a
cada treino sem perder o rastro.

`hyperparameters()` expõe `class_reweighting: None` explicitamente. A ausência de
reponderação fica gravada no artefato, não apenas em documento.

`models/` é gitignored: o rastro vive no commit, não no binário.

---

## Etapa 8 — Inferência

**Onde:** `src/services/scoring_service.py`.
**O que faz:** dicionário de um tomador entra, `CreditDecision` sai.

```
PD → RiskBand → aprovação
```

| Banda | Faixa de PD | Decisão |
| --- | --- | --- |
| `LOW` | < 3% | aprova |
| `MODERATE` | 3% a 8% | aprova |
| `HIGH` | 8% a 20% | recusa |
| `CRITICAL` | >= 20% | recusa |

Os cortes são **absolutos** sobre o PD calibrado, não quantis da população. Só fazem
sentido porque a Etapa 5 existe — sem calibração, "8%" não significa nada estável, e é
exatamente por isso que a proibição do `scale_pos_weight` é uma regra e não uma
preferência.

`APPROVAL_THRESHOLD = 0.08` vive como constante única em `src/domain/entities.py`.

### Latência

O teto é 10 ms de p95 (RF-06); a medição mais recente publicada no README está em 6,30 ms
de p95 e 4,14 ms de p50 sobre 1.000 chamadas consecutivas. Duas decisões sustentam isso:

- **Artefatos carregados uma única vez.** O orçamento pressupõe modelo e pipeline já em
  memória; carregar por chamada estoura em uma ordem de grandeza.
- **`n_jobs=1` no booster no caminho de score.** Com uma única linha, o overhead de
  sincronização entre threads domina o tempo de predição. O treino já aconteceu e manteve
  o paralelismo.

A medida varia com a máquina — o número que vale é o gate no teste, não o valor
histórico em documento.

---

## O que garante que nada disso apodrece

Os gates não são números em relatório — são asserções na suíte:

```python
assert report.metrics["roc_auc"] >= 0.80
assert report.metrics["mean_pd_gap"] <= 0.01
assert p95 < 0.010
```

O gate de calibração foi verificado por mutação: o limite foi baixado para `1e-7`,
confirmou-se que o teste efetivamente falha, e o valor foi restaurado. Um gate que nunca
falhou não é um gate.

**Não afrouxe a tolerância desses testes para fazê-los passar** — a tolerância é o
requisito.

---

## Perguntas que este projeto responde "não" e por quê

| Pergunta | Resposta | Motivo |
| --- | --- | --- |
| Por que não waterfall completo de SHAP por tomador? | Simplificado para Adverse Action | O modelo entrega Adverse Action Reasons (TreeSHAP nativo) em inferência rápida; gráficos visuais completos pertencem a interfaces analíticas |
| Por que não busca bayesiana de hiperparâmetros? | Fora de escopo | Ganho de terceira decimal contra risco de vazar o test |
| Por que não uma API REST? | Fora de escopo | O MVP opera por CLI; sem API, um Dockerfile da aplicação seria teatro |
| Por que não bater 0,87+? | Recusado | O teto público do GMSC é ~0,869; buscar isso significaria otimizar contra o test, contradizendo a disciplina do próprio projeto |
| Por que não monitoramento de drift? | Fase posterior | Exige tráfego de produção que não existe |
