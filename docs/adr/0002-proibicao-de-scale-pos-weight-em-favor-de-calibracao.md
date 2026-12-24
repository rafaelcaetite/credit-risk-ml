# 0002: Proibição de `scale_pos_weight` em favor de calibração pós-treino

Status: aceito
Data: 2026-09-03

## Contexto

O alvo do GMSC é desbalanceado: cerca de 7% dos tomadores inadimplem. A reação
convencional a um alvo raro em XGBoost é ligar `scale_pos_weight` (ou `class_weight`),
e ela vai ser sugerida de novo por qualquer pessoa que abra este repo sem contexto.

Isso quebraria o produto, e o motivo não é óbvio olhando só para as métricas.

Neste sistema o `ProbabilityOfDefault` não é um score de ordenação. Ele tem significado
absoluto: os cortes de `RiskBand` e o `APPROVAL_THRESHOLD` de 0,08 são valores fixos de
política de crédito, e o número só serve para calcular perda esperada se for uma
probabilidade de verdade. Uma probabilidade de 10% precisa significar que 1 em cada 10 tomadores
daquele grupo realmente inadimple.

`scale_pos_weight` otimiza uma função de perda reponderada. As probabilidades que saem
dela são probabilidades sob a distribuição reponderada, não sob a real, empurradas para
cima e em direção aos extremos. O ROC-AUC não muda, porque ordenação é invariante a
transformações monotônicas: as métricas de discriminação passam limpas enquanto todo
tomador acima do corte de 0,08 é mal classificado. É um modo de falha silencioso, que só
aparece na curva de calibração e na comparação entre PD médio predito e taxa observada.

## Decisão

Nenhuma reponderação de classe no código: sem `scale_pos_weight`, sem `class_weight`,
sem `sample_weight` derivado de frequência de classe.

O desbalanceamento é endereçado onde ele pertence, no threshold de decisão. O
`APPROVAL_THRESHOLD` fica em 0,08, um parâmetro de política, e não nos pesos de treino.

Sobre isso aplicamos calibração isotônica explícita. O conjunto train recebido pelo
adapter é dividido 80/20 de forma estratificada: o `XGBClassifier` ajusta nos 80%, e a
regressão isotônica ajusta nos 20% restantes, que o booster nunca viu, via
`CalibratedClassifierCV(FrozenEstimator(booster), method='isotonic')`. O conjunto test
não participa de nenhuma das duas etapas. O objeto calibrado é o que é serializado e
servido.

Remover a reponderação elimina uma fonte de distorção; a etapa isotônica corrige o viés
que o próprio boosting introduz por conta própria.

## Consequências

A escolha de holdout em vez de cross-fitting (`cv=5`) vem do teto de latência: com
`cv=5` o `CalibratedClassifierCV` guarda cinco boosters e roda os cinco a cada predição,
multiplicando por cinco o custo de inferência. O número absoluto varia com
a máquina; `pytest -m latency -s` mede na sua.

O preço do holdout é que a isotônica ajusta sobre 20% do train em vez de sobre todo ele,
o que a deixa mais ruidosa em amostras pequenas. Em datasets muito pequenos essa variância
aparece: foi por isso que a fixture de teste do adapter precisou de 4.000 linhas, não 600:
com 600 linhas e 7% de taxa base sobram uns 16 positivos para ajustar a isotônica.

`cv='prefit'` foi removido do scikit-learn na versão 1.6; a forma atual é
`sklearn.frozen.FrozenEstimator`.

O `hyperparameters()` do adapter expõe `class_reweighting: None` explicitamente, e ele vai
para o `metadata.json` de cada execução. A ausência de reponderação fica gravada
no artefato, não apenas neste documento.

## Como isso é fiscalizado

O teste com o dataset real compara o PD médio predito com a taxa de default observada no conjunto test
e exige diferença de no máximo 1 ponto percentual. O teste
`test_pd_medio_proximo_da_taxa_de_default` em `tests/test_model_adapter.py` é a mesma
verificação em escala reduzida. Reintroduzir reponderação de classe ou remover a etapa
isotônica derruba os dois. A tolerância é o requisito e não
deve ser afrouxada para o teste passar.
