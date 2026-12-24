# CreditRisk ML

Estima a probabilidade de inadimplência (PD) de um tomador de crédito e transforma esse número em aprovar ou recusar, com os fatores que mais pesaram. Usa o dataset público [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), do Kaggle.

É um projeto de estudo, sem uso em produção. O foco está em dois erros comuns em modelos de crédito:

- **Vazamento de dados:** calcular mediana ou corte de outlier antes de separar treino e teste.
- **PD sem calibração:** um modelo que só ordena bem não permite dizer que `PD = 0,08` significa 8 inadimplentes em cada 100.

## Resultados

Teste com 30.000 tomadores (20% dos dados, estratificado, `seed=42`), com scikit-learn 1.10.0 e XGBoost 3.5.0:

| Métrica | Valor |
| --- | --- |
| ROC-AUC | 0,868 |
| ROC-AUC, validação cruzada de 5 folds no treino | 0,863 ± 0,003 |
| KS | 0,579 |
| Brier | 0,049 |
| Diferença entre PD médio e inadimplência observada | 0,03 ponto percentual |

Recusando quem tem PD de 8% ou mais:

|  | Previsto adimplente | Previsto inadimplente |
| --- | ---: | ---: |
| **Adimplente** | 22.250 | 5.745 |
| **Inadimplente** | 432 | 1.573 |

O corte pega 78% dos inadimplentes, mas só 21% dos recusados eram de fato inadimplentes. Ele foi fixado à mão; escolher o melhor corte exigiria saber quanto custa cada tipo de erro.

Avaliar um tomador leva 4,2 ms na mediana e 5,8 ms no p95, medidos em mil chamadas em um Mac com processador Intel (`pytest -m latency -s`). Com a máquina ocupada, o p95 já passou de 20 ms.

As métricas do modelo vêm de `models/metadata.json`, gravado pelo comando de treino abaixo. Outras versões das bibliotecas mudam a terceira ou quarta casa decimal.

## Como rodar

Requer Python 3.10 ou superior.

```bash
git clone https://github.com/rafaelcaetite/credit-risk-ml.git
cd credit-risk-ml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

O dataset não é redistribuído aqui. Para baixar, aceite as regras da competição no Kaggle e use a CLI deles:

```bash
kaggle competitions download -c GiveMeSomeCredit -p data/
unzip data/GiveMeSomeCredit.zip -d data/
```

Treinar e avaliar um tomador:

```bash
python -m src.cli train

python -m src.cli score --id tomador-risco --age 28 --income 2500 \
  --debt-ratio 0.85 --utilization 0.95 --late-90 2 --late-30-59 3
```

```text
Tomador: tomador-risco
ProbabilityOfDefault: 0.6207
RiskBand: CRITICAL
Decisao: REJECT
Fatores determinantes (Adverse Action): TotalDelinquencies, RevolvingUtilizationOfUnsecuredLines, DebtRatio
```

Sem o CSV, `train` usa um gerador sintético e avisa no relatório. Isso serve para testar o código; o AUC obtido assim não diz nada sobre o modelo.

### Postgres

O treino também pode ler de uma tabela:

```bash
pip install -e ".[postgres]"
docker compose up -d
export CREDIT_DB_DSN="postgresql://credito:dev@localhost:5432/risco"
psql "$CREDIT_DB_DSN" -c "\copy gmsc_borrowers FROM 'data/cs-training.csv' WITH (FORMAT csv, HEADER true, NULL 'NA')"
python -m src.cli train --source postgres
```

`sql/002_analytics.sql` tem consultas para explorar os dados, como inadimplência por faixa etária e por decil de uso do limite.

## Organização

```text
src/domain/     regras de crédito: faixas de risco e corte de aprovação
src/ports/      interfaces de carga, features, modelo e avaliação
src/adapters/   implementações com pandas, XGBoost, scikit-learn e Postgres
src/services/   treino e scoring
src/cli.py      comandos train e score
```

## Decisões

- **Split antes de qualquer ajuste.** Medianas e cortes no percentil 99 são aprendidos só no treino (`credit_feature_transformer.py`).
- **Códigos 96 e 98 viram zero.** Nas colunas de atraso do dataset eles são códigos de erro, não contagens.
- **Sem `scale_pos_weight`.** Reponderar as classes empurra as probabilidades para cima e estraga a calibração. O desbalanceamento é tratado no corte de decisão ([ADR 0002](docs/adr/0002-proibicao-de-scale-pos-weight-em-favor-de-calibracao.md)).
- **Calibração isotônica em um pedaço separado do treino.** Com `cv=5` seriam cinco modelos para rodar a cada predição.
- **Fatores por TreeSHAP nativo do XGBoost.** Evita a dependência do pacote `shap`.

As escolhas do dataset e do Postgres estão em [docs/adr](docs/adr).

## Limitações

- Hiperparâmetros fixos, sem busca.
- Os fatores explicam o XGBoost antes da calibração isotônica. A ordem deles é útil, mas os valores não somam a PD final.
- O dataset é antigo, de outro país e sem data por registro, então não dá para testar o modelo em um período posterior ao do treino.
- `age` é uma das variáveis. Um uso real precisaria avaliar discriminação e a legislação antes de decidir com ela.
- Não há API nem monitoramento.

## Testes

```bash
pytest                    # suíte normal
pytest -m latency -s      # mil chamadas de scoring, p95 abaixo de 10 ms
```

O teste com o dataset real, que exige AUC de pelo menos 0,80 e diferença de calibração de até 1 ponto percentual, só roda se o CSV estiver em `data/`. O de latência fica fora da suíte normal porque depende de a máquina estar ociosa.
