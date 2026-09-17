# 0001 — Give Me Some Credit como dataset base

Status: aceito
Data: 2026-09-03

## Contexto

O MVP precisa de um dataset público de risco de crédito com rótulo de inadimplência
para treinar e avaliar o modelo de Probability of Default. Os dois candidatos naturais
são o *Give Me Some Credit* (GMSC, Kaggle, ~150 mil linhas) e o *Home Credit Default
Risk* (Kaggle, sete tabelas relacionadas).

O RF-06 fixa um teto de p95 de 10ms para `score_borrower()`. Esse número não é
decorativo: define se o serviço pode ser chamado de forma síncrona dentro de um fluxo
de originação de crédito ou se precisa virar um job assíncrono, o que muda a arquitetura
inteira do consumidor.

## Decisão

Adotamos o GMSC como dataset base do MVP.

## Consequências

O GMSC é uma tabela plana: uma linha por tomador, dez colunas de features, um alvo
binário. O que o modelo consome em treino é exatamente o que o `ScoringService` recebe
em inferência — um dicionário de dez campos — e a engenharia de atributos se resume a
imputação, capping e duas colunas derivadas, tudo aritmética vetorizada sobre um array.
É por isso que o p95 medido fica em 3,76ms.

O Home Credit é mais rico e mais próximo de um ambiente de produção real, mas seu sinal
vive em agregações sobre `bureau`, `previous_application`, `installments_payments` e
outras tabelas de histórico. Servir esse modelo em tempo real exigiria, por chamada,
consultar e agregar o histórico do tomador — na prática, um feature store online com
materialização prévia. Isso é infraestrutura legítima e provavelmente necessária num
sistema maduro, mas está fora do escopo de um MVP e é incompatível com o orçamento de
latência do RF-06.

Aceitamos, em troca, um teto de qualidade mais baixo. O GMSC não tem histórico de bureau
nem sinal de comportamento transacional, então o ROC-AUC realista fica na faixa de 0,80 a
0,87 — que é justamente onde o gate de 0,80 foi colocado. Um salto material de performance
preditiva exigiria trocar de dataset, e essa troca traz junto o feature store.

O gerador sintético de fallback replica o schema do GMSC exatamente, incluindo a taxa
base de ~7% do RF-01, para que o caminho de código exercitado em CI seja o mesmo do
dataset real.

## Alternativas consideradas

- **Home Credit Default Risk** — rejeitado pelo custo de engenharia de atributos em tempo
  de inferência, conforme acima.
- **Dados sintéticos como fonte primária** — rejeitado: não sustenta o gate de ROC-AUC do
  RF-05, já que a AUC alcançável é uma propriedade do gerador, não do modelo. Fica como
  fallback de CI, sempre marcado com `is_synthetic` no relatório e no `metadata.json`.
