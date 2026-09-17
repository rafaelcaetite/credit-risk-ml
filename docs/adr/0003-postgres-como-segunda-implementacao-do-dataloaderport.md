# 0003 — Postgres como segunda implementação do `DataLoaderPort`

Status: aceito
Data: 2026-09-03

## Contexto

O MVP definiu quatro ports e entregou exatamente um adapter para cada. Isso deixou o
`DataLoaderPort` numa posição desconfortável: um contrato com uma única implementação
não é um seam, é uma indireção. A arquitetura hexagonal era uma afirmação do README, não
um fato verificável — ninguém tinha trocado a origem dos dados para descobrir se o resto
do pipeline realmente não se importava.

O `KaggleCreditLoader` também acumulava duas responsabilidades que não são a mesma coisa:
ler um CSV e saber qual é o schema do GMSC. A segunda descreve o *dataset*, não a origem
dele.

## Decisão

Um segundo adapter, `PostgresCreditLoader`, carregando o mesmo dataset de uma tabela
`gmsc_borrowers`. Entrega a mesma tupla `(X, y)` e passa pela mesma validação de schema.

A definição do schema saiu para `src/adapters/data/gmsc_schema.py`, fora dos dois
adapters. Duplicar a validação em cada um deixaria os dois divergirem no primeiro ajuste,
e um adapter importando o outro seria um acoplamento pior do que o problema.

A seleção de origem vive só em `src/cli.py`, atrás de `--source csv|postgres`. É o único
ponto do sistema que sabe quais adapters existem.

### Reprodutibilidade sobre uma tabela

O RNF-03 foi escrito assumindo um arquivo, e duas premissas dele quebram contra um banco:

**Ordem.** Um `SELECT` sem `ORDER BY` não tem ordem garantida — o mesmo banco devolve as
mesmas linhas em ordens diferentes conforme plano, vacuum e paralelismo. Com a ordem
diferente, o `train_test_split` de seed fixa produz uma partição diferente, e a
reprodutibilidade morre sem emitir erro nenhum. A query ordena por `borrower_id`.

**Hash.** `_dataset_hash` lia bytes de um caminho. Uma tabela não tem arquivo, e
`Path(dsn).read_bytes()` estouraria. O adapter publica um `dataset_sha256` do conteúdo
efetivamente carregado. Isso é melhor do que o hash de arquivo, e não uma concessão:
identifica o dado que treinou o modelo, e não o lugar de onde ele veio.

**Credencial.** Um DSN carrega senha e o `metadata.json` vai para o disco e para o git.
O `TrainingService` grava o rótulo que o loader publica — `postgresql://host/banco#tabela`
— e nunca o DSN.

Os três pontos entram por `getattr` opcional (`source_label`, `dataset_sha256`),
espelhando o `is_synthetic` que o service já consultava assim. O `KaggleCreditLoader` não
expõe nenhum dos dois, então o caminho CSV segue idêntico ao que era.

### Identificadores na query

Nome de tabela e de coluna não podem entrar por placeholder de driver — placeholder liga
valor. Eles entram por interpolação, e por isso passam por uma allowlist
(`^[A-Za-z_][A-Za-z0-9_]*$`) no construtor. Sem ela, o parâmetro `table` é uma injeção de
SQL de manual.

### `psycopg` como extra

O CSV continua sendo o caminho padrão e não deve exigir driver de banco. `psycopg` é um
extra (`pip install -e ".[postgres]"`) e o import acontece dentro da função de conexão,
não no topo do módulo.

## Consequências

Os testes do adapter injetam a conexão. O que precisa ser garantido ali é o contrato — a
query emitida, a validação de schema, o mapeamento de erro, a rejeição de identificador,
o rótulo sem credencial — e nada disso depende de rede. Um teste de integração real
existe e roda apenas com `CREDIT_DB_DSN` definida.

`docker-compose.yml` provisiona o Postgres de desenvolvimento e aplica o
`sql/001_schema.sql` no primeiro boot. Não existe Dockerfile da aplicação: o projeto
expõe uma CLI, e conteinerizar uma CLI não resolve problema nenhum aqui. Quando houver
uma API HTTP, a decisão se reabre.

`MonthlyIncome` e `NumberOfDependents` são nullable na DDL. Preencher no banco seria
imputar longe do split de treino — o leakage que o RNF-02 proíbe. A imputação por mediana
continua no `CreditFeatureTransformer`, que só vê o train.

`sql/002_analytics.sql` traz consultas de perfilamento do dataset. Elas não fazem parte do
pipeline; existem porque respondem o que o modelo não responde — se o dado tem o sinal
esperado e onde ele está quebrado. A consulta dos códigos sentinela 96/98 é a mesma
armadilha documentada no ADR 0001, agora visível antes do treino.

## Como isso é fiscalizado

`tests/test_postgres_loader.py`. Três testes ali são tripwires de decisão, não de
implementação:

- `test_rotulo_de_origem_nao_carrega_credencial` falha se um DSN voltar a vazar para o
  `metadata.json`.
- `test_fingerprint_e_do_conteudo_nao_do_caminho` falha se o hash voltar a depender da
  origem.
- `test_identificador_fora_da_allowlist_e_rejeitado` falha se a allowlist for afrouxada.

`test_query_cita_colunas_e_ordena` fixa o `ORDER BY`. Removê-lo passa em todo o resto da
suíte e quebra a reprodutibilidade em silêncio — é exatamente por isso que ele é afirmado
num teste.
