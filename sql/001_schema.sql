-- Tabela de tomadores do Give Me Some Credit (GMSC).
--
-- Os nomes de coluna sao mantidos identicos aos do CSV original, entre aspas.
-- Sao camelCase e um deles carrega hifen ("NumberOfTime30-59DaysPastDueNotWorse"),
-- entao sem aspas o Postgres rebaixaria tudo para minusculas e o hifen viraria
-- subtracao. O preco de renomear seria uma camada de traducao entre o banco e o
-- schema do dataset; manter os nomes originais elimina essa camada inteira.

DROP TABLE IF EXISTS gmsc_borrowers;

CREATE TABLE gmsc_borrowers (
    borrower_id                                  bigint PRIMARY KEY,
    "RevolvingUtilizationOfUnsecuredLines"       double precision NOT NULL,
    "age"                                        integer          NOT NULL,
    "NumberOfTime30-59DaysPastDueNotWorse"       integer          NOT NULL,
    "DebtRatio"                                  double precision NOT NULL,
    -- Nullable de proposito: o GMSC tem ~29.700 rendas ausentes e ~3.900
    -- dependentes ausentes. Preencher com 0 aqui seria imputar no banco, longe
    -- do split de treino -- exatamente o data leakage que o projeto proibe.
    -- A imputacao por mediana pertence ao CreditFeatureTransformer, que so ve
    -- o conjunto train.
    "MonthlyIncome"                              double precision,
    "NumberOfOpenCreditLinesAndLoans"            integer          NOT NULL,
    "NumberOfTimes90DaysLate"                    integer          NOT NULL,
    "NumberRealEstateLoansOrLines"               integer          NOT NULL,
    "NumberOfTime60-89DaysPastDueNotWorse"       integer          NOT NULL,
    "NumberOfDependents"                         double precision,
    "SeriousDlqin2yrs"                           smallint         NOT NULL
        CHECK ("SeriousDlqin2yrs" IN (0, 1))
);

COMMENT ON TABLE gmsc_borrowers IS
    'Kaggle Give Me Some Credit: 150k tomadores, alvo observado em 24 meses.';

COMMENT ON COLUMN gmsc_borrowers."SeriousDlqin2yrs" IS
    'ALVO. Evento FUTURO (24 meses apos o score). Nunca usar como feature.';

COMMENT ON COLUMN gmsc_borrowers."NumberOfTimes90DaysLate" IS
    'FEATURE. Evento PASSADO. Nao confundir com o alvo: mesmo tipo de evento, janela temporal oposta.';

-- Carga do CSV original. O cabecalho do arquivo comeca com uma coluna sem nome
-- (o indice), que casa com borrower_id na ordem posicional do COPY.
--
--   \copy gmsc_borrowers FROM 'data/cs-training.csv' WITH (FORMAT csv, HEADER true, NULL 'NA')
--
-- NULL 'NA' importa: o GMSC grava ausencia como a string NA, e sem essa opcao
-- o COPY aborta na primeira renda faltante.

-- Indice para as consultas analiticas por banda de risco e por renda.
CREATE INDEX gmsc_borrowers_target_idx ON gmsc_borrowers ("SeriousDlqin2yrs");
