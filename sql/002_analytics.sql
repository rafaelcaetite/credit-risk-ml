-- Consultas de perfilamento do GMSC.
--
-- Rodam antes do treino e existem para responder o que o modelo nao responde:
-- se o dado tem o sinal que se espera dele, e onde ele esta quebrado.


-- 1. Base rate e completude, uma linha.
--
-- A taxa de default aqui e o prior que o modelo vai aprender. Se ela nao bater
-- com o `mean_pd_gap` medido depois, ou o split ou a calibracao estao errados.
SELECT
    count(*)                                                    AS tomadores,
    sum("SeriousDlqin2yrs")                                     AS inadimplentes,
    round(avg("SeriousDlqin2yrs")::numeric * 100, 2)            AS taxa_default_pct,
    count(*) FILTER (WHERE "MonthlyIncome" IS NULL)             AS renda_nula,
    count(*) FILTER (WHERE "NumberOfDependents" IS NULL)        AS dependentes_nulos
FROM gmsc_borrowers;


-- 2. Codigos sentinela nas colunas de atraso.
--
-- 96 e 98 nao sao contagens, sao codigos de erro do dataset. Tratados como
-- numeros, algumas centenas de linhas dominam a feature TotalDelinquencies e
-- distorcem o modelo inteiro. Esta consulta torna a armadilha visivel antes de
-- ela custar caro.
WITH atrasos AS (
    SELECT 'NumberOfTime30-59DaysPastDueNotWorse' AS coluna,
           "NumberOfTime30-59DaysPastDueNotWorse" AS valor,
           "SeriousDlqin2yrs"                     AS alvo
    FROM gmsc_borrowers
    UNION ALL
    SELECT 'NumberOfTime60-89DaysPastDueNotWorse',
           "NumberOfTime60-89DaysPastDueNotWorse",
           "SeriousDlqin2yrs"
    FROM gmsc_borrowers
    UNION ALL
    SELECT 'NumberOfTimes90DaysLate',
           "NumberOfTimes90DaysLate",
           "SeriousDlqin2yrs"
    FROM gmsc_borrowers
)
SELECT
    coluna,
    count(*)                            AS linhas_afetadas,
    round(avg(alvo)::numeric * 100, 2)  AS taxa_default_pct
FROM atrasos
WHERE valor IN (96, 98)
GROUP BY coluna
ORDER BY coluna;


-- 3. Taxa de default por decil de utilizacao de credito rotativo.
--
-- NTILE particiona a populacao em dez faixas de tamanho igual. Se a utilizacao
-- carrega o sinal que a importancia global sugere, a taxa de default sobe de
-- forma monotona do decil 1 ao 10.
WITH decis AS (
    SELECT
        ntile(10) OVER (ORDER BY "RevolvingUtilizationOfUnsecuredLines") AS decil,
        "RevolvingUtilizationOfUnsecuredLines"                           AS utilizacao,
        "SeriousDlqin2yrs"                                               AS alvo
    FROM gmsc_borrowers
)
SELECT
    decil,
    count(*)                            AS tomadores,
    round(min(utilizacao)::numeric, 4)  AS utilizacao_min,
    round(max(utilizacao)::numeric, 4)  AS utilizacao_max,
    round(avg(alvo)::numeric * 100, 2)  AS taxa_default_pct
FROM decis
GROUP BY decil
ORDER BY decil;


-- 4. Taxa de default por faixa etaria de dez anos.
--
-- Idade e a feature continua de menor importancia no modelo, e esta consulta
-- mostra por que: o gradiente existe, mas e raso comparado ao dos atrasos.
WITH faixas AS (
    SELECT
        least("age" / 10 * 10, 80)  AS piso,
        "SeriousDlqin2yrs"          AS alvo
    FROM gmsc_borrowers
)
SELECT
    CASE WHEN piso = 80 THEN '80+'
         ELSE piso::text || '-' || (piso + 9)::text
    END                                 AS faixa_etaria,
    count(*)                            AS tomadores,
    round(avg(alvo)::numeric * 100, 2)  AS taxa_default_pct
FROM faixas
GROUP BY piso
ORDER BY piso;


-- 5. Taxa de default por quartil de renda, ignorando as rendas ausentes.
--
-- O filtro NOT NULL e deliberado: a pergunta aqui e sobre quem declarou renda.
-- Imputar antes de perfilar responderia sobre a mediana, nao sobre a populacao.
WITH com_renda AS (
    SELECT
        ntile(4) OVER (ORDER BY "MonthlyIncome") AS quartil,
        "MonthlyIncome"                          AS renda,
        "SeriousDlqin2yrs"                       AS alvo
    FROM gmsc_borrowers
    WHERE "MonthlyIncome" IS NOT NULL
)
SELECT
    quartil,
    count(*)                            AS tomadores,
    round(min(renda)::numeric, 2)       AS renda_min,
    round(max(renda)::numeric, 2)       AS renda_max,
    round(avg(alvo)::numeric * 100, 2)  AS taxa_default_pct
FROM com_renda
GROUP BY quartil
ORDER BY quartil;


-- 6. Renda ausente e um sinal, nao apenas um buraco.
--
-- Se as duas taxas divergirem, a ausencia carrega informacao, e imputar pela
-- mediana apaga essa informacao. E o argumento para uma feature indicadora de
-- ausencia: decisao de modelagem, registrada aqui como evidencia.
SELECT
    "MonthlyIncome" IS NULL                           AS renda_ausente,
    count(*)                                          AS tomadores,
    round(avg("SeriousDlqin2yrs")::numeric * 100, 2)  AS taxa_default_pct
FROM gmsc_borrowers
GROUP BY renda_ausente
ORDER BY renda_ausente;
