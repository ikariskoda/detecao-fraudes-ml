"""Consultas SQL sobre o banco de transações (`dados/transacoes.db`).

Antes de treinar qualquer modelo, o primeiro passo de um analista de
dados é entender os dados com SQL: quantas fraudes existem, onde elas
se concentram e o que diferencia uma fraude de uma compra normal. As
respostas dessas 6 consultas foram usadas para desenhar os dois perfis
de transação do gerador de dados e para interpretar o resultado do
modelo.

Como usar:
    python banco_dados.py    # cria o banco, se ainda não existir
    python consultas_sql.py  # roda as consultas e imprime os resultados
"""

import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "dados" / "transacoes.db"


def imprimir(titulo, colunas, linhas, formato=None):
    print(f"\n== {titulo} ==")
    print(" | ".join(colunas))
    print("-" * 60)
    for linha in linhas:
        if formato:
            print(" | ".join(f(linha) for f in formato))
        else:
            print(" | ".join(str(v) for v in linha))


def consulta_1_taxa_fraude_por_faixa_de_valor(conn):
    """1. Taxa de fraude por faixa de valor da compra."""
    linhas = conn.execute(
        """
        SELECT
            CASE
                WHEN valor < 100 THEN 'menos de R$ 100'
                WHEN valor < 500 THEN 'R$ 100 a R$ 499'
                WHEN valor < 1000 THEN 'R$ 500 a R$ 999'
                ELSE 'R$ 1.000 ou mais'
            END AS faixa_valor,
            COUNT(*) AS total,
            SUM(fraude) AS fraudes,
            ROUND(100.0 * SUM(fraude) / COUNT(*), 2) AS taxa_fraude_pct
        FROM transacoes
        GROUP BY faixa_valor
        ORDER BY MIN(valor)
        """
    ).fetchall()
    imprimir(
        "1. Taxa de fraude por faixa de valor",
        ["Faixa de valor", "Total", "Fraudes", "Taxa de fraude (%)"],
        linhas,
    )


def consulta_2_fraudes_por_pais(conn):
    """2. Fraudes em compras no Brasil vs. no exterior."""
    linhas = conn.execute(
        """
        SELECT
            CASE WHEN pais_estrangeiro = 1 THEN 'exterior' ELSE 'Brasil' END AS pais,
            COUNT(*) AS total,
            SUM(fraude) AS fraudes,
            ROUND(100.0 * SUM(fraude) / COUNT(*), 2) AS taxa_fraude_pct
        FROM transacoes
        GROUP BY pais_estrangeiro
        ORDER BY taxa_fraude_pct DESC
        """
    ).fetchall()
    imprimir(
        "2. Fraudes por país (Brasil vs. exterior)",
        ["País", "Total", "Fraudes", "Taxa de fraude (%)"],
        linhas,
    )


def consulta_3_valor_medio_fraude_vs_legitima(conn):
    """3. Valor médio das transações fraudulentas vs. legítimas."""
    linhas = conn.execute(
        """
        SELECT
            CASE WHEN fraude = 1 THEN 'fraudulenta' ELSE 'legítima' END AS tipo,
            COUNT(*) AS total,
            ROUND(AVG(valor), 2) AS valor_medio,
            ROUND(MIN(valor), 2) AS valor_minimo,
            ROUND(MAX(valor), 2) AS valor_maximo
        FROM transacoes
        GROUP BY fraude
        """
    ).fetchall()
    imprimir(
        "3. Valor médio: transações fraudulentas vs. legítimas",
        ["Tipo", "Total", "Valor médio (R$)", "Mínimo (R$)", "Máximo (R$)"],
        linhas,
    )


def consulta_4_fraudes_por_hora(conn):
    """4. Fraudes por hora do dia (as 5 horas com mais fraudes)."""
    linhas = conn.execute(
        """
        SELECT
            hora,
            COUNT(*) AS total,
            SUM(fraude) AS fraudes,
            ROUND(100.0 * SUM(fraude) / COUNT(*), 2) AS taxa_fraude_pct
        FROM transacoes
        GROUP BY hora
        ORDER BY fraudes DESC, taxa_fraude_pct DESC
        LIMIT 5
        """
    ).fetchall()
    imprimir(
        "4. As 5 horas do dia com mais fraudes",
        ["Hora", "Total", "Fraudes", "Taxa de fraude (%)"],
        linhas,
    )


def consulta_5_tentativas_falhas(conn):
    """5. Tentativas falhas: o que acontece quando há 3 ou mais em 24h."""
    linhas = conn.execute(
        """
        SELECT
            CASE
                WHEN tentativas_falhas_24h = 0 THEN '0 tentativas'
                WHEN tentativas_falhas_24h <= 2 THEN '1 a 2 tentativas'
                ELSE '3 ou mais tentativas'
            END AS tentativas_falhas,
            COUNT(*) AS total,
            SUM(fraude) AS fraudes,
            ROUND(100.0 * SUM(fraude) / COUNT(*), 2) AS taxa_fraude_pct
        FROM transacoes
        GROUP BY tentativas_falhas
        ORDER BY MIN(tentativas_falhas_24h)
        """
    ).fetchall()
    imprimir(
        "5. Taxa de fraude por tentativas falhas nas últimas 24h",
        ["Tentativas falhas", "Total", "Fraudes", "Taxa de fraude (%)"],
        linhas,
    )


def consulta_6_conta_nova_vs_antiga(conn):
    """6. Idade da conta: transações de contas novas vs. contas antigas."""
    linhas = conn.execute(
        """
        SELECT
            CASE
                WHEN idade_conta_dias < 90 THEN 'conta nova (menos de 90 dias)'
                ELSE 'conta antiga (90 dias ou mais)'
            END AS idade_conta,
            COUNT(*) AS total,
            SUM(fraude) AS fraudes,
            ROUND(100.0 * SUM(fraude) / COUNT(*), 2) AS taxa_fraude_pct,
            ROUND(AVG(idade_conta_dias), 0) AS idade_media_dias
        FROM transacoes
        GROUP BY idade_conta
        ORDER BY taxa_fraude_pct DESC
        """
    ).fetchall()
    imprimir(
        "6. Taxa de fraude por idade da conta",
        ["Idade da conta", "Total", "Fraudes", "Taxa de fraude (%)", "Idade média (dias)"],
        linhas,
    )


def main():
    if not DB_PATH.exists():
        print(f"Banco não encontrado em {DB_PATH}. Criando agora...")
        from banco_dados import criar_banco

        criar_banco()
    with sqlite3.connect(DB_PATH) as conn:
        consulta_1_taxa_fraude_por_faixa_de_valor(conn)
        consulta_2_fraudes_por_pais(conn)
        consulta_3_valor_medio_fraude_vs_legitima(conn)
        consulta_4_fraudes_por_hora(conn)
        consulta_5_tentativas_falhas(conn)
        consulta_6_conta_nova_vs_antiga(conn)


if __name__ == "__main__":
    main()
