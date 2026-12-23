"""Salva as transações geradas em um banco de dados SQLite local.

Na vida real, transações de um banco ou de uma loja não ficam em um
arquivo CSV: ficam em um banco de dados, e a análise começa com
consultas SQL. Este script faz exatamente essa parte do pipeline:
pega as mesmas 10.000 transações sintéticas do `gerar_dados.py`
(seed 42) e grava tudo na tabela `transacoes` do arquivo
`dados/transacoes.db`.

Como usar:
    python banco_dados.py
"""

import sqlite3
from pathlib import Path

from gerar_dados import gerar_transacoes

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "dados" / "transacoes.db"

CRIAR_TABELA = """
CREATE TABLE IF NOT EXISTS transacoes (
    id                  INTEGER PRIMARY KEY,
    valor               REAL    NOT NULL,
    hora                INTEGER NOT NULL,
    dia_semana          INTEGER NOT NULL,
    online              INTEGER NOT NULL,
    pais_estrangeiro    INTEGER NOT NULL,
    dispositivo_novo    INTEGER NOT NULL,
    distancia_km        REAL    NOT NULL,
    tentativas_falhas_24h INTEGER NOT NULL,
    idade_conta_dias    INTEGER NOT NULL,
    valor_medio_30d     REAL    NOT NULL,
    fraude              INTEGER NOT NULL
);
"""

COLUNAS = [
    "valor",
    "hora",
    "dia_semana",
    "online",
    "pais_estrangeiro",
    "dispositivo_novo",
    "distancia_km",
    "tentativas_falhas_24h",
    "idade_conta_dias",
    "valor_medio_30d",
    "fraude",
]


def criar_banco(db_path=DB_PATH):
    """Gera as transações e grava todas no banco SQLite. Recria a tabela."""
    df = gerar_transacoes()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS transacoes")
        conn.execute(CRIAR_TABELA)
        conn.executemany(
            f"INSERT INTO transacoes ({', '.join(COLUNAS)}) "
            f"VALUES ({', '.join('?' * len(COLUNAS))})",
            df[COLUNAS].itertuples(index=False, name=None),
        )
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM transacoes").fetchone()[0]
        fraudes = conn.execute(
            "SELECT COUNT(*) FROM transacoes WHERE fraude = 1"
        ).fetchone()[0]
    return total, fraudes


if __name__ == "__main__":
    total, fraudes = criar_banco()
    print(f"Banco criado: {DB_PATH}")
    print(f"Transações salvas: {total}")
    print(f"Fraudes: {fraudes} ({fraudes / total * 100:.2f}%)")
    print(f"Legítimas: {total - fraudes}")
