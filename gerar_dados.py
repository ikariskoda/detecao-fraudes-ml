"""Gera transações sintéticas (fictícias) para treinar o detector de fraudes.

Os dados são 100% inventados, com seed fixa, para que qualquer pessoa
possa rodar o projeto e obter exatamente os mesmos resultados.

Como os dados são gerados: existem dois "perfis" de transação.
- Transação legítima: comportamento normal de um cliente (compra perto
  de casa, no horário comercial, no dispositivo de sempre, valor próximo
  da média dos últimos 30 dias).
- Transação fraudulenta: padrão típico de golpe — valor alto, país
  estrangeiro, dispositivo novo, de madrugada, várias tentativas
  negadas antes, conta recém-criada e valor muito acima do habitual.

Fraude de verdade é rara (aqui, ~3% das transações), e é esse padrão
diferente que o modelo de Machine Learning aprende a reconhecer.
"""

import numpy as np
import pandas as pd

SEED = 42
N_TRANSACOES = 10_000
TAXA_FRAUDE = 0.03


def gerar_transacoes(n=N_TRANSACOES, seed=SEED, taxa_fraude=TAXA_FRAUDE):
    rng = np.random.default_rng(seed)
    n_fraude = int(n * taxa_fraude)
    n_legit = n - n_fraude

    def gerar_legitimas(k):
        return pd.DataFrame(
            {
                "valor": np.round(rng.lognormal(mean=4.0, sigma=0.8, size=k), 2),
                "hora": rng.choice(
                    np.arange(24),
                    size=k,
                    p=np.array([0.01, 0.005, 0.005, 0.005, 0.01, 0.02, 0.03, 0.05,
                                0.07, 0.08, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06,
                                0.06, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01]) / 0.955,
                ),
                "dia_semana": rng.integers(0, 7, size=k),
                "online": rng.binomial(1, 0.40, size=k),
                "pais_estrangeiro": rng.binomial(1, 0.05, size=k),
                "dispositivo_novo": rng.binomial(1, 0.10, size=k),
                "distancia_km": np.round(rng.exponential(scale=20.0, size=k), 1),
                "tentativas_falhas_24h": rng.poisson(lam=0.2, size=k),
                "idade_conta_dias": rng.integers(30, 1825, size=k),
                "valor_medio_30d": np.round(rng.lognormal(mean=3.9, sigma=0.7, size=k), 2),
                "fraude": 0,
            }
        )

    def gerar_fraudes(k):
        valor_medio = np.round(rng.lognormal(mean=3.9, sigma=0.7, size=k), 2)
        return pd.DataFrame(
            {
                # valor bem acima da média habitual do cliente
                "valor": np.round(valor_medio * rng.uniform(2.5, 6.0, size=k), 2),
                "hora": rng.choice(
                    np.arange(24),
                    size=k,
                    p=np.array([0.12, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02, 0.02,
                                0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02,
                                0.02, 0.02, 0.03, 0.04, 0.04, 0.05, 0.06, 0.08]) / 1.06,
                ),
                "dia_semana": rng.integers(0, 7, size=k),
                "online": rng.binomial(1, 0.85, size=k),
                "pais_estrangeiro": rng.binomial(1, 0.60, size=k),
                "dispositivo_novo": rng.binomial(1, 0.70, size=k),
                "distancia_km": np.round(rng.exponential(scale=300.0, size=k), 1),
                "tentativas_falhas_24h": rng.poisson(lam=2.5, size=k),
                "idade_conta_dias": rng.integers(1, 90, size=k),
                "valor_medio_30d": valor_medio,
                "fraude": 1,
            }
        )

    df = pd.concat([gerar_legitimas(n_legit), gerar_fraudes(n_fraude)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # embaralha
    return df


if __name__ == "__main__":
    df = gerar_transacoes()
    df.to_csv("dados/transacoes.csv", index=False)
    print(f"{len(df)} transações geradas")
    print(f"Fraudes: {df['fraude'].sum()} ({df['fraude'].mean() * 100:.2f}%)")
    print(f"Legítimas: {(1 - df['fraude']).sum()}")
