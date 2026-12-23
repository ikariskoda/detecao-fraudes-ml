"""Classifica uma transação com o modelo treinado em treinar.py.

Lê o modelo salvo em modelo.pkl, recebe os 10 campos da transação como
JSON e imprime se ela parece fraude e com qual probabilidade.

Uso:
    python prever.py --json '{"valor": 85.5, "hora": 14, "dia_semana": 2, "online": 0, "pais_estrangeiro": 0, "dispositivo_novo": 0, "distancia_km": 12.5, "tentativas_falhas_24h": 0, "idade_conta_dias": 900, "valor_medio_30d": 78.0}'

Se o modelo ainda não existir, rode treinar.py primeiro.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

FEATURES = [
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
]

MODELO_PATH = Path(__file__).resolve().parent / "modelo.pkl"


def main():
    parser = argparse.ArgumentParser(
        description="Classifica uma transação como fraude ou legítima"
    )
    parser.add_argument(
        "--json",
        required=True,
        help="Transação em JSON com os 10 campos do treino",
    )
    args = parser.parse_args()

    if not MODELO_PATH.exists():
        print("Modelo não encontrado (modelo.pkl).")
        print("Rode treinar.py primeiro para treinar e salvar o modelo.")
        sys.exit(1)

    try:
        transacao = json.loads(args.json)
    except json.JSONDecodeError as e:
        print(f"JSON inválido: {e}")
        sys.exit(1)

    faltando = [campo for campo in FEATURES if campo not in transacao]
    if faltando:
        print(f"Campos obrigatórios faltando: {', '.join(faltando)}")
        sys.exit(1)

    modelo = joblib.load(MODELO_PATH)
    entrada = pd.DataFrame([[transacao[campo] for campo in FEATURES]], columns=FEATURES)
    probabilidade = float(modelo.predict_proba(entrada)[0, 1])
    eh_fraude = bool(modelo.predict(entrada)[0])

    if eh_fraude:
        print(f"FRAUDE - probabilidade: {probabilidade * 100:.1f}%")
    else:
        print(f"LEGÍTIMA - probabilidade de fraude: {probabilidade * 100:.1f}%")


if __name__ == "__main__":
    main()
