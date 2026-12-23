"""Treina um modelo de detecção de fraudes com RandomForest e avalia o resultado.

O que o script faz:
1. Lê as transações sintéticas (dados/transacoes.csv)
2. Separa 80% para treino e 20% para teste (mantendo a proporção de fraudes)
3. Treina uma RandomForest (floresta de árvores de decisão)
4. Mostra as métricas no teste: acurácia, precisão, recall, F1 e ROC-AUC
5. Salva a matriz de confusão e a importância das variáveis em graficos/
6. Salva o modelo treinado em modelo.pkl e as métricas em metricas.json,
   para classificar transações novas com prever.py

Uso:
    python treinar.py
    python treinar.py --saida relatorio.txt
"""

import argparse
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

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


def main():
    parser = argparse.ArgumentParser(description="Treina o detector de fraudes")
    parser.add_argument("--saida", default=None, help="Arquivo para salvar o relatório")
    args = parser.parse_args()

    df = pd.read_csv("dados/transacoes.csv")
    X = df[FEATURES]
    y = df["fraude"]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced_subsample", n_jobs=-1
    )
    modelo.fit(X_treino, y_treino)

    y_pred = modelo.predict(X_teste)
    y_prob = modelo.predict_proba(X_teste)[:, 1]

    metricas = {
        "Acurácia": accuracy_score(y_teste, y_pred),
        "Precisão": precision_score(y_teste, y_pred, zero_division=0),
        "Recall": recall_score(y_teste, y_pred, zero_division=0),
        "F1-score": f1_score(y_teste, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_teste, y_prob),
    }
    matriz = confusion_matrix(y_teste, y_pred)
    vn, fp, fn, vp = matriz.ravel()

    linhas = []
    linhas.append("=== DETECTOR DE FRAUDES — RESULTADOS (base de teste) ===")
    linhas.append(f"Transações no teste: {len(y_teste)}")
    linhas.append(f"Fraudes reais no teste: {int(y_teste.sum())}")
    linhas.append("")
    for nome, valor in metricas.items():
        linhas.append(f"{nome}: {valor:.4f}")
    linhas.append("")
    linhas.append("Matriz de confusão (linhas = real, colunas = previsto):")
    linhas.append("                 Previsto legítima | Previsto fraude")
    linhas.append(f"Real legítima:   {vn:>6}          | {fp:>6}")
    linhas.append(f"Real fraude:     {fn:>6}          | {vp:>6}")
    linhas.append("")
    linhas.append(f"Fraudes detectadas: {vp} de {int(y_teste.sum())} ({vp / y_teste.sum() * 100:.1f}%)")
    linhas.append(f"Fraudes que passaram batido: {fn}")
    linhas.append(f"Falsos alarmes (legítimas marcadas como fraude): {fp}")
    linhas.append("")
    linhas.append("Importância das variáveis (o que mais pesou na decisão):")
    importancias = sorted(
        zip(FEATURES, modelo.feature_importances_), key=lambda p: p[1], reverse=True
    )
    for nome, imp in importancias:
        linhas.append(f"  {nome}: {imp:.4f}")

    relatorio = "\n".join(linhas)
    print(relatorio)
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as f:
            f.write(relatorio + "\n")

    # Salva o modelo treinado e as métricas para uso posterior (ver prever.py)
    joblib.dump(modelo, "modelo.pkl")
    metricas_json = {
        "acuracia": round(metricas["Acurácia"], 4),
        "precisao": round(metricas["Precisão"], 4),
        "recall": round(metricas["Recall"], 4),
        "f1_score": round(metricas["F1-score"], 4),
        "roc_auc": round(metricas["ROC-AUC"], 4),
        "transacoes_teste": int(len(y_teste)),
        "fraudes_teste": int(y_teste.sum()),
        "fraudes_detectadas": int(vp),
        "falsos_alarmes": int(fp),
    }
    with open("metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas_json, f, indent=2, ensure_ascii=False)
    print("\nModelo salvo em modelo.pkl e métricas salvas em metricas.json")

    # Gráfico 1: matriz de confusão
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matriz, cmap="Blues")
    ax.set_title("Matriz de Confusão")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legítima", "Fraude"])
    ax.set_yticklabels(["Legítima", "Fraude"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig("graficos/matriz_confusao.png", dpi=120)
    plt.close(fig)

    # Gráfico 2: importância das variáveis
    nomes = [n for n, _ in importancias]
    valores = [v for _, v in importancias]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(nomes[::-1], valores[::-1])
    ax.set_title("Importância das Variáveis (RandomForest)")
    ax.set_xlabel("Importância")
    fig.tight_layout()
    fig.savefig("graficos/importancia_variaveis.png", dpi=120)
    plt.close(fig)

    print("\nGráficos salvos em graficos/matriz_confusao.png e graficos/importancia_variaveis.png")


if __name__ == "__main__":
    main()
