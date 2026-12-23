# Detecção de fraudes com Machine Learning

Um detector de fraudes em transações que vai do zero ao modelo treinado: gera os
dados, treina uma RandomForest, avalia com métricas e gráficos, guarda tudo em
SQLite para análise com SQL e ainda deixa o modelo salvo para classificar
transações novas pela linha de comando.

A ideia é simples. Banco e loja online precisam decidir em segundos se uma compra
é legítima ou fraude, e revisar tudo na mão é impossível. O modelo aprende o jeito
de uma compra normal e sinaliza as que fogem do padrão, para um humano revisar só
as suspeitas.

## O que o projeto faz

O fluxo completo, em quatro scripts:

1. `gerar_dados.py` cria 10.000 transações sintéticas, com seed fixa para o
   resultado ser reproduzível: 9.700 legítimas e 300 fraudes (3%).
2. `treinar.py` treina a RandomForest com 80% dos dados, testa com os 20%
   restantes, mostra as métricas, gera os gráficos e salva o modelo treinado em
   `modelo.pkl` e as métricas em `metricas.json`.
3. `banco_dados.py` salva as 10.000 transações numa tabela SQLite
   (`dados/transacoes.db`).
4. `consultas_sql.py` roda 6 consultas de análise exploratória sobre esse banco.
5. `prever.py` carrega o `modelo.pkl` e classifica uma transação passada como JSON.

Cada transação tem 10 campos: valor, hora, dia da semana, online ou presencial,
país estrangeiro, dispositivo novo, distância da última compra, tentativas falhas
nas últimas 24h, idade da conta e valor médio dos últimos 30 dias.

## Rodando

Precisa de Python 3.12 ou superior.

```bash
git clone https://github.com/ikariskoda/detecao-fraudes-ml.git
cd detecao-fraudes-ml

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python gerar_dados.py
python treinar.py
python banco_dados.py
python consultas_sql.py
```

O treino também aceita salvar o relatório em arquivo:

```bash
python treinar.py --saida relatorio.txt
```

## Classificando uma transação

Depois de treinar, o `prever.py` classifica uma transação qualquer:

```bash
python prever.py --json '{"valor": 85.5, "hora": 14, "dia_semana": 2, "online": 0, "pais_estrangeiro": 0, "dispositivo_novo": 0, "distancia_km": 12.5, "tentativas_falhas_24h": 0, "idade_conta_dias": 900, "valor_medio_30d": 78.0}'
```

Saída:

```
LEGÍTIMA - probabilidade de fraude: 0.0%
```

E com um perfil típico de golpe, compra de madrugada, no exterior, em dispositivo
novo, longe de casa, com tentativas negadas antes e conta recém-criada:

```bash
python prever.py --json '{"valor": 320.0, "hora": 2, "dia_semana": 5, "online": 1, "pais_estrangeiro": 1, "dispositivo_novo": 1, "distancia_km": 450.0, "tentativas_falhas_24h": 3, "idade_conta_dias": 15, "valor_medio_30d": 65.0}'
```

Saída:

```
FRAUDE - probabilidade: 100.0%
```

Se o modelo ainda não existir, o script avisa para rodar o `treinar.py` primeiro.
Se faltar algum campo no JSON, ele diz quais estão faltando.

O `treinar.py` deixa dois arquivos prontos para reuso. O `modelo.pkl` é o modelo
treinado, carregado pelo `prever.py`. O `metricas.json` guarda as métricas do
teste:

```json
{
  "acuracia": 0.999,
  "precisao": 1.0,
  "recall": 0.9667,
  "f1_score": 0.9831,
  "roc_auc": 1.0,
  "transacoes_teste": 2000,
  "fraudes_teste": 60,
  "fraudes_detectadas": 58,
  "falsos_alarmes": 0
}
```

## Resultados

Base de teste com 2.000 transações, 60 fraudes:

| Métrica | Valor |
|---|---|
| Acurácia | 0,9990 |
| Precisão | 1,0000 |
| Recall | 0,9667 |
| F1-score | 0,9831 |
| ROC-AUC | 1,0000 |

|  | Previsto legítima | Previsto fraude |
|---|---|---|
| Real legítima | 1.940 | 0 |
| Real fraude | 2 | 58 |

O modelo pegou 58 das 60 fraudes (96,7%) e não gerou nenhum falso alarme. Os
gráficos da matriz de confusão e da importância das variáveis estão em `graficos/`.

O que mais pesou na decisão: idade da conta (46,6%), distância da última compra
(22,7%) e tentativas falhas em 24h (11,1%). Depois vêm valor (7,1%), dispositivo
novo (5,2%) e país estrangeiro (3,0%).

## O que o SQL mostrou

Antes do treino, as consultas em SQL já mostravam onde a fraude se concentra. Os
números são da base completa de 10.000 transações:

- Quanto maior o valor, maior o risco. Menos de R$ 100: 0,7% de fraude. De R$ 100
  a R$ 499: 9,33%. De R$ 500 a R$ 999: 45,61%. R$ 1.000 ou mais: 83,33%.
- Compra no exterior tem 26,45% de fraude, contra 1,31% no Brasil.
- A fraude custa em média R$ 252,64, contra R$ 74,98 da compra legítima.
- As fraudes se concentram de madrugada. As 5 horas com mais fraudes são 0h, 1h,
  2h, 3h e 4h.
- Com 3 ou mais tentativas negadas em 24h, 93,42% das transações são fraude. Sem
  nenhuma tentativa falha, só 0,34%.
- Todas as 300 fraudes aconteceram em contas com menos de 90 dias. Nenhuma fraude
  em conta com 90 dias ou mais.

Esses achados guiaram o desenho dos dois perfis do gerador de dados, o legítimo e
o fraudulento, e é o mesmo padrão que o modelo aprende a reconhecer.

## Como o modelo decide

A RandomForest é uma floresta de 200 árvores de decisão. Cada árvore recebe a
transação e vai perguntando coisas do tipo: a conta tem menos de 90 dias? A compra
foi feita em outro país? O valor é muito maior que o habitual desse cliente? Cada
resposta leva a outro galho, até a árvore dar o palpite dela. No fim as 200 árvores
votam e vale a maioria. A probabilidade é a fração de árvores que votaram fraude.

Durante o treino o modelo testa milhares de combinações de perguntas e fica com as
que melhor separam fraude de compra normal. Por isso a importância das variáveis
mostra o que ele achou mais útil.

Sobre as métricas: precisão é, de tudo que ele marcou como fraude, quanto era
fraude de verdade. Recall é, de todas as fraudes que existiam, quantas ele pegou.
F1 é o equilíbrio entre os dois. ROC-AUC é a capacidade geral de separar as duas
classes, e 1,0 é perfeito.

## Estrutura

```
detecao-fraudes-ml/
├── gerar_dados.py       # gera as 10.000 transações sintéticas
├── treinar.py           # treina, avalia, gera gráficos, salva modelo.pkl e metricas.json
├── prever.py            # classifica uma transação em JSON com o modelo salvo
├── banco_dados.py       # salva as transações no SQLite
├── consultas_sql.py     # 6 consultas SQL de análise exploratória
├── dados/               # transacoes.csv e transacoes.db (gerados)
├── graficos/            # matriz de confusão e importância das variáveis
├── modelo.pkl           # modelo treinado (gerado pelo treinar.py)
├── metricas.json        # métricas do teste (gerado pelo treinar.py)
├── relatorio.txt        # relatório do treino (gerado com --saida)
├── requirements.txt     # pandas, scikit-learn, matplotlib, numpy, joblib
└── README.md
```

## Limitações

Os dados são sintéticos e o padrão de fraude foi simulado com sinais claros, por
isso o modelo acerta muito. Na vida real os fraudadores tentam imitar o
comportamento normal e os números são menores. O valor do projeto está no pipeline
completo, geração, treino, avaliação, banco de dados e classificação de transações
novas, que é o mesmo usado em produção.

O modelo também só conhece os padrões que estavam nos dados de treino. Uma fraude
com comportamento novo pode passar, e o limiar de 50% pode ser ajustado: baixar o
limiar pega mais fraudes, mas gera mais falsos alarmes.

Feito por Erik Luan Rodrigues Florêncio, estudante de Ciência da Computação (UFCG)
e de Análise e Desenvolvimento de Sistemas (IF Goiano EaD).
