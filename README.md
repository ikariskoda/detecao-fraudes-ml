# Detecção de Fraudes em Transações com Machine Learning

Projeto de portfólio que detecta transações fraudulentas com Machine Learning: gera
10.000 transações sintéticas, treina um modelo RandomForest, avalia o resultado com
métricas e gráficos e ainda guarda tudo num banco de dados SQLite para análise com SQL.

## Contexto

Bancos e lojas online precisam decidir em segundos se uma compra é legítima ou fraude.
Revisar tudo manualmente é impossível — e bloquear compras legítimas por engano irrita
o cliente. Por isso o setor usa modelos de Machine Learning: o computador aprende o
"jeito" de uma compra normal e sinaliza as que fogem desse padrão.

## O problema

Dado o histórico de transações de um cliente, identificar automaticamente as transações
fraudulentas, acertando o máximo de fraudes possível sem bloquear compras legítimas
por engano.

## Tecnologias

- **Python 3.12**
- **Pandas e NumPy** — geração e manipulação dos dados
- **scikit-learn** — modelo RandomForest e métricas de avaliação
- **Matplotlib** — gráficos da matriz de confusão e da importância das variáveis
- **SQLite e SQL** — banco de dados local (`sqlite3`, biblioteca padrão do Python)
  e consultas de análise exploratória

## Pré-requisitos

- Python 3.12 ou superior
- pip

## Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/ikariskoda/detecao-fraudes-ml.git
cd detecao-fraudes-ml

# 2. (recomendado) crie um ambiente virtual
python -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt
```

## Como usar

```bash
python gerar_dados.py        # cria dados/transacoes.csv (10.000 transações sintéticas)
python treinar.py            # treina o modelo e mostra as métricas
python treinar.py --saida relatorio.txt   # salva o relatório em arquivo
python banco_dados.py        # salva as transações no banco SQLite dados/transacoes.db
python consultas_sql.py      # roda 6 consultas SQL e mostra os resultados
```

## O que o projeto faz

- Gera 10.000 transações sintéticas (fictícias) com seed fixa, para resultados
  reproduzíveis: 9.700 legítimas e 300 fraudes (3%)
- Cada transação tem 10 características: valor, hora, dia da semana,
  online/presencial, país estrangeiro, dispositivo novo, distância da última compra,
  tentativas falhas nas últimas 24h, idade da conta e valor médio dos últimos 30 dias
- Treina uma **RandomForest** (floresta de 200 árvores de decisão) com 80% dos dados
  e testa com os 20% restantes
- Avalia com acurácia, precisão, recall, F1-score e ROC-AUC, e gera os gráficos da
  matriz de confusão e da importância das variáveis

## Resultados (base de teste: 2.000 transações, 60 fraudes)

| Métrica | Valor |
|---|---|
| Acurácia | 0,9990 |
| Precisão | 1,0000 |
| Recall | 0,9667 |
| F1-score | 0,9831 |
| ROC-AUC | 1,0000 |

Matriz de confusão:

|  | Previsto legítima | Previsto fraude |
|---|---|---|
| **Real legítima** | 1.940 | 0 |
| **Real fraude** | 2 | 58 |

- **58 de 60 fraudes detectadas (96,7%)**; apenas 2 passaram batido
- **Zero falsos alarmes**: nenhuma compra legítima foi bloqueada por engano

O que mais pesou na decisão do modelo: idade da conta (46,6%), distância da última
compra (22,7%) e tentativas falhas em 24h (11,1%).

## SQL e banco de dados

Antes de treinar o modelo, o primeiro passo é entender os dados — e na vida real as
transações ficam num banco de dados, não num CSV. Por isso o projeto também salva as
10.000 transações numa tabela `transacoes` em SQLite (`dados/transacoes.db`, criado
por `banco_dados.py`) e analisa tudo com SQL (`consultas_sql.py`, 6 consultas). Os
principais achados:

- **Valor:** quanto maior a compra, maior a chance de fraude — menos de R$ 100:
  0,7% de fraude (53 de 7.623); R$ 100 a R$ 499: 9,33% (216 de 2.314); R$ 500 a
  R$ 999: 45,61% (26 de 57); R$ 1.000 ou mais: 83,33% (5 de 6).
- **País:** compras no exterior têm 26,45% de fraude (178 de 673), contra 1,31% no
  Brasil (122 de 9.327).
- **Valor médio:** a transação fraudulenta custa em média R$ 252,64, contra R$ 74,98
  da legítima — mais de 3 vezes mais.
- **Hora:** as fraudes se concentram de madrugada — as 5 horas com mais fraudes são
  0h, 1h, 2h, 3h e 4h (por exemplo, às 2h, 38,89% das compras são fraude).
- **Tentativas falhas:** com 3 ou mais tentativas negadas em 24h, 93,42% das
  transações são fraude (142 de 152); sem nenhuma tentativa falha, só 0,34%.
- **Idade da conta:** todas as 300 fraudes aconteceram em contas com menos de 90 dias
  (49,42% das transações de contas novas); nenhuma fraude em conta com 90 dias ou mais.

### Explicação simples (o que o SQL faz aqui)

Pense no banco de dados como uma planilha gigante organizada numa tabela, e no SQL
como a linguagem de perguntas que você faz para ela. Cada consulta é uma pergunta em
linguagem quase natural: `SELECT` diz o que você quer ver, `FROM transacoes` diz de
onde, `WHERE` filtra as linhas, `GROUP BY` agrupa por uma característica (por
exemplo, por faixa de valor) e `AVG`, `COUNT` e `SUM` calculam médias, contagens e
somas de cada grupo.

Por exemplo, para descobrir se compras no exterior são mais arriscadas, a consulta
agrupa as transações por país e calcula, em cada grupo, quantas são fraude e qual a
porcentagem. O banco faz as contas em milissegundos, mesmo com milhares de linhas —
é por isso que, em vez de abrir o CSV e filtrar na mão, o analista usa SQL: a pergunta
é escrita uma vez e vale para qualquer volume de dados.

Essas consultas foram o ponto de partida do projeto: elas mostraram onde a fraude se
concentra (conta nova, madrugada, exterior, valor alto, muitas tentativas falhas), e
foi com base nisso que os dois perfis de transação do gerador de dados foram
desenhados — e que o modelo aprende a reconhecer o padrão.

> Atenção: os dados são sintéticos e o padrão de fraude foi simulado com sinais
> claros, por isso o modelo acerta muito. Na vida real os fraudadores tentam imitar
> o comportamento normal, e os números são menores — o valor do projeto está no
> pipeline completo (geração, treino, avaliação e interpretação), que é o mesmo
> usado em produção.

## Explicação simples (como funciona)

Pense numa floresta de 200 "árvores de perguntas". Cada árvore recebe uma transação
e vai fazendo perguntas do tipo: "a conta tem menos de 90 dias?", "a compra foi feita
em outro país?", "o valor é muito maior que o habitual desse cliente?". Cada resposta
leva a outro galho, até a árvore dar o seu palpite: fraude ou legítima. No final, as
200 árvores votam, e vale a maioria.

O modelo aprende sozinho quais perguntas fazer: durante o treino, ele testa milhares
de combinações e fica com as que mais separam fraudes de compras normais. Por isso a
"importância das variáveis" mostra o que ele considerou mais útil — aqui, conta nova
e compra longe do padrão foram os sinais mais fortes.

As métricas dizem o seguinte: **precisão** = de tudo que ele marcou como fraude,
quanto era fraude de verdade; **recall** = de todas as fraudes que existiam, quantas
ele conseguiu pegar; **F1** = o equilíbrio entre os dois; **ROC-AUC** = a capacidade
geral de separar as duas classes (1,0 é perfeito).

## Estrutura do projeto

```
detecao-fraudes-ml/
├── gerar_dados.py       # gera as 10.000 transações sintéticas (dados/transacoes.csv)
├── treinar.py           # treina a RandomForest, avalia e gera gráficos e relatório
├── banco_dados.py       # salva as transações no SQLite (dados/transacoes.db)
├── consultas_sql.py     # 6 consultas SQL de análise exploratória
├── dados/               # CSV e banco SQLite gerados (e dados de exemplo)
├── graficos/            # matriz de confusão e importância das variáveis
├── relatorio.txt        # relatório de métricas gerado pelo treinar.py
├── requirements.txt     # dependências
└── README.md            # esta documentação
```

## Minha participação

Projeto desenvolvido por mim, do zero: desenho do gerador de dados sintéticos com dois
perfis realistas (legítimo e fraudulento), implementação do treino com RandomForest,
avaliação com as métricas do scikit-learn e geração dos gráficos de resultado. Também
incluí a camada de banco de dados: criação da tabela em SQLite, carga das 10.000
transações e 6 consultas SQL de análise exploratória que guiaram o desenho dos perfis
de fraude.

## Autor

**Erik Luan Rodrigues Florêncio** — estudante de Ciência da Computação (UFCG) e de
Análise e Desenvolvimento de Sistemas (IF Goiano EaD). Projeto de portfólio em Python,
Machine Learning e SQL.
