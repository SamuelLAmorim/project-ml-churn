# 📊 Previsão de Churn em Telecomunicações

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-E1622F?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Concluído-brightgreen.svg)]()

Este projeto utiliza Machine Learning para prever o **Churn** (cancelamento de clientes) de uma empresa de telecomunicações. O objetivo é identificar quais clientes têm maior probabilidade de sair da empresa e quais fatores mais influenciam essa decisão.

## 📌 Contexto do Problema

O custo de aquisição de um novo cliente (CAC) é muito superior ao custo de retenção. Identificar padrões que levam ao cancelamento permite que a empresa tome ações proativas (descontos, mudanças de planos) para manter o cliente.

## 📂 Estrutura do Projeto

* `data/`: Base de dados utilizada (`churn_data.csv`).
* `models/`: Modelos treinados e exportados em formato `.pkl`.
* `src/`: Scripts de análise e treinamento (`01_exploracao.py`).
* `venv/`: Ambiente virtual com as dependências do projeto.

## 🛠️ Tecnologias Utilizadas

* **Python 3.11**
* **Pandas & Numpy:** Manipulação e limpeza de dados.
* **Seaborn & Matplotlib:** Visualização de dados e análise de padrões.
* **Scikit-Learn:** Criação, treino e avaliação do modelo de Machine Learning.
* **Joblib:** Persistência do modelo treinado.

## 📈 Insights Extraídos

Durante a análise exploratória, identificamos padrões cruciais:
1.  **Contratos Mensais:** Apresentam uma taxa de cancelamento drasticamente superior aos contratos de 1 ou 2 anos.
2.  **Encargos Totais (TotalCharges):** É o fator de maior peso para a IA, indicando que o histórico financeiro do cliente é o melhor preditor.
3.  **Valor Mensal:** Clientes com contas entre $70 e $100 têm maior propensão ao Churn.

## 🤖 O Modelo de Machine Learning

Utilizamos o algoritmo **Random Forest Classifier**, que alcançou os seguintes resultados nos dados de teste:

* **F1-Score:** 0.78
* **Accuracy:** ~80% (dependendo da semente de aleatoriedade)

O modelo foi salvo na pasta `/models` para ser utilizado em produção sem a necessidade de re-treinamento.

## 🚀 Como Executar

1. Clone o repositório:
   ```bash
   git clone [https://github.com/SamuelLAmorim/projeto-ml-churn.git](https://github.com/SamuelLAmorim/projeto-ml-churn.git)

2. Crie e ative sua venv:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt

4. Execute o script de análise:
   ```bash
   python src/01_exploracao.py

Desenvolvido por Samuel Leal Amorim