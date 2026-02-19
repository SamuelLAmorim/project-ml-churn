#%% [markdown]
# # Análise de Churn
# Vamos carregar os dados e gerar o primeiro gráfico.

#%%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Carregando (ajustado para a raiz do projeto)
df = pd.read_csv('C:\\Projetos\\projeto-ml-churn\\data\\churn_data.csv')

print(f"Dataset carregado com {len(df)} linhas.")

# Limpeza inicial
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

#%%
# Criando o gráfico de Churn
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Churn', palette='viridis')
plt.title('Distribuição de Churn')
plt.show()

print(df['Churn'].value_counts(normalize=True))

#%%
# Criando uma visualização para entender Churn por tipo de Contrato
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Contract', hue='Churn', palette='magma')
plt.title('Influência do Contrato na Saída de Clientes')
plt.show()

# E por que eles saem? Vamos ver o custo mensal
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True)
plt.title('Distribuição de Gastos Mensais: Quem fica vs. Quem sai')
plt.show()

#%%
# 1. Remover o ID do cliente (não ajuda a prever o futuro)
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# 2. Transformar a coluna alvo (Churn) em 0 e 1
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Transformar todas as outras colunas de texto em números (Dummy Encoding)
df_final = pd.get_dummies(df)

# 4. Remover valores nulos que surgiram no TotalCharges
df_final.dropna(inplace=True)

print("Novo formato dos dados:")
display(df_final.head())


#%%
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Separando X (pistas) e y (alvo)
X = df_final.drop('Churn', axis=1)
y = df_final['Churn']

# 2. Dividindo 80% para treino e 20% para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Criando e treinando a IA
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 4. Fazendo previsões
previsoes = modelo.predict(X_test)

# 5. Vendo o resultado
print("--- Relatório de Performance ---")
print(classification_report(y_test, previsoes))
# %%
# Vendo o que a IA achou mais importante
importances = pd.Series(modelo.feature_importances_, index=X.columns)

plt.figure(figsize=(10, 8))
importances.nlargest(10).plot(kind='barh', color='teal')
plt.title('Top 10 Fatores que mais influenciam o Churn')
plt.xlabel('Importância Relativa')
plt.show()

#%%
import joblib
import os

# 1. Garante que a pasta models existe
if not os.path.exists('models'):
    os.makedirs('models')

# 2. Salva o modelo treinado
joblib.dump(modelo, 'models/modelo_churn_rf.pkl')

# 3. Salva também as colunas (para saber a ordem exata na hora de prever)
joblib.dump(X.columns, 'models/colunas_modelo.pkl')

print("✅ Modelo salvo com sucesso na pasta 'models'!")
# %%
