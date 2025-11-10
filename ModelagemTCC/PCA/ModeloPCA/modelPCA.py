# Modelo com PCA - Random Forest

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline

# Configurações
colunas_excluir = []  
arquivo_dados = "datasetfinal.xlsx"
BINS_DESCONTO = [0, 0.08, 0.16, 0.24]
RANDOM_STATE = 12

# Carregar dados
df = pd.read_excel(arquivo_dados)

# Criar classes de desconto
labels = list(range(1, len(BINS_DESCONTO)))
df["desconto_class"] = pd.cut(df["desconto"], bins=BINS_DESCONTO, labels=labels, include_lowest=True)

# Separar features e target
y = df["desconto_class"]
X = df.drop(["desconto", "desconto_class"], axis=1)
X = X.drop(columns=[col for col in colunas_excluir if col in X.columns], errors='ignore')

# Normalização
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Aplicar PCA
n_components = min(X_scaled.shape[1], 12)
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

print(f"\nTotal de componentes PCA: {n_components}")
print(f"Variância total explicada: {sum(pca.explained_variance_ratio_):.2%}")

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Treinar modelo
model = RandomForestClassifier(random_state=RANDOM_STATE)
model.fit(X_train, y_train)

# Predições
y_pred = model.predict(X_test)

# Métricas de avaliação
print("\nMétricas gerais:")
print(f"Acurácia:        {accuracy_score(y_test, y_pred):.4f}")
print(f"Precisão (macro): {precision_score(y_test, y_pred, average='macro'):.4f}")
print(f"Recall (macro):   {recall_score(y_test, y_pred, average='macro'):.4f}")
print(f"F1-Score (macro): {f1_score(y_test, y_pred, average='macro'):.4f}")

# Validação cruzada (10-fold)
print("\nValidação cruzada (10-fold):")
pipeline = Pipeline([
    ('pca', PCA(n_components=n_components)),
    ('classifier', RandomForestClassifier(random_state=RANDOM_STATE))
])

cv_accuracy = cross_val_score(pipeline, X_scaled, y, cv=10, scoring='accuracy')
cv_f1 = cross_val_score(pipeline, X_scaled, y, cv=10, scoring='f1_macro')

print(f"Acurácia média:  {cv_accuracy.mean():.4f} (±{cv_accuracy.std():.4f})")
print(f"F1-Score médio:  {cv_f1.mean():.4f} (±{cv_f1.std():.4f})")

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            linewidths=1.5, linecolor='white',
            annot_kws={'size': 14, 'weight': 'bold'},
            square=True)

plt.title('Matriz de Confusão', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Classe Predita', fontsize=12, fontweight='bold')
plt.ylabel('Classe Real', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300, bbox_inches='tight')
plt.show()

# Importância dos componentes
importances = pd.DataFrame({
    'Componente': [f'PC{i+1}' for i in range(len(model.feature_importances_))],
    'Importância': model.feature_importances_
}).sort_values('Importância', ascending=False)

print("\nImportância dos componentes PCA:")
for _, row in importances.iterrows():
    print(f"{row['Componente']:8s}: {row['Importância']:.4f}")

# Plotar importâncias
plt.figure(figsize=(10, 8))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importances)))

plt.barh(importances['Componente'], importances['Importância'], 
         color=colors, edgecolor='black', linewidth=1)

for i, (_, row) in enumerate(importances.iterrows()):
    plt.text(row['Importância'], i, f" {row['Importância']:.4f}", 
             va='center', fontsize=9, fontweight='bold')

plt.xlabel('Importância', fontsize=12, fontweight='bold')
plt.ylabel('Componentes Principais', fontsize=12, fontweight='bold')
plt.title('Importância dos Componentes PCA', fontsize=14, fontweight='bold', pad=15)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('importancia_componentes.png', dpi=300, bbox_inches='tight')
plt.show()

