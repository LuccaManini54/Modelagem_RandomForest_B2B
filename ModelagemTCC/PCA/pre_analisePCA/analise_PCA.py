import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# Configurações
arquivo_dados = "datasetfinal.xlsx"
colunas_excluir = []

# Carregar dados
df = pd.read_excel(arquivo_dados)

# Criar classes de desconto
bins = [0, 0.08, 0.16, 0.24]
labels = [1, 2, 3]
df["desconto_class"] = pd.cut(df["desconto"], bins=bins, labels=labels, include_lowest=True)

# Separar features e target
y = df["desconto_class"]
X = df.drop(["desconto", "desconto_class"], axis=1)
X = X.drop(columns=[col for col in colunas_excluir if col in X.columns], errors='ignore')

# Normalização
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Aplicar PCA
n_components = 17
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

print(f"\nAnálise PCA")
print(f"Componentes: {n_components}")
print(f"Variância explicada: {sum(pca.explained_variance_ratio_):.2%}\n")

# Extrair autovalores e autovetores
autovalores = pca.explained_variance_
autovetores = pca.components_
loadings_pc1 = pca.components_[0]
loadings_pc2 = pca.components_[1]

# Salvar autovalores
variancia_explicada_pct = pca.explained_variance_ratio_ * 100
variancia_acumulada_pct = np.cumsum(variancia_explicada_pct)

autovalores_df = pd.DataFrame({
    'Componente': [f'PC{i+1}' for i in range(n_components)],
    'Autovalor': autovalores,
    'Variância Explicada (%)': variancia_explicada_pct,
    'Variância Acumulada (%)': variancia_acumulada_pct
})
autovalores_df.to_excel('autovalores_pca.xlsx', index=False)

# Salvar autovetores
autovetores_df = pd.DataFrame(
    autovetores,
    columns=X.columns,
    index=[f'PC{i+1}' for i in range(n_components)]
)
autovetores_df.to_excel('autovetores_pca.xlsx')

# Gráfico 1: Scree Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

variancia_explicada = pca.explained_variance_ratio_ * 100
componentes = [f'PC{i+1}' for i in range(n_components)]

# Variância individual
ax1.bar(componentes, variancia_explicada, color='steelblue', edgecolor='black')
ax1.set_xlabel('Componentes Principais', fontsize=12, fontweight='bold')
ax1.set_ylabel('Variância Explicada (%)', fontsize=12, fontweight='bold')
ax1.set_title('Variância Individual', fontsize=13, fontweight='bold')
ax1.tick_params(axis='x', rotation=45)
ax1.grid(axis='y', alpha=0.3)

# Variância acumulada
variancia_acumulada = np.cumsum(variancia_explicada)
ax2.plot(componentes, variancia_acumulada, marker='o', color='darkblue', linewidth=2.5)
ax2.axhline(y=80, color='green', linestyle='--', label='80%')
ax2.axhline(y=90, color='orange', linestyle='--', label='90%')
ax2.set_xlabel('Componentes Principais', fontsize=12, fontweight='bold')
ax2.set_ylabel('Variância Acumulada (%)', fontsize=12, fontweight='bold')
ax2.set_title('Variância Acumulada', fontsize=13, fontweight='bold')
ax2.tick_params(axis='x', rotation=45)
ax2.set_ylim([0, 102])
ax2.grid(alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('pca_variancia_explicada.png', dpi=300, bbox_inches='tight')
plt.show()

# Gráfico 2: Heatmap dos Loadings
plt.figure(figsize=(14, 10))

loadings_viz = autovetores[:12, :]
x_labels = [f'X{i+1}' for i in range(len(X.columns))]

sns.heatmap(loadings_viz, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            xticklabels=x_labels, yticklabels=[f'PC{i+1}' for i in range(12)],
            linewidths=0.8, linecolor='white')

plt.title('Heatmap dos Loadings', fontsize=14, fontweight='bold')
plt.xlabel('Variáveis', fontsize=12, fontweight='bold')
plt.ylabel('Componentes', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('pca_loadings_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Gráfico 3: Circle Plot + Biplot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

df_pca_viz = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Classe': y})
cores = {1: 'green', 2: 'red', 3: 'blue'}
marcadores = {1: 'o', 2: 's', 3: '^'}
labels_classes = {1: 'Classe 1 (0-8%)', 2: 'Classe 2 (8-16%)', 3: 'Classe 3 (16-24%)'}

# Circle Plot
circle = plt.Circle((0, 0), 1, color='black', fill=False, linestyle='--', linewidth=2)
ax1.add_patch(circle)

for i in range(len(X.columns)):
    coord_x, coord_y = loadings_pc1[i], loadings_pc2[i]
    magnitude = np.sqrt(coord_x**2 + coord_y**2)
    
    ax1.arrow(0, 0, coord_x, coord_y, head_width=0.03, head_length=0.03,
             fc='black', ec='black', linewidth=1.5, alpha=0.7)
    
    if magnitude >= 0.20:
        offset = 1.10 if magnitude > 0.35 else 1.08
        fontsize = 5.5 if magnitude > 0.35 else 5
        ax1.text(coord_x * offset, coord_y * offset, f'X{i+1}',
                fontsize=fontsize, ha='center', va='center')

ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontweight='bold')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontweight='bold')
ax1.set_title('(a) Orientação das Variáveis', fontweight='bold')
ax1.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax1.axvline(0, color='gray', linestyle=':', alpha=0.5)
ax1.set_xlim([-1.2, 1.2])
ax1.set_ylim([-1.2, 1.2])
ax1.set_aspect('equal')

# Biplot
for classe in [1, 2, 3]:
    dados = df_pca_viz[df_pca_viz['Classe'] == classe]
    ax2.scatter(dados['PC1'], dados['PC2'], c=cores[classe], marker=marcadores[classe],
               s=70, alpha=0.7, edgecolors='black', linewidth=0.7, label=labels_classes[classe])

ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontweight='bold')
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontweight='bold')
ax2.set_title('(b) Distribuição das Classes', fontweight='bold')
ax2.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax2.axvline(0, color='gray', linestyle=':', alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.savefig('pca_circle_biplot_combinado.png', dpi=300, bbox_inches='tight')
plt.show()

# Salvar legenda das variáveis
with open('legenda_variaveis_circle_plot.txt', 'w', encoding='utf-8') as f:
    f.write("LEGENDA - Circle Plot\n\n")
    for i, var_name in enumerate(X.columns):
        f.write(f"X{i+1:<3} = {var_name}\n")

print("Arquivos: autovalores_pca.xlsx, autovetores_pca.xlsx, 3 gráficos PNG, legenda.txt")




