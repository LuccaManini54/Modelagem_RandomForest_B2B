Este projeto compara três abordagens diferente para predição de classes de desconto em negociações comerciais. O objetivo é realizar um estudo comparativo buscando o melhor equilíbrio entre desempenho preditivo e interpretabilidade do modelo.

Estrutura do Repositório


├── Baseline/           # Modelo com todas as features
├── Pearson/           # Modelo com Redução por Correlação de Pearson
└── PCA/               # Redução por PCA
    ├── ModeloPCA/     # Modelo final com PCA
    └── pre_analisePCA/ # Análise exploratória do PCA

Modelo
Algoritmo: Random Forest Classifier
Random State: 12 (reprodutibilidade)
Normalização: MinMaxScaler (intervalo [0,1])
Validação
Método: Validação cruzada estratificada
Folds: 10
Métricas: Acurácia, Precisão, Recall, F1-Score

# Bibliotecas e módulos utilizados no projeto

# Manipulação de dados
import pandas as pd
import numpy as np

# Machine Learning
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Visualização
import matplotlib.pyplot as plt
import seaborn as sns
