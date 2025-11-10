Este projeto compara três abordagens distintas para predição de classes de desconto em transações comerciais. O objetivo é determinar qual estratégia de redução de dimensionalidade oferece melhor equilíbrio entre desempenho preditivo e interpretabilidade do modelo.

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
