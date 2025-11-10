import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler

def carregar_modelo():
    """Carrega o modelo e o scaler salvos."""
    with open('modelo_randomforest.pkl', 'rb') as f:
        modelo = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return modelo, scaler

def preditor(dados):
    modelo, scaler = carregar_modelo()

    # Verificar quais features o scaler espera
    if hasattr(scaler, 'feature_names_in_'):
        colunas = list(scaler.feature_names_in_)
        print(f"Features esperadas pelo scaler: {colunas}")
    else:
        # Ordem das features conforme o modelo foi treinado
        colunas = [
            'mes', 'id_regiao', 'faixa_quantidade', 'tempo_desde_ultima_compra', 
            'dolar', 'selic', 'ipca', 'id_cnae', 'faixa_faturamento_anual',
            'faixa_idade_empresa', 'faixa_n_lojas', 'faixa_n_funcionarios',
            'faixa_capital_social', 'porte', 'nivel_atividade',
            'faixa_total_produtos', 'faixa_percentual_faturamento'
        ]

    df = pd.DataFrame([dados], columns=colunas)

    # Normalizar os dados
    dados_scaled = scaler.transform(df)

    # Fazer a predição
    classe = modelo.predict(dados_scaled)[0]
    probabilidades = modelo.predict_proba(dados_scaled)[0]

    return classe, probabilidades

if __name__ == "__main__":
    # Exemplo de dados reais para teste
    dados_teste = {
        'mes': 8, #0-11
        'id_regiao': 3, #0-4
        'faixa_quantidade': 2, #0-5
        'tempo_desde_ultima_compra': 45,
        'dolar': 5.1,
        'selic': 0.42,
        'ipca': 0.42,
        'id_cnae': 3, #0-3
        'faixa_faturamento_anual': 15, #0-17
        'faixa_idade_empresa': 4, #0-5
        'faixa_n_lojas': 9, #0-11
        'faixa_n_funcionarios': 12, #0-13
        'faixa_capital_social': 11, #0-13
        'porte': 2, #0-3
        'nivel_atividade': 1, #0-1
        'faixa_total_produtos': 10, #0-12
        'faixa_percentual_faturamento': 10, #0-12
    }

    classe, probs = preditor(dados_teste)

    print("\nPredicao")
    print(f"Classe predita: {classe}")
    print("Probabilidades por classe:")
    for i, prob in enumerate(probs):
        print(f"  Classe {i+1}: {prob:.2%}")