import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error
import os
import warnings

# Suprimir avisos de convergência para manter o output limpo
warnings.filterwarnings("ignore")

def run_forecasting():
    print("--- INICIANDO ANÁLISE DE SÉRIES TEMPORAIS E PREVISÃO (ARIMA) ---\n")

    # 1. Carregar Dados e Configurar Índice Temporal
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, 'data', 'simulation_data.csv')
        df = pd.read_csv(file_path)
        df['data'] = pd.to_datetime(df['data'])
        df.set_index('data', inplace=True) # Séries temporais exigem índice de data
    except FileNotFoundError:
        print("Erro: Dados não encontrados.")
        return

    # RESAMPLING: Vamos transformar dados diários em mensais (Média)
    # Isso facilita a detecção de sazonalidade e deixa o ARIMA mais rápido/estável
    df_mensal = df['geracao_mw'].resample('MS').mean()
    print(f"Dados reamostrados para frequência MENSAL. Total de meses: {len(df_mensal)}")

    # ==============================================================================
    # 1. DECOMPOSIÇÃO (Tendência, Sazonalidade, Ruído)
    # ==============================================================================
    print("\n>>> 1. Decomposição da Série Temporal")
    # Modelo Aditivo: Observado = Tendência + Sazonalidade + Ruído
    decomposicao = seasonal_decompose(df_mensal, model='additive')
    
    plt.figure(figsize=(12, 8))
    decomposicao.plot()
    plt.suptitle("Decomposição Clássica: O que compõe a geração de energia?", y=1.02)
    plt.show()
    print("Observe o gráfico 'Seasonal': Há um padrão repetitivo claro a cada 12 meses?")

    # ==============================================================================
    # 2. TESTE DE ESTACIONARIDADE (Augmented Dickey-Fuller)
    # ==============================================================================
    print("\n>>> 2. Teste de Estacionaridade (ADF)")
    # A maioria dos modelos estatísticos exige que a série seja estacionária
    # (Média e variância constantes no tempo).
    
    def testar_estacionaridade(serie):
        resultado = adfuller(serie.dropna())
        print(f"  Estatística ADF: {resultado[0]:.4f}")
        print(f"  P-Valor: {resultado[1]:.4f}")
        if resultado[1] <= 0.05:
            print("  -> A série é ESTACIONÁRIA (Podemos modelar).")
        else:
            print("  -> A série NÃO é estacionária (Possui tendência/sazonalidade).")
            print("  -> Necessário aplicar Diferenciação (Diff).")

    print("Teste na Série Original:")
    testar_estacionaridade(df_mensal)

    # Aplicação de Diferenciação (Remover tendência)
    # Diff = Valor(t) - Valor(t-1)
    df_diff = df_mensal.diff().dropna()
    
    print("\nTeste na Série Diferenciada (1ª Ordem):")
    testar_estacionaridade(df_diff)

    # ==============================================================================
    # 3. AUTOCORRELAÇÃO (ACF e PACF)
    # ==============================================================================
    print("\n>>> 3. Análise de Autocorrelação (Memória da Série)")
    # ACF: Correlação direta (Hoje vs Ontem, Hoje vs Anteontem...)
    # PACF: Correlação parcial (Remove a influência dos dias intermediários)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    plot_acf(df_diff, ax=ax1, lags=20, title="ACF (Autocorrelation Function)")
    plot_pacf(df_diff, ax=ax2, lags=20, title="PACF (Partial Autocorrelation)")
    plt.tight_layout()
    plt.show()
    print("Os 'lags' que saem da sombra azul indicam a ordem p (AR) e q (MA) do modelo.")

    # ==============================================================================
    # 4. MODELAGEM SARIMA (Seasonal ARIMA)
    # ==============================================================================
    print("\n>>> 4. Treinamento do Modelo SARIMA")
    # Divisão Treino e Teste (Não podemos usar train_test_split aleatório em séries temporais!)
    tamanho_treino = int(len(df_mensal) * 0.8)
    treino, teste = df_mensal.iloc[:tamanho_treino], df_mensal.iloc[tamanho_treino:]
    
    # Parâmetros (p,d,q) x (P,D,Q,s)
    # p=1 (AutoRegressivo), d=1 (Diferenciação), q=1 (Média Móvel)
    # Sazonalidade (s=12 meses)
    print("Ajustando modelo SARIMAX(1, 1, 1)x(1, 1, 1, 12)... isso pode levar um instante.")
    
    model = SARIMAX(treino, 
                    order=(1, 1, 1), 
                    seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False,
                    enforce_invertibility=False)
    
    resultado_modelo = model.fit(disp=False)
    
    print(resultado_modelo.summary().tables[1])
    
    # Análise de Resíduos (Ruído Branco)
    # Se o modelo for bom, os resíduos devem parecer ruído aleatório (sem padrão)
    resultado_modelo.plot_diagnostics(figsize=(12, 8))
    plt.suptitle("Diagnóstico de Resíduos (Validação do Modelo)")
    plt.show()

    # ==============================================================================
    # 5. PREVISÃO (FORECASTING)
    # ==============================================================================
    print("\n>>> 5. Realizando Previsão Futura")
    
    # Prever nos dados de teste
    previsao = resultado_modelo.get_forecast(steps=len(teste))
    pred_media = previsao.predicted_mean
    pred_confianca = previsao.conf_int()
    
    # Avaliação (RMSE)
    rmse = np.sqrt(mean_squared_error(teste, pred_media))
    print(f"Erro Médio Quadrático (RMSE) da previsão: {rmse:.2f} MW")
    
    # Plotagem Final
    plt.figure(figsize=(14, 7))
    
    # Dados Históricos
    plt.plot(treino.index, treino, label='Treino (Histórico)', color='black')
    plt.plot(teste.index, teste, label='Teste (Real)', color='green')
    
    # Previsão
    plt.plot(teste.index, pred_media, label='Previsão SARIMA', color='red', linestyle='--')
    
    # Intervalo de Confiança (A incerteza do futuro)
    plt.fill_between(teste.index, 
                     pred_confianca.iloc[:, 0], 
                     pred_confianca.iloc[:, 1], 
                     color='pink', alpha=0.3, label='Intervalo de Confiança 95%')
    
    plt.title(f"Previsão de Geração de Energia (SARIMA)\nRMSE: {rmse:.2f} MW")
    plt.xlabel("Data")
    plt.ylabel("Geração Média Mensal (MW)")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    run_forecasting()