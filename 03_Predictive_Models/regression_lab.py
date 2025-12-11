import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import Lasso, Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import os

def run_regression_lab():
    print("--- INICIANDO LABORATÓRIO DE REGRESSÃO E MODELAGEM ---\n")

    # 1. Carregar Dados
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, 'data', 'simulation_data.csv')
        df = pd.read_csv(file_path)
        # Remover NaNs para modelagem limpa
        df = df.dropna()
    except FileNotFoundError:
        print("Erro: Dados não encontrados.")
        return

    # ==============================================================================
    # 1. MATRIZ DE CORRELAÇÃO LINEAR
    # ==============================================================================
    print(">>> 1. Análise de Correlação Linear")
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Mapa de Calor: Correlações Lineares")
    plt.show()
    print("Observe a correlação entre 'nivel_reservatorio_m', 'eficiencia_turbina' e 'geracao_mw'.")

    # ==============================================================================
    # 2. MÍNIMOS QUADRADOS VIA ÁLGEBRA MATRICIAL (MATH HARDCORE)
    # ==============================================================================
    print("\n>>> 2. Implementando Regressão Linear 'Na Mão' (Mínimos Quadrados)")
    # Objetivo: Prever Geração (y) baseada no Nível e Eficiência (X)
    # Fórmula Matricial: Beta = (X^T * X)^-1 * X^T * y
    
    # Preparando as Matrizes
    y = df['geracao_mw'].values
    # Adiciona coluna de 1s para o intercepto (bias)
    X_mat = df[['nivel_reservatorio_m', 'eficiencia_turbina']].values
    X_mat = np.c_[np.ones(X_mat.shape[0]), X_mat] 
    
    print(f"Shape da Matriz X: {X_mat.shape}")
    
    # Passo A: X Transposta
    X_T = X_mat.T
    
    # Passo B: X^T * X
    XTX = X_T.dot(X_mat)
    
    # Passo C: Inversa de (X^T * X)
    try:
        XTX_inv = np.linalg.inv(XTX)
    except np.linalg.LinAlgError:
        print("Erro: Matriz singular, não invertível (colunas colineares).")
        return

    # Passo D: (X^T * X)^-1 * X^T * y
    beta = XTX_inv.dot(X_T).dot(y)
    
    print("Coeficientes calculados via Matrizes (Beta):")
    print(f"  Intercepto: {beta[0]:.4f}")
    print(f"  Peso Nível Reservatório: {beta[1]:.4f}")
    print(f"  Peso Eficiência: {beta[2]:.4f}")
    print("Interpretação: Para cada metro a mais de nível, a geração aumenta X MW.")

    # ==============================================================================
    # 3. REGRESSÃO LASSO E RIDGE (Regularização)
    # ==============================================================================
    print("\n>>> 3. Regressão Penalizada (Lasso vs Ridge)")
    # Útil quando temos muitas variáveis e queremos evitar overfitting
    
    X_skl = df[['temperatura_c', 'chuva_mm', 'nivel_reservatorio_m', 'eficiencia_turbina']]
    y_skl = df['geracao_mw']
    
    # Padronização é crucial para Lasso/Ridge
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_skl)
    
    # Ridge (L2 Penalty) - Mantém todas variáveis pequenas
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_scaled, y_skl)
    
    # Lasso (L1 Penalty) - Zera variáveis inúteis (Feature Selection)
    lasso = Lasso(alpha=0.1)
    lasso.fit(X_scaled, y_skl)
    
    print(f"Coeficientes Ridge: {ridge.coef_}")
    print(f"Coeficientes Lasso: {lasso.coef_}")
    print("Nota: Se o Lasso zerou algum coeficiente, essa variável é irrelevante para o modelo.")

    # ==============================================================================
    # 4. GLM: REGRESSÃO DE POISSON (Para Contagem de Falhas)
    # ==============================================================================
    print("\n>>> 4. Regressão de Poisson (Modelando Contagens)")
    # Variável Resposta: 'falha_reportada' (0, 1, 2...) -> Não é contínua, é discreta.
    # Regressão Linear comum falharia aqui.
    
    modelo_poisson = smf.glm(formula="falha_reportada ~ temperatura_c + eficiencia_turbina", 
                             data=df, 
                             family=sm.families.Poisson()).fit()
    
    print(modelo_poisson.summary().tables[1])
    print("Interpretação: Coeficientes positivos indicam aumento no risco de falha.")

    # ==============================================================================
    # 5. REGRESSÃO LOGÍSTICA (Classificação Binária)
    # ==============================================================================
    print("\n>>> 5. Regressão Logística (Classificação de Risco)")
    # Criar target binário: 1 se eficiência < 0.85 (Risco), 0 caso contrário
    df['risco_critico'] = (df['eficiencia_turbina'] < 0.85).astype(int)
    
    X_log = df[['temperatura_c', 'nivel_reservatorio_m']]
    y_log = df['risco_critico']
    
    log_reg = LogisticRegression()
    log_reg.fit(X_log, y_log)
    
    preds = log_reg.predict(X_log)
    acc = accuracy_score(y_log, preds)
    print(f"Acurácia do modelo de risco: {acc*100:.2f}%")
    print("Matriz de Confusão:")
    print(confusion_matrix(y_log, preds))

    # ==============================================================================
    # 6. REGRESSÃO QUANTÍLICA (Gestão de Risco Extremo)
    # ==============================================================================
    print("\n>>> 6. Regressão Quantílica (Previsão do Pior Cenário)")
    # A regressão comum prevê a MÉDIA. 
    # Em energia, queremos saber o MÍNIMO garantido (Risco).
    # Vamos prever o quantil 0.05 (os 5% piores casos de geração).
    
    mod_quant = smf.quantreg('geracao_mw ~ nivel_reservatorio_m + eficiencia_turbina', df)
    res_quant = mod_quant.fit(q=0.05)
    
    print(res_quant.summary().tables[1])
    
    # Visualização
    print("\nGerando gráfico de Regressão Quantílica vs OLS (Média)...")
    plt.figure(figsize=(10, 6))
    
    # Dados reais
    plt.scatter(df['nivel_reservatorio_m'], df['geracao_mw'], alpha=0.2, label='Dados Reais')
    
    # Previsão da Média (OLS - Regressão Linear Simples)
    res_ols = smf.ols('geracao_mw ~ nivel_reservatorio_m + eficiencia_turbina', df).fit()
    df['pred_media'] = res_ols.predict(df)
    
    # Previsão do Quantil 0.05
    df['pred_pior_caso'] = res_quant.predict(df)
    
    # Ordenar para plotar linha
    df_sorted = df.sort_values('nivel_reservatorio_m')
    
    plt.plot(df_sorted['nivel_reservatorio_m'], df_sorted['pred_media'], 'r--', linewidth=2, label='Previsão Média (OLS)')
    plt.plot(df_sorted['nivel_reservatorio_m'], df_sorted['pred_pior_caso'], 'k-', linewidth=2, label='Previsão Pessimista (Quantil 0.05)')
    
    plt.title("Regressão: Média vs Risco Extremo (Quantílica)")
    plt.xlabel("Nível do Reservatório")
    plt.ylabel("Geração (MW)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_regression_lab()