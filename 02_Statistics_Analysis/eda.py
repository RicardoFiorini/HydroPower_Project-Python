import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, poisson
import os

def run_eda():
    print("--- INICIANDO ANÁLISE EXPLORATÓRIA DE DADOS (EDA) ---\n")

    # 1. Carregamento Robusto
    try:
        # Tenta achar o arquivo subindo um nível da pasta atual
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, 'data', 'simulation_data.csv')
        df = pd.read_csv(file_path, parse_dates=['data'])
        print(f"Dados carregados com sucesso: {df.shape}")
    except FileNotFoundError:
        print("ERRO: Arquivo 'simulation_data.csv' não encontrado. Rode o gerador primeiro.")
        return

    # ==============================================================================
    # 2. ESTATÍSTICA DESCRITIVA (Tendência Central e Dispersão)
    # ==============================================================================
    print("\n>>> 2. Medidas de Tendência Central e Dispersão")
    
    coluna_foco = 'geracao_mw'
    dados = df[coluna_foco]

    # Cálculos Manuais (para demonstrar a matemática) vs Pandas
    media = dados.mean()
    mediana = dados.median()
    moda = dados.mode()[0]
    variancia = dados.var()
    desvio_padrao = dados.std()
    amplitude = dados.max() - dados.min()

    print(f"Variável: {coluna_foco}")
    print(f"  Média (μ): {media:.2f} MW")
    print(f"  Mediana: {mediana:.2f} MW")
    print(f"  Moda: {moda:.2f} MW")
    print(f"  Variância (σ²): {variancia:.2f}")
    print(f"  Desvio Padrão (σ): {desvio_padrao:.2f}")
    print(f"  Amplitude: {amplitude:.2f}")

    # ==============================================================================
    # 3. TEORIA DOS CONJUNTOS (Intersecção de Eventos)
    # ==============================================================================
    print("\n>>> 3. Análise via Teoria dos Conjuntos")
    
    # Conjunto A: Dias com Chuva Alta (> 8 mm)
    set_chuva = set(df[df['chuva_mm'] > 8].index)
    
    # Conjunto B: Dias com Baixa Eficiência (< 80%)
    set_baixa_eff = set(df[df['eficiencia_turbina'] < 0.80].index)
    
    # Intersecção (A ∩ B): Dias chuvosos ONDE a turbina estava ruim
    # Isso é crucial para manutenção: perdemos oportunidade de gerar energia?
    interseccao = set_chuva.intersection(set_baixa_eff)
    
    print(f"Dias de muita chuva (Oportunidade): {len(set_chuva)}")
    print(f"Dias de baixa eficiência (Problema): {len(set_baixa_eff)}")
    print(f"Dias perdidos (Chuva Alta E Baixa Eficiência): {len(interseccao)}")
    
    # Visualizando Intersecção (Diagrama de Venn lógico via Scatterplot)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='chuva_mm', y='eficiencia_turbina', alpha=0.5)
    
    # Destacar a intersecção
    df_inter = df.loc[list(interseccao)]
    plt.scatter(df_inter['chuva_mm'], df_inter['eficiencia_turbina'], color='red', label='A ∩ B (Perda Crítica)')
    
    plt.axvline(8, color='blue', linestyle='--', label='Limiar Chuva')
    plt.axhline(0.8, color='green', linestyle='--', label='Limiar Eficiência')
    plt.title("Conjuntos: Intersecção entre Oportunidade (Chuva) e Falha (Eficiência)")
    plt.legend()
    plt.show()

    # ==============================================================================
    # 4. ANÁLISE DE OUTLIERS (Boxplot e IQR)
    # ==============================================================================
    print("\n>>> 4. Detecção de Outliers (Método IQR)")
    
    # Quartis
    Q1 = dados.quantile(0.25)
    Q3 = dados.quantile(0.75)
    IQR = Q3 - Q1 # Intervalo Interquartil
    
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    
    outliers = dados[(dados < limite_inferior) | (dados > limite_superior)]
    
    print(f"Q1: {Q1:.2f} | Q3: {Q3:.2f} | IQR: {IQR:.2f}")
    print(f"Limites para Outliers: < {limite_inferior:.2f} ou > {limite_superior:.2f}")
    print(f"Quantidade de Outliers detectados: {len(outliers)}")

    plt.figure(figsize=(8, 4))
    sns.boxplot(x=dados, color='orange')
    plt.title(f"Boxplot de {coluna_foco} (Visualização de Quartis e Outliers)")
    plt.show()

    # ==============================================================================
    # 5. DISTRIBUIÇÕES DE PROBABILIDADE
    # ==============================================================================
    print("\n>>> 5. Ajuste de Distribuições de Probabilidade")
    
    # A. Distribuição Contínua (Normal/Gaussiana) - Temperatura
    # Teorema Central do Limite sugere que fenômenos naturais tendem à Normal
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    mu, std = norm.fit(df['temperatura_c']) # Ajuste dos parâmetros
    
    # Histograma real
    sns.histplot(df['temperatura_c'], stat="density", kde=False, color='skyblue', label='Dados Reais')
    
    # Curva Teórica (PDF)
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'k', linewidth=2, label=f'Normal Fit\n$\mu={mu:.1f}, \sigma={std:.1f}$')
    plt.title('Distribuição Contínua (Temperatura)')
    plt.legend()

    # B. Distribuição Discreta (Poisson) - Falhas
    # Eventos raros em um intervalo de tempo seguem Poisson
    plt.subplot(1, 2, 2)
    
    # Contagem de dias com 0, 1, 2... falhas
    contagem_falhas = df['falha_reportada'].value_counts().sort_index()
    x_pos = contagem_falhas.index
    
    # Histograma real (Discreto)
    plt.bar(x_pos, contagem_falhas/len(df), alpha=0.6, color='salmon', label='Freq. Observada')
    
    # Teórica de Poisson
    lambda_poisson = df['falha_reportada'].mean() # Média de ocorrências
    dist_poisson = [poisson.pmf(k, lambda_poisson) for k in x_pos]
    
    plt.plot(x_pos, dist_poisson, 'ro-', label=f'Poisson Fit ($\lambda={lambda_poisson:.2f}$)')
    plt.title('Distribuição Discreta (Falhas)')
    plt.xlabel('Número de falhas por dia')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    print("Análise Exploratória Concluída.")

if __name__ == "__main__":
    run_eda()