import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_hypothesis_testing():
    print("--- INICIANDO TESTES DE HIPÓTESE E INFERÊNCIA ---\n")

    # 1. Carregar Dados
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, 'data', 'simulation_data.csv')
        df = pd.read_csv(file_path, parse_dates=['data'])
    except FileNotFoundError:
        print("Erro ao carregar dados.")
        return

    # Preparar coluna de Mês para separar estações
    df['mes'] = df['data'].dt.month

    # ==============================================================================
    # 1. INTERVALO DE CONFIANÇA (Estimativa Populacional)
    # ==============================================================================
    print(">>> 1. Intervalo de Confiança (Confidence Interval)")
    
    # Pergunta: Qual é a verdadeira média de geração de energia da usina?
    # Não apenas a média da amostra, mas a média "real" com margem de erro.
    
    dados_geracao = df['geracao_mw']
    
    # Parâmetros
    confianca = 0.95 # 95% de certeza
    n = len(dados_geracao)
    media_amostra = np.mean(dados_geracao)
    erro_padrao = stats.sem(dados_geracao) # Standard Error of the Mean
    
    # Cálculo usando a distribuição T de Student (mais robusta que Normal para inferência)
    intervalo = stats.t.interval(confidence=confianca, df=n-1, loc=media_amostra, scale=erro_padrao)
    
    print(f"Média da Amostra: {media_amostra:.2f} MW")
    print(f"Margem de Erro: +/- {(intervalo[1] - media_amostra):.2f} MW")
    print(f"Intervalo de Confiança (95%): {intervalo[0]:.2f} MW a {intervalo[1]:.2f} MW")
    print("INTERPRETAÇÃO: Se repetíssemos essa medição infinitas vezes, 95% das vezes a média real cairia aqui dentro.")
    print("-" * 30)

    # ==============================================================================
    # 2. TESTE DE HIPÓTESE (Teste T para Amostras Independentes)
    # ==============================================================================
    print("\n>>> 2. Teste de Hipótese (Comparação de Médias)")
    
    # Hipótese: A geração de energia no VERÃO é estatisticamente diferente do INVERNO?
    # H0 (Hipótese Nula): Média_Verão = Média_Inverno (Não há diferença real)
    # H1 (Hipótese Alternativa): Média_Verão != Média_Inverno (Há diferença significativa)
    
    # Definindo grupos (Hemisfério Sul)
    # Verão: Dez(12), Jan(1), Fev(2)
    # Inverno: Jun(6), Jul(7), Ago(8)
    grupo_verao = df[df['mes'].isin([12, 1, 2])]['geracao_mw']
    grupo_inverno = df[df['mes'].isin([6, 7, 8])]['geracao_mw']
    
    print(f"Amostras Verão: {len(grupo_verao)} dias")
    print(f"Amostras Inverno: {len(grupo_inverno)} dias")
    print(f"Média Verão: {grupo_verao.mean():.2f} MW")
    print(f"Média Inverno: {grupo_inverno.mean():.2f} MW")
    
    # Aplicando o T-Test (scipy.stats.ttest_ind)
    # equal_var=False assume que as variâncias dos grupos não são iguais (Teste de Welch)
    t_stat, p_valor = stats.ttest_ind(grupo_verao, grupo_inverno, equal_var=False)
    
    print(f"\nEstatística T: {t_stat:.4f}")
    print(f"P-Valor (P-Value): {p_valor:.10f}") # Formatação para mostrar muitos decimais
    
    # Tomada de Decisão
    alpha = 0.05 # Nível de significância (5%)
    
    print("\n--- CONCLUSÃO ---")
    if p_valor < alpha:
        print("RESULTADO: Rejeitamos a Hipótese Nula (H0).")
        print("Existe uma diferença ESTATISTICAMENTE SIGNIFICATIVA entre Verão e Inverno.")
        if t_stat > 0:
            print("O Verão gera comprovadamente mais energia.")
        else:
            print("O Inverno gera comprovadamente mais energia.")
    else:
        print("RESULTADO: Falhamos em rejeitar H0.")
        print("Não há evidência suficiente para dizer que as estações diferem (a diferença pode ser sorte).")

    # ==============================================================================
    # 3. VISUALIZAÇÃO DOS GRUPOS
    # ==============================================================================
    plt.figure(figsize=(10, 6))
    
    # Plotar as distribuições (KDE - Kernel Density Estimate)
    sns.kdeplot(grupo_verao, shade=True, label='Verão', color='orange')
    sns.kdeplot(grupo_inverno, shade=True, label='Inverno', color='blue')
    
    # Marcar as médias
    plt.axvline(grupo_verao.mean(), color='orange', linestyle='--')
    plt.axvline(grupo_inverno.mean(), color='blue', linestyle='--')
    
    plt.title(f"Teste de Hipótese: Distribuição de Geração de Energia\nP-Valor: {p_valor:.2e}")
    plt.xlabel("Geração (MW)")
    plt.ylabel("Densidade")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    run_hypothesis_testing()