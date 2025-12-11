import pandas as pd
import numpy as np
import os
import sys

def gerar_dados_hidreletrica():
    print("--- Iniciando Geração de Dados Robustos ---")
    
    # 1. Configuração de Caminho (Robustez para rodar de qualquer lugar)
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        current_dir = os.getcwd() # Fallback para ambientes interativos
        
    output_file = os.path.join(current_dir, 'simulation_data.csv')
    print(f"Diretório alvo: {current_dir}")

    # 2. Configurações da Simulação
    np.random.seed(42) # Semente para reprodutibilidade
    anos = 5
    dias_totais = 365 * anos
    data_inicial = '2020-01-01'
    
    print(f"Gerando simulação para {anos} anos ({dias_totais} registros)...")

    # Datas
    datas = pd.date_range(start=data_inicial, periods=dias_totais, freq='D')
    time_idx = np.arange(dias_totais)

    # ----------------------------------------------------------------
    # 3. Geração das Variáveis (Física + Estocástica)
    # ----------------------------------------------------------------

    # A. Temperatura (Sazonalidade Senoidal + Tendência Linear + Ruído)
    # Verão no início/fim do ano (Hemisfério Sul)
    sazonalidade_temp = 8 * np.cos(2 * np.pi * (time_idx) / 365) 
    tendencia_climatica = 0.001 * time_idx # Ligeiro aquecimento global simulado
    ruido_temp = np.random.normal(0, 2, dias_totais)
    temperatura = 25 + sazonalidade_temp + tendencia_climatica + ruido_temp

    # B. Chuva (Distribuição Gamma - Assimétrica positiva)
    # Mais chuva no verão
    fator_sazonal_chuva = 1 + 0.6 * np.cos(2 * np.pi * (time_idx) / 365)
    # Shape=2, Scale=5 gera valores positivos com cauda longa
    chuva_base = np.random.gamma(shape=1.5, scale=4, size=dias_totais) 
    # Adiciona zeros (dias sem chuva) para realismo (30% dos dias sem chuva)
    mask_seca = np.random.rand(dias_totais) < 0.3
    chuva = chuva_base * fator_sazonal_chuva
    chuva[mask_seca] = 0.0

    # C. Eficiência da Turbina (Decaimento Exponencial + Manutenções)
    # A eficiência cai, mas sobe quando há manutenção (a cada ~365 dias)
    eficiencia = []
    eff_atual = 0.98
    for t in range(dias_totais):
        eff_atual -= 0.0001 # Desgaste diário
        # Choque aleatório de problema técnico
        if np.random.rand() < 0.01: 
            eff_atual -= 0.02
        # Manutenção anual recupera eficiência
        if t > 0 and t % 365 == 0:
            eff_atual = 0.96 + np.random.normal(0, 0.01)
        
        # Clip para limites físicos (0 a 1)
        eff_atual = max(0.6, min(1.0, eff_atual))
        eficiencia.append(eff_atual)
    eficiencia = np.array(eficiencia)

    # D. Nível do Reservatório (Acumulação - Lógica de Integração)
    # Variação = Entrada (Chuva) - Saída (Vazão p/ Energia) - Evaporação
    nivel = []
    vol_atual = 100.0 # Metros
    for i, c in enumerate(chuva):
        entrada = c * 0.8 # Nem toda chuva vira nível (absorção do solo)
        saida_turbinas = 4.0 # Vazão constante necessária
        evaporacao = 0.1 * (temperatura[i] / 25) # Mais calor = mais evaporação
        
        delta = entrada - saida_turbinas - evaporacao
        vol_atual += delta
        
        # Controle de Comportas (Limites de segurança)
        if vol_atual > 180: vol_atual = 180 # Vertedouro aberto
        if vol_atual < 40: vol_atual = 40   # Nível morto
        
        nivel.append(vol_atual)
    nivel = np.array(nivel)

    # E. Geração de Energia (MW)
    # Física simplificada: P = rendimento * densidade * gravidade * vazão * altura
    # Assumindo vazão constante e focando na altura (queda d'água)
    geracao = (nivel * 5.0 * eficiencia) + np.random.normal(0, 5, dias_totais)
    geracao = np.maximum(geracao, 0) # Não existe geração negativa

    # F. Falhas e Manutenção (Poisson / Binomial)
    # Risco aumenta com Temperatura Alta E Baixa Eficiência
    score_risco = (temperatura / 40) + (1 - eficiencia) * 5
    # Normalizando probabilidade
    prob_falha = 1 / (1 + np.exp(-(score_risco - 4))) # Sigmoid para probabilidade
    falhas = np.random.binomial(n=1, p=prob_falha * 0.3) # 0 ou 1 falha grave por dia

    # ----------------------------------------------------------------
    # 4. Criação do DataFrame e Salvamento
    # ----------------------------------------------------------------
    df = pd.DataFrame({
        'data': datas,
        'temperatura_c': np.round(temperatura, 2),
        'chuva_mm': np.round(chuva, 2),
        'nivel_reservatorio_m': np.round(nivel, 2),
        'eficiencia_turbina': np.round(eficiencia, 4),
        'geracao_mw': np.round(geracao, 2),
        'falha_reportada': falhas
    })

    # Validação Final
    if df.isnull().values.any():
        print("AVISO: Dados nulos detectados. Preenchendo com forward fill...")
        df = df.fillna(method='ffill')

    print(f"Amostra dos dados:\n{df.head()}")

    try:
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"\n[SUCESSO] Arquivo gerado em: {output_file}")
        print(f"Total de linhas: {len(df)}")
    except PermissionError:
        print("\n[ERRO] Permissão negada. Feche o arquivo CSV se ele estiver aberto no Excel.")
    except Exception as e:
        print(f"\n[ERRO] Falha inesperada ao salvar: {e}")

if __name__ == "__main__":
    gerar_dados_hidreletrica()