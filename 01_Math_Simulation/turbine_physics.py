import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

def run_turbine_simulation():
    print("--- INICIANDO SIMULAÇÃO FÍSICA SIMBÓLICA (SYMPY) ---\n")
    
    # Definindo variáveis simbólicas (o coração do SymPy)
    t = sp.symbols('t', real=True, positive=True) # Tempo
    k = sp.symbols('k', real=True, positive=True) # Constante de decaimento
    T_amb, T_ini = sp.symbols('T_amb T_ini', real=True) # Temperaturas
    omega = sp.symbols('omega', real=True) # Frequência angular

    # ==============================================================================
    # 1. FUNÇÕES EXPONENCIAIS E LIMITES (Lei de Resfriamento e Desgaste)
    # ==============================================================================
    print(">>> 1. Análise de Desgaste e Resfriamento (Exponencial & Limites)")
    
    # Modelo: A eficiência E(t) cai exponencialmente com o tempo sem manutenção
    # E(t) = 100 * e^(-k*t)
    Eficiencia = 100 * sp.exp(-k * t)
    
    print(f"Função de Eficiência: E(t) = {Eficiencia}")
    
    # Derivada: Qual a velocidade da perda de eficiência no instante t?
    taxa_perda = sp.diff(Eficiencia, t)
    print(f"Derivada (Taxa de Desgaste): dE/dt = {taxa_perda}")
    
    # Limite: O que acontece com a eficiência quando o tempo tende ao infinito?
    limite_infinito = sp.limit(Eficiencia, t, sp.oo)
    print(f"Limite quando t -> infinito: {limite_infinito} (A turbina para eventualmente)")
    print("-" * 30)

    # ==============================================================================
    # 2. TRIGONOMETRIA E DERIVADAS (Geração de Tensão AC)
    # ==============================================================================
    print(">>> 2. Análise de Geração de Energia (Trigonometria)")
    
    # Modelo: Tensão V(t) = Amplitude * sen(omega * t)
    amplitude = 13800 # 13.8 kV
    Tensao = amplitude * sp.sin(omega * t)
    
    print(f"Função de Tensão AC: V(t) = {Tensao}")
    
    # Derivada: A taxa de variação da tensão (importante para indução magnética)
    dV_dt = sp.diff(Tensao, t)
    print(f"Taxa de variação da tensão (dV/dt): {dV_dt}")
    print("-" * 30)

    # ==============================================================================
    # 3. INTEGRAIS (Cálculo de Energia Total Acumulada)
    # ==============================================================================
    print(">>> 3. Cálculo de Energia Total (Integrais)")
    
    # Suponha que a Potência P(t) em MW varia conforme uma função quadrática
    # durante o 'ramp-up' (ligando a turbina): P(t) = -t^2 + 10t
    # Queremos saber a ENERGIA total (MWh) gerada entre t=0 e t=10 horas.
    # Energia = Integral(Potencia) dt
    
    Potencia = -t**2 + 10*t
    print(f"Curva de Potência (Ramp-up): P(t) = {Potencia}")
    
    # Integral Indefinida (Fórmula Geral da Energia)
    Energia_Func = sp.integrate(Potencia, t)
    print(f"Função Energia (Integral Indefinida): {Energia_Func} + C")
    
    # Integral Definida (Valor numérico entre 0 e 10 horas)
    Energia_Total = sp.integrate(Potencia, (t, 0, 10))
    print(f"Energia Total gerada em 10h (Integral Definida 0->10): {Energia_Total} MWh")
    print("-" * 30)

    # ==============================================================================
    # 4. VISUALIZAÇÃO (Transformando Matemática Simbólica em Gráfico)
    # ==============================================================================
    print(">>> 4. Gerando Gráficos das Funções Matemáticas...")
    
    # Converter funções SymPy para funções Python numéricas (Lambdify)
    # Vamos usar k=0.1 e omega=60Hz (aprox 377 rad/s) para o plot
    
    # Plot 1: Eficiência
    f_eff = sp.lambdify(t, Eficiencia.subs(k, 0.1), 'numpy')
    t_vals = np.linspace(0, 50, 100)
    y_eff = f_eff(t_vals)
    
    # Plot 2: Potência (Ramp-up)
    f_pot = sp.lambdify(t, Potencia, 'numpy')
    t_vals_pot = np.linspace(0, 10, 100)
    y_pot = f_pot(t_vals_pot)
    
    # Plot 3: Área sob a curva (Integral)
    # Preencheremos a área para mostrar visualmente o conceito de integral
    
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Decaimento Exponencial
    plt.subplot(1, 2, 1)
    plt.plot(t_vals, y_eff, 'r-', label=r'$E(t) = 100 e^{-0.1t}$')
    plt.title("Decaimento da Eficiência (Função Exponencial)")
    plt.xlabel("Tempo (meses)")
    plt.ylabel("Eficiência (%)")
    plt.grid(True)
    plt.legend()
    
    # Subplot 2: Integral da Potência
    plt.subplot(1, 2, 2)
    plt.plot(t_vals_pot, y_pot, 'b-', label=r'$P(t) = -t^2 + 10t$')
    plt.fill_between(t_vals_pot, y_pot, alpha=0.3, color='blue', label='Energia Total (Integral)')
    plt.title("Geração de Energia (Integral Definida)")
    plt.xlabel("Tempo (horas)")
    plt.ylabel("Potência (MW)")
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    print("Simulação Física concluída com sucesso.")

if __name__ == "__main__":
    run_turbine_simulation()