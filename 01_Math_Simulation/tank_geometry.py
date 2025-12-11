import numpy as np
import matplotlib.pyplot as plt

def run_geometry_analysis():
    print("--- INICIANDO ANÁLISE GEOMÉTRICA (POLINÔMIOS E FUNÇÕES) ---\n")

    # ==============================================================================
    # 1. MODELAGEM POLINOMIAL (O Perfil do Rio)
    # ==============================================================================
    print(">>> 1. Modelando o Leito do Rio com Funções Quadráticas")
    
    # Imagine que fizemos uma sondagem transversal do rio.
    # O perfil se assemelha a uma parábola invertida (côncava para cima).
    # Função: f(x) = ax^2 + bx + c
    # x = distância da margem esquerda
    # f(x) = profundidade (altura do leito em relação ao nível do mar)
    
    def perfil_rio(x):
        # a=0.05 (abertura), b=-2 (deslocamento), c=20 (altura inicial)
        return 0.05 * x**2 - 2 * x + 25

    print("Função definida: f(x) = 0.05x² - 2x + 25")

    # Vamos gerar os pontos x de 0 a 40 metros
    x_coords = np.linspace(0, 40, 100)
    y_coords = perfil_rio(x_coords)

    # ==============================================================================
    # 2. GEOMETRIA ANALÍTICA (Vértice e Raízes)
    # ==============================================================================
    print("\n>>> 2. Calculando Pontos Críticos (Vértice e Largura)")
    
    # O ponto mais fundo do rio é o VÉRTICE da parábola.
    # Matemática: x_v = -b / (2a)
    a, b, c = 0.05, -2, 25
    
    x_vertice = -b / (2 * a)
    y_vertice = perfil_rio(x_vertice)
    
    print(f"Ponto mais fundo (Vértice): x = {x_vertice}m")
    print(f"Profundidade máxima (Y do Vértice): {y_vertice}m")
    
    # Nível da água atual: Vamos supor que a água está na altura y = 15m
    nivel_agua = 15
    print(f"Nível da água atual: {nivel_agua}m")
    
    # Para achar a largura do rio neste nível, resolvemos: ax^2 + bx + c = 15
    # ax^2 + bx + (c - 15) = 0
    # Usando Bhaskara
    delta = b**2 - 4 * a * (c - nivel_agua)
    
    if delta >= 0:
        x1 = (-b - np.sqrt(delta)) / (2 * a)
        x2 = (-b + np.sqrt(delta)) / (2 * a)
        largura = abs(x2 - x1)
        print(f"Margens no nível da água: x1={x1:.2f}m, x2={x2:.2f}m")
        print(f"Largura da superfície do rio: {largura:.2f}m")
    else:
        print("O nível da água está abaixo do leito do rio (Seca total).")

    # ==============================================================================
    # 3. VOLUME APROXIMADO (Sólido de Revolução Simplificado)
    # ==============================================================================
    # Se estendermos esse perfil por 100 metros de comprimento de rio (prisma)
    # Área da seção transversal (aproximada por soma de retângulos - Riemann)
    area_transversal = np.sum((nivel_agua - y_coords[y_coords < nivel_agua]) * (40/100))
    comprimento_rio = 100 # metros
    volume_total = area_transversal * comprimento_rio
    
    print(f"\nVolume estimado no trecho (Geometria): {volume_total:.2f} m³")

    # ==============================================================================
    # 4. POLINÔMIO DE INTERPOLAÇÃO (Data Science Intro)
    # ==============================================================================
    print("\n>>> 4. Reconstrução de Terreno via Regressão Polinomial")
    # Cenário: O sonar do barco leu pontos com ruído. Precisamos achar a curva original.
    
    # Pontos do sonar (com ruído)
    x_sonar = np.array([5, 10, 15, 20, 25, 30, 35])
    y_sonar_real = perfil_rio(x_sonar)
    # Adicionando erro aleatório do sensor
    np.random.seed(42)
    y_sonar_ruido = y_sonar_real + np.random.normal(0, 1.5, len(x_sonar))
    
    print("Pontos lidos pelo sonar (com erro):")
    print(y_sonar_ruido)
    
    # Ajustar um polinômio de grau 2 aos pontos (Estimativa de Mínimos Quadrados)
    # NumPy faz a álgebra linear por trás disso (Matriz de Vandermonde)
    coeficientes_fit = np.polyfit(x_sonar, y_sonar_ruido, 2)
    polinomio_reconstruido = np.poly1d(coeficientes_fit)
    
    print(f"\nEquação reconstruída pelo computador:\n{polinomio_reconstruido}")

    # ==============================================================================
    # 5. VISUALIZAÇÃO
    # ==============================================================================
    plt.figure(figsize=(10, 6))
    
    # 1. Terreno Real
    plt.plot(x_coords, y_coords, 'k--', label='Leito Real (Teórico)')
    
    # 2. Nível da Água
    plt.axhline(y=nivel_agua, color='blue', linestyle='-', alpha=0.5, label='Nível da Água')
    plt.fill_between(x_coords, y_coords, nivel_agua, where=(y_coords < nivel_agua), color='cyan', alpha=0.3)
    
    # 3. Pontos do Sonar
    plt.scatter(x_sonar, y_sonar_ruido, color='red', label='Leitura Sonar (Ruído)')
    
    # 4. Curva Ajustada (Regressão)
    plt.plot(x_coords, polinomio_reconstruido(x_coords), 'r:', linewidth=2, label='Polinômio Ajustado')
    
    # Pontos de interseção (margens)
    if delta >= 0:
        plt.plot([x1, x2], [nivel_agua, nivel_agua], 'bo')
        plt.text(x1, nivel_agua+1, 'Margem Esq')
        plt.text(x2, nivel_agua+1, 'Margem Dir')

    plt.title("Geometria do Reservatório: Perfil Transversal")
    plt.xlabel("Distância (m)")
    plt.ylabel("Altitude (m)")
    plt.gca().invert_yaxis() # Em perfis de rio, é comum inverter o Y ou entender que menor é mais fundo
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    run_geometry_analysis()