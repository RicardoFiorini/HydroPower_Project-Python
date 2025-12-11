import numpy as np
import matplotlib.pyplot as plt

def run_grid_stability():
    print("--- INICIANDO ANÁLISE DE ESTABILIDADE (ÁLGEBRA LINEAR) ---\n")

    # ==============================================================================
    # 1. SISTEMAS LINEARES: O Problema dos 3 Tanques (Ax = B)
    # ==============================================================================
    print(">>> 1. Controle de Fluxo: Resolvendo Sistema de Equações Lineares")
    
    # Imagine 3 tanques interconectados. As equações de fluxo são:
    # 3x + 1y + 1z = 40 (Tanque A recebe muita pressão interna)
    # 2x + 4y + 1z = 50 (Tanque B equilibrado)
    # 1x + 2y + 5z = 30 (Tanque C dreno maior)
    # Onde x, y, z são as vazões que precisamos descobrir.

    # Matriz dos Coeficientes (A)
    A = np.array([
        [3, 1, 1],
        [2, 4, 1],
        [1, 2, 5]
    ])
    
    # Vetor das Constantes (B)
    B = np.array([40, 50, 30])

    print(f"Matriz A (Coeficientes):\n{A}")
    print(f"Vetor B (Pressões):\n{B}\n")

    # --- CONCEITO: Determinante e Teorema de Laplace ---
    # O determinante diz se o sistema tem solução única. Se det=0, a matriz é singular (sem inversa).
    det_A = np.linalg.det(A)
    print(f"Determinante de A: {det_A:.2f}")
    if np.isclose(det_A, 0):
        print("ERRO: O sistema não tem solução única!")
        return

    # --- TÉCNICA 1: Matriz Inversa (A^-1 * B = x) ---
    # Se Ax = B, então x = A^-1 * B
    A_inv = np.linalg.inv(A)
    solucao_inversa = np.dot(A_inv, B)
    print(f"\nSolução via Matriz Inversa (x, y, z): {solucao_inversa}")

    # --- TÉCNICA 2: Regra de Cramer (Didática) ---
    print("\nAplicando Regra de Cramer (Substituição de Colunas)...")
    # Para achar X, trocamos a 1ª coluna de A pelo vetor B e calculamos o det
    A_temp_x = A.copy()
    A_temp_x[:, 0] = B  # Substitui coluna 0
    det_x = np.linalg.det(A_temp_x)
    x_cramer = det_x / det_A
    
    # Para achar Y, trocamos a 2ª coluna
    A_temp_y = A.copy()
    A_temp_y[:, 1] = B  # Substitui coluna 1
    det_y = np.linalg.det(A_temp_y)
    y_cramer = det_y / det_A
    
    # Para achar Z, trocamos a 3ª coluna
    A_temp_z = A.copy()
    A_temp_z[:, 2] = B  # Substitui coluna 2
    det_z = np.linalg.det(A_temp_z)
    z_cramer = det_z / det_A

    print(f"Solução via Cramer: x={x_cramer:.2f}, y={y_cramer:.2f}, z={z_cramer:.2f}")
    print("-" * 30)

    # ==============================================================================
    # 2. AUTOVALORES E AUTOVETORES (Análise de Ressonância)
    # ==============================================================================
    print(">>> 2. Análise de Vibração da Turbina (Autovalores)")
    
    # A Matriz de Estado (M) representa a física de rotação e rigidez do eixo da turbina.
    # Se um autovalor for positivo real grande, o sistema pode explodir (instabilidade).
    # Se houver parte imaginária, o sistema oscila.
    
    M = np.array([
        [2, -1, 0],
        [-1, 2, -1],
        [0, -1, 2]
    ])
    print(f"Matriz de Rigidez do Eixo (M):\n{M}")
    
    # Cálculo
    autovalores, autovetores = np.linalg.eig(M)
    
    print("\n--- Resultados da Análise Espectral ---")
    for i, val in enumerate(autovalores):
        print(f"Modo de Vibração {i+1}: Autovalor = {val:.2f}")
        print(f"   -> Forma do modo (Autovetor): {autovetores[:, i]}")

    # Interpretação Física
    print("\nInterpretação:")
    if np.all(autovalores > 0):
        print("A matriz é Positiva Definida. O sistema tende a oscilar de forma estável.")
    else:
        print("ALERTA: Autovalores negativos ou nulos detectados. Risco de instabilidade!")

    # ==============================================================================
    # 3. VISUALIZAÇÃO (Transformação Linear)
    # ==============================================================================
    # Vamos visualizar como a matriz A transforma um quadrado unitário (geometria)
    plot_transformacao_linear(A)

def plot_transformacao_linear(Matriz_A):
    # Simplificando para 2D para visualização (pegando submatriz 2x2 superior)
    A_2d = Matriz_A[0:2, 0:2]
    
    # Pontos de um quadrado unitário
    quadrado = np.array([
        [0, 0], [1, 0], [1, 1], [0, 1], [0, 0] # Fecha o quadrado
    ]).T
    
    # Aplicar transformação (Multiplicação Matricial)
    # Novo_Ponto = Matriz * Ponto_Antigo
    quadrado_transformado = np.dot(A_2d, quadrado)
    
    plt.figure(figsize=(8, 4))
    
    # Original
    plt.subplot(1, 2, 1)
    plt.plot(quadrado[0, :], quadrado[1, :], 'b-o')
    plt.title("Espaço Original (Base Canônica)")
    plt.grid(True)
    plt.xlim(-1, 5)
    plt.ylim(-1, 5)
    
    # Transformado
    plt.subplot(1, 2, 2)
    plt.plot(quadrado_transformado[0, :], quadrado_transformado[1, :], 'r-o')
    plt.title(f"Espaço Transformado pela Matriz\n(Distorção Linear)")
    plt.grid(True)
    plt.xlim(-1, 5)
    plt.ylim(-1, 5)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_grid_stability()