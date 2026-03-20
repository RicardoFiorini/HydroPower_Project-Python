# HydroPower Project
O **HydroPower Project** é um software de simulação e cálculo técnico desenvolvido para estimar a geração de energia em sistemas hidrelétricos. Ele permite que o usuário insira dados ambientais e técnicos para obter resultados imediatos sobre a capacidade de produção energética.
## Funcionalidades

- Cálculo de potência teórica e real (considerando perdas).
- Conversão automática de unidades de medida.
- Interface otimizada para entrada de dados de vazão e desnível.
- Relatório de eficiência baseada em diferentes tipos de turbinas.

## Fórmula Base Utilizada
O sistema utiliza a equação fundamental da hidropotência para os cálculos:
`P = n * p * g * Q * H`
*Onde: P = Potência, n = Eficiência, p = Densidade da água, g = Gravidade, Q = Vazão e H = Queda d'água.*
## Tecnologias
| Recurso | Aplicação |
| --- | --- |
| Python 3.x | Core do processamento matemático |
| Math Lib | Funções avançadas de cálculo |
## Progresso do Desenvolvimento
- [x] Motor de cálculo principal
- [x] Suporte a unidades métricas
- [ ] Implementação de gráficos de geração sazonal
- [ ] Interface gráfica para exportação de relatórios
> [!TIP]
> Dica: Lembre-se de sempre considerar a eficiência da turbina (n) para obter resultados mais próximos da realidade física do projeto!
