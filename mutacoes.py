import numpy as np

def mutacao_uniforme(individuo, pm, li, ls):

    filho = individuo.copy()

    for i in range(len(filho)):
        if np.random.rand() < pm:
            filho[i] = np.random.uniform(li, ls)

    return filho

def mutacao_nao_uniforme(individuo, t, T, li, ls, pm=0.05, b=5):

    individuo_mutado = np.copy(individuo)

    for i in range(len(individuo_mutado)):

        if np.random.rand() < pm:

            r = np.random.rand()

            if np.random.randint(2) == 0:
                y = ls - individuo_mutado[i]
                delta = y * (1 - r ** ((1 - t / T) ** b))
                individuo_mutado[i] += delta
            else:
                y = individuo_mutado[i] - li
                delta = y * (1 - r ** ((1 - t / T) ** b))
                individuo_mutado[i] -= delta

            individuo_mutado[i] = np.clip(individuo_mutado[i], li, ls)

    return individuo_mutado