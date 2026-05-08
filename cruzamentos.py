import numpy as np

def cruzamento_simples(pai1, pai2):

    dimensao = len(pai1)

    if dimensao < 2:
        return np.copy(pai1), np.copy(pai2)

    corte = np.random.randint(1, dimensao)

    filho1 = np.copy(pai1)
    filho2 = np.copy(pai2)

    filho1[corte:] = pai2[corte:]
    filho2[corte:] = pai1[corte:]

    return filho1, filho2

def cruzamento_aritmetico(pai1, pai2):

    r = np.random.rand()

    filho1 = r * pai1 + (1 - r) * pai2
    filho2 = r * pai2 + (1 - r) * pai1

    return filho1, filho2