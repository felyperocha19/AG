import numpy as np

def selecao_torneio(populacao, fitness, tamanho_torneio=4):
    num_individuos = len(populacao)
    nova_populacao = np.zeros_like(populacao)

    for i in range(num_individuos):

        indices_torneio = np.random.choice(
            num_individuos,
            tamanho_torneio,
            replace=False
        )

        melhor_indice = indices_torneio[
            np.argmin(fitness[indices_torneio])
        ]

        nova_populacao[i] = populacao[melhor_indice]

    return nova_populacao


def selecao_roleta(populacao, fitness):
    num_individuos = len(populacao)
    nova_populacao = np.zeros_like(populacao)

    aptidao_invertida = 1.0 / (fitness + 1e-10)

    probabilidades = aptidao_invertida / np.sum(aptidao_invertida)
    roleta = np.cumsum(probabilidades)

    for i in range(num_individuos):
        r = np.random.rand()
        indice = np.where(roleta >= r)[0][0]
        nova_populacao[i] = populacao[indice]

    return nova_populacao



def selecao_ranking(populacao, fitness):
    num_individuos = len(populacao)
    nova_populacao = np.zeros_like(populacao)

    # melhor -> pior
    indices_ordenados = np.argsort(fitness)

    # melhor recebe maior peso
    ranks = np.arange(num_individuos, 0, -1)

    probabilidades = ranks / np.sum(ranks)
    roleta = np.cumsum(probabilidades)

    for i in range(num_individuos):

        r = np.random.rand()

        indice_rank = np.where(roleta >= r)[0][0]
        indice_escolhido = indices_ordenados[indice_rank]

        nova_populacao[i] = populacao[indice_escolhido]

    return nova_populacao