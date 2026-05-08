import numpy as np

def inicializar_populacao(tamanho_populacao, dimensoes, limite_inferior, limite_superior, seed=None):
    #gera numeros aleatórios fixos dependendo da seed enviada
    gerador = np.random.default_rng(seed)

    #gera população do tipo float
    populacao = gerador.uniform(
        limite_inferior,
        limite_superior,
        (tamanho_populacao, dimensoes)
    ).astype(float)
   
    return populacao #retorna populacao