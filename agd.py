import numpy as np
import populacao as pp
import cruzamentos as cr
import mutacoes as mt
import selecao as sl

# =========================================================
#                       AG Com diversidade
# =========================================================

def executar_ag_diversidade(funcao_objetivo, dimensoes, li, ls,
                            pop_tam=50, pc=0.8, pm=0.05,
                            k_torneio=3, taxa_restart=0.05,
                            lim_estagnacao=15):

    max_fes = 10000 * dimensoes
    max_geracoes = max_fes // pop_tam
    #max_geracoes = 6000
    # população inicial
    populacao = pp.inicializar_populacao(
        pop_tam, dimensoes, li, ls, 48 #seed fixa em ambos agd e agc
    )

    fitness = np.array([funcao_objetivo(ind) for ind in populacao])

    hist_melhor = []
    melhor_global = np.inf
    sem_melhoria = 0  # contador de estagnação

    for gen in range(max_geracoes):

        # -------------------------
        # melhor da geração
        # -------------------------
        id_melhor = np.argmin(fitness)
        melhor_gen = fitness[id_melhor]

        hist_melhor.append(melhor_gen)

        if melhor_gen < melhor_global:
            melhor_global = melhor_gen
            sem_melhoria = 0
        else:
            sem_melhoria += 1

        # critério de parada
        if melhor_global < 1e-8:
            break

        # -------------------------
        # mutação adaptativa
        # -------------------------
        pm_adapt = pm

        if sem_melhoria > lim_estagnacao:
            pm_adapt = min(0.3, pm * 3)  # aumenta mutação
        elif gen < max_geracoes * 0.6:
            pm_adapt = pm * 0.5  # exploração leve no início

        # -------------------------
        # elitismo
        # -------------------------
        elite = np.copy(populacao[id_melhor])
        elite_fit = fitness[id_melhor]

        # -------------------------
        # seleção
        # -------------------------
        pop_sel = sl.selecao_torneio(populacao, fitness, k_torneio)

        nova_pop = np.empty_like(pop_sel)

        # -------------------------
        # reprodução
        # -------------------------
        for i in range(0, pop_tam, 2):

            pai1 = pop_sel[i]
            pai2 = pop_sel[(i + 1) % pop_tam]

            # crossover
            if np.random.rand() < pc:
                if np.random.randint(0, 2) == 0:
                    f1, f2 = cr.cruzamento_aritmetico(pai1, pai2)
                else:
                    f1, f2 = cr.cruzamento_simples(pai1, pai2)
            else:
                f1, f2 = np.copy(pai1), np.copy(pai2)

            # -------------------------
            # mutação (com diversidade)
            # -------------------------
            if np.random.rand() < pm_adapt:
                if np.random.rand() < 0.5:
                    f1 = mt.mutacao_uniforme(f1, pm_adapt, li, ls)
                else:
                    f1 = mt.mutacao_nao_uniforme(f1, gen, max_geracoes, li, ls, pm_adapt)

            if np.random.rand() < pm_adapt:
                if max_geracoes*0.8 >= gen:
                    f2 = mt.mutacao_uniforme(f2, pm_adapt, li, ls)
                else:
                    f2 = mt.mutacao_nao_uniforme(f2, gen, max_geracoes, li, ls, pm_adapt)

            nova_pop[i] = f1
            if i + 1 < pop_tam:
                nova_pop[i + 1] = f2

        # -------------------------
        # avaliação
        # -------------------------
        fitness_new = np.array([funcao_objetivo(ind) for ind in nova_pop])

        # -------------------------
        # elitismo (garantido)
        # -------------------------
        id_pior = np.argmax(fitness_new)
        nova_pop[id_pior] = elite
        fitness_new[id_pior] = elite_fit

        # -------------------------
        # REINICIALIZAÇÃO (diversidade forte)
        # -------------------------
        if sem_melhoria > lim_estagnacao:
            n_restart = int(taxa_restart * pop_tam)

            for i in range(n_restart):
                idx = np.random.randint(0, pop_tam)
                nova_pop[idx] = np.random.uniform(li, ls, dimensoes)
                fitness_new[idx] = funcao_objetivo(nova_pop[idx])

        # atualização
        populacao = nova_pop
        fitness = fitness_new

    melhor_id = np.argmin(fitness)

    return fitness[melhor_id], hist_melhor