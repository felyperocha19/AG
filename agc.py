import numpy as np
import populacao as pp
import cruzamentos as cr
import mutacoes as mt
import selecao as sl

def executar_ag(funcao_objetivo, dimensoes, li, ls,
                pop_tam=50, pc=0.8, pm=0.05,):

    max_fes = 10000 * dimensoes
    max_geracoes = max_fes // pop_tam
    #max_geracoes = 6000
    populacao = pp.inicializar_populacao(
        pop_tam, dimensoes, li, ls, 48
    )
    #adiciona o fitness em outra matriz
    fitness = np.array([funcao_objetivo(ind) for ind in populacao])

    hist_melhor = []

    #percorre as geracoes
    for gen in range(max_geracoes):
        
        #condicao de parada 
        if np.min(fitness) < 1e-8:
            break

        # elite
        id_melhor = np.argmin(fitness)#pega a posicao do individuo com melhor fitness
        elite = np.copy(populacao[id_melhor])#copia o melhor individuo para variavel elite
        elite_fit = fitness[id_melhor]#copia o fit do individuo

        hist_melhor.append(np.min(fitness))
        # realiza a selecao dos individuos
        pop_sel = sl.selecao_torneio(populacao, fitness, 4)

        #cria uma novo populacao vazia do tamanho da população selecionada no torneio
        nova_pop = np.empty_like(pop_sel)

        # cruzamento + mutação
        for i in range(0, pop_tam, 2):

            pai1 = pop_sel[i]
            pai2 = pop_sel[i + 1 if i + 1 < pop_tam else 0]

            #avalia a taxa de cruzamento
            if np.random.rand() < pc:
                if np.random.randint(0, 2) == 0:#faz um sorteio para saber qual cruzamento fazer
                    f1, f2 = cr.cruzamento_aritmetico(pai1, pai2)
                else:
                    f1, f2 = cr.cruzamento_simples(pai1, pai2)
            else:#copia os dois selecionados para a nova lista
                f1, f2 = np.copy(pai1), np.copy(pai2)
            
            # -- a mutação vai acontecer sempre continuo.
            f1 = mt.mutacao_uniforme(f1, pm, li, ls)
            f2 = mt.mutacao_uniforme(f2, pm, li, ls)
            """if np.random.randint(0, 2) == 0: #chance de 50% para tipo de mutação
                f1 = mt.mutacao_uniforme(f1, pm, li, ls)
            else:
                f1 = mt.mutacao_nao_uniforme(f1, gen, max_geracoes, li, ls, pm)
                
            if np.random.randint(0, 2) == 0: #chance de 50% para tipo de mutação
                f2 = mt.mutacao_uniforme(f2, pm, li, ls)
            else:
                f2 = mt.mutacao_nao_uniforme(f2, gen, max_geracoes, li, ls, pm)"""

            nova_pop[i] = f1 #adiciona o individuo a população
            if i + 1 < pop_tam:#garante se tem espaço na população para mais 1 individuo
                nova_pop[i + 1] = f2 #adicona o individuo a população
        
        #adicina o fitness da nova população em uma matriz 
        fitness_new = np.array([funcao_objetivo(ind) for ind in nova_pop])

        # elitismo - substitui o pior individuo da nova população
        id_pior = np.argmax(fitness_new)
        if fitness_new[id_pior] > elite_fit:
            nova_pop[id_pior] = elite
            fitness_new[id_pior] = elite_fit

        populacao = nova_pop
        fitness = fitness_new
    #apos todas as geraçoes acontecerem retorna o melhor individuo
    melhor_id = np.argmin(fitness)
    return fitness[melhor_id], hist_melhor
