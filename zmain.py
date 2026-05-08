import funcoes as fb
import agc
import agd
import matplotlib.pyplot as plt

print("-" * 50)
print("           TESTES DE BENCHMARK")
print("-" * 50)

problemas = [
    ("Rosenbrock (Monomodal)",fb.rosenbrock, -5, 10),
    ("Ackley (Multimodal)",   fb.ackley, -32, 32),
    ("Schwefel (Multimodal)", fb.schwefel, -500, 500)
]

dimensoes_teste = [30, 50]
for t in range(5): 
    for nome, funcao, li, ls in problemas:

        print("=" * 50)
        print(f"      Teste    {t+1} ")
        print(f">>> FUNÇÃO: {nome}")
        print("=" * 50)

        for D in dimensoes_teste:#percorre as duas dimenssoes
            print(f"\n--- {D} DIMENSÕES ---")
            resultados_ag = []
            #for run in range(5):
            ag_res,ag_his = agc.executar_ag(
                funcao_objetivo=funcao,
                dimensoes=D,
                li=li,
                ls=ls,
            )
            print(f"ag - resultato: {ag_res}")
            
            # ============================
            # gráfico evolução
            # ============================

            plt.plot(ag_his)
            plt.xlabel("Geração")
            plt.ylabel("Melhor fitness")
            plt.title("Evolução do Melhor Indivíduo (AG)")
            plt.grid(True)
            #plt.show()

            melhor, hist = agd.executar_ag_diversidade(funcao, D, li, ls)

            print(f"ag diversidade - resultato: {melhor}")
            plt.plot(hist)
            plt.xlabel("Geração")
            plt.ylabel("Melhor fitness")
            plt.title("AG com Diversidade")
            plt.grid(True)
            #plt.show()