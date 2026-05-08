import matplotlib.pyplot as plt
import numpy as np

def plot_resultados(hist_ag_total, hist_agd_total, resultados_ag, resultados_agd, titulo):

    # =========================
    # 🔹 MÉDIA DAS CURVAS
    # =========================
    hist_ag_mean = np.mean(hist_ag_total, axis=0)
    hist_agd_mean = np.mean(hist_agd_total, axis=0)

    # =========================
    # 📈 GRÁFICO 1 - CONVERGÊNCIA
    # =========================
    plt.figure(figsize=(10,5))

    plt.plot(hist_ag_mean, label="AG", linewidth=2)
    plt.plot(hist_agd_mean, label="AGD", linewidth=2)

    plt.title(f"Convergência - {titulo}")
    plt.xlabel("Geração")
    plt.ylabel("Fitness")

    plt.legend()
    plt.grid()

    plt.show()

    # =========================
    # 📉 GRÁFICO 2 - DIFERENÇA
    # =========================
    diff = hist_agd_mean - hist_ag_mean

    plt.figure(figsize=(10,4))

    plt.plot(diff)
    plt.axhline(0)

    plt.title(f"Diferença (AGD - AG) - {titulo}")
    plt.xlabel("Geração")
    plt.ylabel("Diferença")

    plt.grid()

    plt.show()

    # =========================
    # 📊 GRÁFICO 3 - BOXPLOT
    # =========================
    plt.figure(figsize=(6,5))

    plt.boxplot([resultados_ag, resultados_agd],
                labels=["AG", "AGD"])

    plt.title(f"Comparação Estatística - {titulo}")
    plt.ylabel("Fitness Final")

    plt.grid()

    plt.show()

