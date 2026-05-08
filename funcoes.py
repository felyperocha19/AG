import numpy as np

def rosenbrock(x):
    """
    Função de rosenbrock
    Domínio: [-5, 10]
    x = [1, 1, 1]
    """

    # transforma o array em tipo float numpy
    x = np.array(x, dtype=float)

    # gera dois vetores com deslocamento 
    xi = x[:-1] #recebe todos os valores menos o ultimo
    xnext = x[1:] #recebe todos os valores menos o primeiro
    return np.sum(100.0 * (xnext - xi**2.0)**2.0 + (xi - 1.0)**2.0)


def ackley(x):
    """
    Função de Ackley
    Domínio: [-32, 32]
    x = [0, 0, 0]
    """
    # transforma o array em tipo float numpy
    x = np.array(x, dtype=float)
    D = len(x)

    # Evita divisão por zero
    if D == 0:
        return 0.0
    # Soma dos quadrados
    soma_quadrados = np.sum(x**2.0)
    # Soma dos cossenos
    soma_cossenos = np.sum(np.cos(2.0 * np.pi * x))

    # Parte exponencial (controle da distância)
    termo1 = -20.0 * np.exp(-0.2 * np.sqrt(soma_quadrados / D))

    # Parte oscilatória (gera múltiplos mínimos locais)
    termo2 = -np.exp(soma_cossenos / D)

    # Fórmula completa
    return termo1 + termo2 + 20.0 + np.e


def schwefel(x):
    """
    Função de Schwefel
    Domínio: [-500, 500]
    x ≈ [420.9687, ..., 420.9687]
    """

    # transforma o array em tipo float numpy
    x = np.array(x, dtype=float)
    D = len(x)

    # Evita erro com vetor vazio
    if D == 0:
        return 0.0

    # Fórmula padrão corrigida (com constante)
    return 418.9829 * D - np.sum(x * np.sin(np.sqrt(np.abs(x))))


#pra testar se iria da certo
if __name__ == "__main__":

    print("Teste Rosenbrock:")
    print(rosenbrock(np.array([1, 1, 1],dtype=float))) 

    print("\nTeste Ackley:")
    print(int(round((ackley(np.array([0,0],dtype=float))))))

    print("\nTeste Schwefel:")
    print(int(round(schwefel([420.9687, 420.9687])))) 