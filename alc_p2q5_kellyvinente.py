# Prova 2 - Questão 5 - imagem_espelhada
import numpy as np


def imagem_espelhada(v, a, b, tol=1e-12):
    """Retorna a imagem de um vetor n-dimensional, admitindo-se a existência
    de um "espelho" em um plano gerado por dois outros vetores.

    A função recebe como argumentos três vetores coluna de n dimensões.
    O primeiro argumento (v) deverá ser o vetor a ser espelhado.
    Os outros dois argumentos (a e b) deverão ser os vetores cujo espaço
    gerado será o plano em que se situa o espelho.
    """
    v = np.asarray(v, dtype=float).reshape(-1, 1)
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    if not (v.shape == a.shape == b.shape):
        raise ValueError("v, a e b devem ter a mesma dimensao.")

    # Gram-Schmidt: base ortonormal {e1, e2} do plano span{a, b}
    na = np.linalg.norm(a)
    if na <= tol:
        raise ValueError("a e nulo: o plano nao fica definido.")
    e1 = a / na
    u2 = b - (e1.T @ b) * e1          # tira de b a componente em e1
    nu = np.linalg.norm(u2)
    if nu <= tol * max(1.0, np.linalg.norm(b)):
        raise ValueError("a e b sao linearmente dependentes: nao geram um plano.")
    e2 = u2 / nu

    # projecao ortogonal de v no plano: p = <e1,v> e1 + <e2,v> e2
    p = (e1.T @ v) * e1 + (e2.T @ v) * e2

    # v = p + w, com w perpendicular ao plano; o espelho mantem p e inverte w
    return 2 * p - v