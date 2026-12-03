# Testes da Questão 5 da Prova 2 - imagem_espelhada
"""Testes da funcao imagem_espelhada.

Rodar na mesma pasta do arquivo alc_p2q5_kellyvinente.py:
    python teste_alc_p2q5.py
"""
import numpy as np
from alc_p2q5_kellyvinente import imagem_espelhada

rng = np.random.default_rng(0)

# 1) exemplo simples: plano xy em R^3 -> (x, y, z) vira (x, y, -z)
r = imagem_espelhada([[1], [2], [3]], [[1], [0], [0]], [[0], [1], [0]])
assert np.allclose(r.ravel(), [1, 2, -3])
print("exemplo plano xy:", r.ravel())

# 2) propriedades em varias dimensoes
for n in (3, 4, 7):
    a, b, v = (rng.standard_normal((n, 1)) for _ in range(3))
    vl = imagem_espelhada(v, a, b)
    A = np.hstack([a, b])
    P = A @ np.linalg.inv(A.T @ A) @ A.T                       # projetor (equacoes normais)
    assert np.allclose(vl, (2 * P - np.eye(n)) @ v)            # mesma resposta: 2P - I
    assert np.allclose(P @ vl, P @ v)                          # mesma componente no plano
    assert np.isclose(np.linalg.norm(vl), np.linalg.norm(v))   # preserva comprimento
    assert np.allclose(imagem_espelhada(vl, a, b), v)          # espelhar duas vezes = original
    assert np.allclose(imagem_espelhada(a + 2 * b, a, b), a + 2 * b)  # vetor do plano fica fixo
    print(f"n={n}: ok")

# 3) conferencia com Householder em R^3 (normal n = a x b)
a, b, v = (rng.standard_normal((3, 1)) for _ in range(3))
nrm = np.cross(a.ravel(), b.ravel()).reshape(3, 1)
H = np.eye(3) - 2 * (nrm @ nrm.T) / (nrm.T @ nrm)
assert np.allclose(imagem_espelhada(v, a, b), H @ v)
print("Householder em R^3: ok")

# 4) vetores dependentes -> erro
try:
    imagem_espelhada([[1], [2], [3]], [[1], [0], [0]], [[2], [0], [0]])
    raise SystemExit("deveria ter dado erro")
except ValueError as e:
    print("erro esperado:", e)