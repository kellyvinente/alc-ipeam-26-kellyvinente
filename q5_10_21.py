"""Ford, exercicio 10.21 - matriz bidiagonal de Wilkinson (Lista III, ALC - IME)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wilkinson_bidiag(n):
    """Matriz bidiagonal superior n x n: diagonal n, n-1, ..., 1 e superdiagonal igual a n."""
    return np.diag(np.arange(n, 0, -1, dtype=float)) + np.diag(np.full(n - 1, float(n)), 1)


def main():
    os.makedirs("images", exist_ok=True)
    # (a) exemplo
    print("W_5 =\n", wilkinson_bidiag(5))

    # (b) kappa_2 para n = 1..15
    ordens = np.arange(1, 16)
    kappas = np.array([np.linalg.cond(wilkinson_bidiag(n), 2) for n in ordens])
    print("\n n    cond_2(A)")
    for n, k in zip(ordens, kappas):
        print(f"{n:2d}   {k:.6e}")
    plt.figure(figsize=(6, 4))
    plt.semilogy(ordens, kappas, "o-")
    plt.xlabel("ordem n")
    plt.ylabel(r"$\kappa_2(A)$")
    plt.title("Wilkinson bidiagonal: numero de condicao")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("images/q5_cond.png", dpi=200)
    plt.close()

    # (c) autovalores de A (20x20) e da matriz perturbada em A(20,1)
    n, eps = 20, 1e-10
    A = wilkinson_bidiag(n)
    lam = np.sort(np.linalg.eigvals(A).real)[::-1]
    B = A.copy()
    B[n - 1, 0] += eps            # A(20,1) em indices de 1 a n
    mu = np.linalg.eigvals(B)
    mu = mu[np.argsort(-mu.real)]
    print("\nautovalores de A:", lam)
    print("autovalores de A+eps*e20*e1^T:")
    for m in mu:
        print(f"   {m.real: .6f} {m.imag:+.6f}j")
    print("max |imag| =", np.max(np.abs(mu.imag)))
    print("max |lambda_pert - lambda|(ordenados por parte real) =",
          np.max(np.abs(mu - lam)))
    print("cond_2(A) =", np.linalg.cond(A, 2))

    plt.figure(figsize=(6, 4))
    plt.plot(lam, np.zeros(n), "bo", label="A (exatos 1..20)")
    plt.plot(mu.real, mu.imag, "rx", label=r"A com $A(20,1)+10^{-10}$")
    plt.xlabel("parte real")
    plt.ylabel("parte imaginaria")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("images/q5_autovalores.png", dpi=200)
    plt.close()

    # verificacao analitica: p_eps(l) = prod(k - l) + (-1)^(n+1) * eps * n^(n-1)
    coef = np.poly(np.arange(1, n + 1))     # prod (l - k)
    # prod(k - l) = (-1)^n prod(l - k); somar (-1)^(n+1) eps n^(n-1) e dividir por (-1)^n
    coef_p = coef.copy()
    coef_p[-1] += -eps * float(n) ** (n - 1)
    raizes = np.roots(coef_p)
    print("\nraizes de prod(l-k) - eps*n^(n-1) (n par):  max|imag| =",
          np.max(np.abs(raizes.imag)))


if __name__ == "__main__":
    main()
