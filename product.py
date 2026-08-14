import numpy as np
"Exercício feito em sala de aula 13/08/2026"

def matrix_product(A,B):
    A = np.asarray(A)
    B = np.asarray(B)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Both matrices must be 2-dimensional")
    m,n = A.shape
    p,q = B.shape

    if n != p:
        raise ValueError(f"Matrix product is undefined because n ({n}) != p ({p})")

    return A @ B

if __name__ == "__main__":
    A = np.array([[1, 2, 3], [4, 5, 6]])
    B = np.array([[7, 8], [9, 10], [11, 12]])
    print(matrix_product(A, B))


