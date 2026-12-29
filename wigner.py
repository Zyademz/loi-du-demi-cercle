"""Matrices de Wigner et loi du demi-cercle.

Une matrice de Wigner est symétrique, à coefficients indépendants et centrés,
de variance 1 hors de la diagonale. On étudie X = W / sqrt(n).
"""

from math import comb

import numpy as np
from scipy.linalg import eigh, eigvalsh

# Lois centrées et de variance 1.
LAWS = {
    "gaussienne": lambda rng, size: rng.normal(size=size),
    "signes": lambda rng, size: rng.choice([-1.0, 1.0], size=size),
    "exponentielle": lambda rng, size: rng.exponential(size=size) - 1.0,
}


def symmetrize(A):
    """Matrice symétrique construite avec le triangle supérieur de A."""
    U = np.triu(A)
    return U + np.triu(A, 1).T


def wigner(n, law="gaussienne", rng=None):
    """X = W / sqrt(n), avec des coefficients tirés selon `law`."""
    rng = np.random.default_rng(rng)
    return symmetrize(LAWS[law](rng, (n, n))) / np.sqrt(n)


def goe(n, rng=None):
    """Cas gaussien invariant par rotation : variance 2/n sur la diagonale."""
    rng = np.random.default_rng(rng)
    A = rng.normal(size=(n, n))
    return (A + A.T) / np.sqrt(2 * n)


def semicircle_pdf(x):
    """Densité sqrt(4 - x^2) / (2 pi) sur [-2, 2]."""
    return np.sqrt(np.maximum(4 - np.asarray(x) ** 2, 0)) / (2 * np.pi)


def semicircle_cdf(x):
    x = np.clip(x, -2, 2)
    return 0.5 + x * np.sqrt(4 - x**2) / (4 * np.pi) + np.arcsin(x / 2) / np.pi


def catalan(p):
    """Nombre de Catalan C_p, égal au moment d'ordre 2p du demi-cercle."""
    return comb(2 * p, p) // (p + 1)


def kolmogorov_distance(eigenvalues):
    """sup_x |F_n(x) - F(x)|, atteint en une valeur propre."""
    x = np.sort(eigenvalues)
    n = len(x)
    F = semicircle_cdf(x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))


def largest_eigenvalue(X):
    n = len(X)
    return float(eigvalsh(X, subset_by_index=[n - 1, n - 1])[0])


def spiked(n, theta, rng=None):
    """Plus grande valeur propre de X + theta v v^T, et <v, u>^2.

    v est un vecteur unitaire uniforme et u le vecteur propre associé.
    """
    rng = np.random.default_rng(rng)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    vals, vecs = eigh(goe(n, rng) + theta * np.outer(v, v), subset_by_index=[n - 1, n - 1])
    return float(vals[0]), float((v @ vecs[:, 0]) ** 2)
