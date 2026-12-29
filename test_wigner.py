"""Vérifications numériques des énoncés du rapport."""

from itertools import product

import numpy as np
from scipy.integrate import quad

from wigner import (
    LAWS,
    catalan,
    goe,
    kolmogorov_distance,
    semicircle_cdf,
    semicircle_pdf,
    spiked,
    wigner,
)


def test_laws_are_centered_with_unit_variance():
    rng = np.random.default_rng(0)
    for law in LAWS.values():
        x = law(rng, 1_000_000)
        assert abs(x.mean()) < 0.01 and abs(x.var() - 1) < 0.01


def test_wigner_is_symmetric_with_right_scale():
    for law in LAWS:
        X = wigner(500, law, rng=1)
        assert np.array_equal(X, X.T)
        assert abs(500 * np.mean(X**2) - 1) < 0.03


def test_cdf_is_the_integral_of_the_pdf():
    for x in (-1.9, -0.5, 0.0, 1.2, 2.0):
        assert np.isclose(quad(semicircle_pdf, -2, x)[0], semicircle_cdf(x))


def test_semicircle_moments_are_catalan_numbers():
    """Proposition 1."""
    for p in range(7):
        assert np.isclose(quad(lambda x: x ** (2 * p) * semicircle_pdf(x), -2, 2)[0], catalan(p))


def test_walk_count():
    """Lemme central : les marches fermées de 2p pas qui visitent p + 1 sommets
    en parcourant chaque arête au moins deux fois sont au nombre de
    C_p * n (n-1) ... (n-p). On les énumère toutes."""
    n = 5
    for p in (1, 2, 3):
        count = 0
        for walk in product(range(n), repeat=2 * p):
            if len(set(walk)) != p + 1:
                continue
            edges = [frozenset((walk[t], walk[(t + 1) % (2 * p)])) for t in range(2 * p)]
            count += all(edges.count(e) >= 2 for e in edges)
        assert count == catalan(p) * np.prod([n - j for j in range(p + 1)])


def test_no_walk_visits_more_vertices():
    """Si chaque arête est parcourue au moins deux fois : au plus k/2 + 1 sommets."""
    for k in (3, 4, 5, 6):
        for walk in product(range(5), repeat=k):
            edges = [frozenset((walk[t], walk[(t + 1) % k])) for t in range(k)]
            if all(edges.count(e) >= 2 for e in edges):
                assert len(set(walk)) <= k / 2 + 1


def test_exact_goe_moments():
    """E Tr(X^2)/n = 1 + 1/n et E Tr(X^4)/n = 2 + 5/n + 5/n^2 pour la GOE."""
    n, rng = 10, np.random.default_rng(0)
    eig = np.array([np.linalg.eigvalsh(goe(n, rng)) for _ in range(40_000)])
    assert abs(np.mean(eig**2) - (1 + 1 / n)) < 0.01
    assert abs(np.mean(eig**4) - (2 + 5 / n + 5 / n**2)) < 0.04


def test_exact_fourth_moment_for_signs():
    """E Tr(X^4)/n = 2 - 1/n pour des signes : moyenne sur les 64 matrices 3 x 3."""
    n, total = 3, 0.0
    for signs in product((-1.0, 1.0), repeat=6):
        W = np.zeros((n, n))
        W[np.triu_indices(n)] = signs
        X = (W + np.triu(W, 1).T) / np.sqrt(n)
        total += np.trace(np.linalg.matrix_power(X, 4)) / n
    assert np.isclose(total / 64, 2 - 1 / n)


def test_convergence_to_the_semicircle():
    for law in LAWS:
        assert kolmogorov_distance(np.linalg.eigvalsh(wigner(1000, law, rng=2))) < 0.02


def test_spike_above_and_below_threshold():
    """Théorème 2 : theta + 1/theta si theta > 1, et 2 sinon."""
    top = np.mean([spiked(1000, 2.0, rng=s) for s in range(10)], axis=0)
    assert abs(top[0] - 2.5) < 0.05 and abs(top[1] - 0.75) < 0.05
    low = np.mean([spiked(1000, 0.5, rng=s) for s in range(10)], axis=0)
    assert abs(low[0] - 2) < 0.05 and low[1] < 0.05
