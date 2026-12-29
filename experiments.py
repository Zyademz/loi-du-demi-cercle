"""Reproduit toutes les figures et tous les chiffres du rapport.

    python experiments.py

Écrit les figures dans figures/ et les valeurs dans results.json.
"""

import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator
from scipy.optimize import brentq

from wigner import (
    LAWS,
    catalan,
    goe,
    kolmogorov_distance,
    largest_eigenvalue,
    semicircle_cdf,
    semicircle_pdf,
    spiked,
    symmetrize,
    wigner,
)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
NAMES = {"gaussienne": "Loi gaussienne", "signes": "Signes ±1",
         "exponentielle": "Loi exponentielle centrée"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#ececec", "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def exp_histograms(n=2000):
    """Figure 1 : une seule matrice par loi, et un contre-exemple."""
    spectra = {NAMES[law]: np.linalg.eigvalsh(wigner(n, law, rng=0)) for law in LAWS}
    # Contre-exemple : Student à 1,5 degré de liberté, de variance infinie. La
    # normalisation en sqrt(n) n'a plus de sens : on aligne la médiane de |x|.
    rng = np.random.default_rng(0)
    heavy = np.linalg.eigvalsh(symmetrize(rng.standard_t(1.5, size=(n, n))))
    median = brentq(lambda m: 2 * semicircle_cdf(m) - 1.5, 0, 2)
    heavy *= median / np.median(np.abs(heavy))
    spectra["Variance infinie (contre-exemple)"] = heavy

    grid = np.linspace(-2, 2, 400)
    bins = np.linspace(-4, 4, 81)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5), sharex=True, sharey=True)
    for ax, (name, eig) in zip(axes.flat, spectra.items()):
        # Poids 1/(n * largeur) : densité correcte même si des valeurs sortent du cadre.
        ax.hist(eig, bins=bins, weights=np.full(n, 1 / (n * (bins[1] - bins[0]))),
                color=BLUE, alpha=0.45, edgecolor="white", lw=0.5, label="Valeurs propres")
        ax.plot(grid, semicircle_pdf(grid), color=ORANGE, label="Demi-cercle")
        ax.set_title(name)
        ax.yaxis.set_major_formatter(COMMA)
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("Densité")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig("figures/fig1_universalite.png")
    plt.close(fig)
    return {"n": n, "kolmogorov": {k: kolmogorov_distance(v) for k, v in spectra.items()},
            "heavy_outside_4": float(np.mean(np.abs(heavy) > 4)),
            "heavy_max": float(np.abs(heavy).max())}


def exp_moments(ns=(50, 200, 800), repeats=100):
    """Tableau : moments empiriques et nombres de Catalan (signes ±1)."""
    rows = []
    for n in ns:
        eig = np.array([np.linalg.eigvalsh(wigner(n, "signes", rng=s)) for s in range(repeats)])
        rows.append({"n": n, "moments": [float(np.mean(eig ** (2 * p))) for p in (1, 2, 3, 4)]})
    return {"rows": rows, "catalan": [catalan(p) for p in (1, 2, 3, 4)]}


def exp_speed(ns=(50, 100, 200, 400, 800, 1600), repeats=20):
    """Figure 2 : distance de Kolmogorov au demi-cercle selon n."""
    out = {law: [float(np.mean([kolmogorov_distance(np.linalg.eigvalsh(wigner(n, law, rng=s)))
                                for s in range(repeats)])) for n in ns] for law in LAWS}
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (law, d), color in zip(out.items(), (BLUE, ORANGE, AQUA)):
        ax.loglog(ns, d, "-o", color=color, ms=5, label=NAMES[law])
    ref = 0.6 * out["gaussienne"][0] * (np.array(ns) / ns[0]) ** -1.0
    ax.loglog(ns, ref, color=MUTED, lw=1, ls="--", label="Pente de référence 1/n")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Taille n")
    ax.set_ylabel("Distance de Kolmogorov")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig("figures/fig2_vitesse.png")
    plt.close(fig)
    return {"n": list(ns), "distance": out, "slope": {k: slope(ns, v) for k, v in out.items()}}


def exp_edge(ns=(50, 100, 200, 400, 800, 1600), repeats=300):
    """Figure 3 : fluctuations de la plus grande valeur propre (GOE)."""
    top = [[largest_eigenvalue(goe(n, rng=s)) for s in range(repeats)] for n in ns]
    mean = [float(np.mean(t)) for t in top]
    std = [float(np.std(t, ddof=1)) for t in top]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.loglog(ns, std, "-o", color=BLUE, ms=5, label=r"Écart-type de $\lambda_{\max}$")
    n = np.array(ns, float)
    ax.loglog(ns, 1.268 * n ** (-2 / 3), color=ORANGE, lw=1.5, ls="--",
              label=r"Tracy-Widom : $1{,}27\,n^{-2/3}$")
    ax.loglog(ns, std[0] * (n / n[0]) ** -0.5, color=MUTED, lw=1, ls=":",
              label=r"Pente du TCL : $n^{-1/2}$")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.01, 0.02, 0.05, 0.1])
    ax.yaxis.set_major_formatter(COMMA)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Taille n")
    ax.set_ylabel("Écart-type")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig("figures/fig3_bord.png")
    plt.close(fig)
    return {"n": list(ns), "mean": mean, "std": std, "slope": slope(ns, std),
            "scaled_mean": [(m - 2) * k ** (2 / 3) for m, k in zip(mean, ns)],
            "scaled_std": [s * k ** (2 / 3) for s, k in zip(std, ns)]}


def exp_spike(n=1000, repeats=20):
    """Figure 4 : transition de phase pour X + theta v v^T."""
    thetas = np.round(np.arange(0, 3.01, 0.2), 1)
    runs = np.array([[spiked(n, t, rng=1000 * i + s) for s in range(repeats)]
                     for i, t in enumerate(thetas)])
    mean, lo, hi = runs.mean(1), runs.min(1), runs.max(1)
    grid = np.linspace(0, 3, 601)
    above = grid > 1
    safe = np.where(above, grid, 1.0)
    theory = (np.where(above, safe + 1 / safe, 2.0), np.where(above, 1 - 1 / safe**2, 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    titles = (r"Plus grande valeur propre $\lambda_{\max}$",
              r"Alignement avec le signal $\langle v,u\rangle^2$")
    for j, ax in enumerate(axes):
        ax.axvline(1, color=MUTED, lw=1, ls="--")
        ax.plot(grid, theory[j], color=ORANGE, label="Limite théorique")
        ax.errorbar(thetas, mean[:, j], yerr=[mean[:, j] - lo[:, j], hi[:, j] - mean[:, j]],
                    fmt="o", color=BLUE, ms=5, lw=1.2, label="Simulation (moyenne, min-max)")
        ax.set_title(titles[j])
        ax.set_xlabel(r"Force du signal $\theta$")
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].text(1.05, 3.2, r"seuil $\theta=1$", color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.savefig("figures/fig4_signal.png")
    plt.close(fig)
    return {"n": n, "theta": thetas.tolist(), "lambda_max": mean[:, 0].tolist(),
            "overlap": mean[:, 1].tolist()}


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    results = {}
    for name, experiment in (("histograms", exp_histograms), ("moments", exp_moments),
                             ("speed", exp_speed), ("edge", exp_edge), ("spike", exp_spike)):
        start = time.perf_counter()
        results[name] = experiment()
        print(f"{name} : terminé en {time.perf_counter() - start:.0f} s", flush=True)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
