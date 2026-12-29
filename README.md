# La loi du demi-cercle de Wigner

On remplit une grande matrice symétrique de nombres aléatoires et on calcule ses valeurs propres. Leur histogramme dessine toujours un demi-cercle, quelle que soit la loi des coefficients, tant qu'ils sont centrés et de même variance finie.

📄 **[Lire le rapport (PDF)](rapport.pdf)** : preuve complète par les moments, détection d'un signal, simulations.

![Universalité du demi-cercle](figures/fig1_universalite.png)

## Contenu

- **Une preuve complète du théorème de Wigner.** Les moments du spectre comptent des marches fermées. Seules celles qui parcourent un arbre survivent, et elles sont comptées par les nombres de Catalan.
- **Un seuil de détection.** Si on ajoute au bruit un signal de rang 1 et de force θ, la plus grande valeur propre ne le révèle que si θ > 1. La limite est démontrée pour le bruit gaussien, en admettant que la plus grande valeur propre du bruit seul tend vers 2.
- **Des simulations** : vitesse de convergence vers le demi-cercle, fluctuations en n^(-2/3) au bord du spectre, contre-exemple de variance infinie.

![Transition de phase](figures/fig4_signal.png)

## Reproduire

```bash
pip install -r requirements.txt
python experiments.py   # figures et chiffres du rapport, environ 6 minutes
pytest                  # vérifie numériquement les énoncés du rapport
```

Les tests énumèrent notamment toutes les marches fermées sur 5 sommets pour vérifier le lemme de comptage.

| Fichier | Contenu |
|---|---|
| `wigner.py` | matrices de Wigner, demi-cercle, perturbation de rang 1 |
| `experiments.py` | toutes les expériences |
| `test_wigner.py` | tests |
| `results.json` | valeurs numériques obtenues |
| `rapport.tex`, `rapport.pdf` | rapport |

---

**In English.** A self-contained proof of Wigner's semicircle law by the moment method, a proof of the phase transition for the largest eigenvalue of a rank-one perturbation of the GOE, and simulations of both. The report is in French.

Zyade Mziouid, Télécom SudParis et M1 MFA (Université Paris Cité)
