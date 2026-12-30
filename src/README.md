# Sources du rapport — cornet circulaire bafflé

Ce dossier contient une réécriture didactique et compacte des calculs décrits
dans le rapport. Le code ne dépend que de **NumPy** et **SciPy** : aucun import
de VTK, et une seule classe de mode pour tout le rapport.

## Organisation

| Fichier | Rôle | Rapport |
|---|---|---|
| `constants.py` | Constantes du vide et quadrature de Gauss–Legendre | — |
| `modes.py` | Classe unique `CircularMode` : racines, \(\beta_q\), \(Y_q\), profils normalisés \(\vec e_q\) | ch. 1 |
| `junction.py` | Couplage modal \(\mathbf M\), matrice \(\mathbf S\) d'une jonction, produit de Redheffer, propagation | ch. 2–3 |
| `free_space.py` | Matrice d'admittance de rayonnement \(\mathbf Y^{fs}\) : Hankel, noyau \(\mathcal K_{pq}\), quadratures propagative et évanescente, contrôle champ lointain | ch. 4 |
| `horn.py` | Cascade intérieure, \(\mathbf Y_{in}\), \(\mathbf H^{inc}\), système de Galerkin, bilan de puissance, réflexion au col | ch. 3–4 |
| `radiation.py` | Champ lointain, directivité, puissance intégrée, coupes E/H, ouverture à mi-puissance | ch. 4 |
| `example_30ghz.py` | Exemple du rapport à 30 GHz et contrôles numériques | ch. 4 |

## Point clé : une seule classe de mode

`CircularMode` (dans `modes.py`) fournit à la fois :

- les modes des jonctions cylindriques (`coupling_matrix`, `junction_s_matrix`) ;
- les modes de l'ouverture pour l'admittance de rayonnement
  (`FreeSpaceAdmittance`).

Il n'y a donc plus de classe `ApertureMode` dupliquée. La normalisation est
celle du rapport :
\[
\epsilon_n \pi \int_0^R \left(e_r^2+e_\varphi^2\right) r\,dr = 1,
\qquad \epsilon_0=2,\quad \epsilon_n=1\ (n>0).
\]
La polarisation co-polarisée est `parity='sin'` : TE en \((\sin n\theta,\cos n\theta)\)
et TM en \((\sin n\theta,-\cos n\theta)\). La polarisation orthogonale est
`parity='cos'`.

## Exemple

Depuis la racine du dépôt :

```bash
python -m src.example_30ghz
```

Le script calcule d'abord \(\mathbf Y^{fs}\) pour quatre modes de l'ouverture
(TE\(_{11}\), TE\(_{12}\), TM\(_{11}\), TM\(_{12}\)), puis le cornet complet à
30 GHz avec \(48\) sections et \(12\) modes (\(6\) TE \(+\ 6\) TM). Il affiche
les valeurs du rapport et plusieurs contrôles : symétrie, passivité,
égalité \(\mathrm{Re}(\mathbf Y^{fs})=\mathbf G^{far}\), bilan de puissance,
égalité des deux formules de réflexion au col, puissance intégrée depuis le
champ lointain.

## Tests de la cascade intérieure

Depuis la racine du dépôt :

```bash
python3 -m unittest discover -s tests -v
```

Ces tests vérifient la phase totale \(e^{-i\beta L}\) et l'absence de réflexion
dans un guide uniforme, l'effet de la longueur pour \(N_s=1\), la conservation
de puissance dans un cas non uniforme propagatif et la réciprocité en présence
de modes évanescents.
