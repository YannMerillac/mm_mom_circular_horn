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
de modes évanescents. Ils couvrent aussi les quadratures spectrales, les blocs
mémoire et les gardes de coût.

## Protocole de convergence spectrale

```bash
python3 -m src.spectral_convergence
```

Le cas par défaut utilise un mode TE\(_{11}\) et les troncatures \(u_{\max}=4,5,6\).
La quadrature est panelisée en \(x=k_tb\), avec au plus 20\,000 évaluations et
\(N_r\leq 8000\). Les paramètres `chunk_size` et `radial_chunk_size` bornent les
matrices de Bessel. Les nœuds de Gauss--Legendre sont calculés par
`scipy.special.roots_legendre`, qui utilise une matrice bande plutôt que la
matrice companion dense de `numpy.leggauss`.

Le module `src/spectral_validation.py` expose l'étude de troncature et un
estimateur de queue fondé sur \(\mathcal K(k_t)=O(k_t^{-3})\). Cet estimateur est
heuristique et n'est **pas** ajouté automatiquement à `FreeSpaceAdmittance.matrix()`.
Il doit être confronté à des raffinements indépendants ; les gardes `max_nr` et
`max_evaluations` empêchent les études accidentellement trop lourdes.

## Puissances et rendements

`HornSolution` distingue `P_acc = P_inc - P_ref`, `eta_radiation = P_rad/P_acc`,
`eta_mismatch = P_acc/P_inc` et `eta_total = P_rad/P_inc`. La propriété
historique `eta_rad` est conservée comme alias de `eta_total`. La surface
équivalente de l'exemple est calculée à partir de la directivité, conformément
à la convention du rapport. Les tests de `tests/test_definitions.py` couvrent
ces définitions, les coupures, le profil et le découplage TE/TM à l'ordre zéro.

## Régénération des résultats numériques

```bash
python3 -m src.regenerate_figures
```

Le script utilise uniquement le code `src/` actuel et traite les calculs séquentiellement.
Les étapes `reference`, `convergence`, `yfs`, `sweep` et `figures` peuvent être lancées
séparément pour limiter le temps de calcul. Les données sont écrites dans
`/tmp/opencode/lot5_*.npz` et `/tmp/opencode/lot5_*.json`. Les figures
`rapport/fig_patterns.pdf`, `rapport/fig_aperture.pdf` et `rapport/fig_sweep.pdf`
sont régénérées après sauvegarde des anciennes versions dans
`/tmp/opencode/lot5_figures/`. Le fichier `horn_30ghz_results.npz` n'est pas écrasé.
