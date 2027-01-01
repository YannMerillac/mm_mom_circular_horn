# Cornet circulaire bafflé — mode matching et méthode des moments

Ce projet développe et vérifie un modèle électromagnétique de **cornet circulaire bafflé** combinant :

- une description modale des guides circulaires et de leurs discontinuités ;
- le chaînage des matrices de répartition par le produit de Redheffer ;
- le raccordement de l’ouverture à une équation intégrale de rayonnement ;
- une résolution par **méthode des moments (MoM)** de Galerkin ;
- le calcul de la réflexion, des puissances, du champ lointain, de la directivité et des diagrammes E/H.

Le document de référence est [`rapport/report.tex`](rapport/report.tex). Le code principal se trouve dans [`src/`](src/README.md) ; les scripts et notebooks à la racine sont principalement des travaux historiques.

## Installation

Le projet ne fournit pas de configuration `pyproject.toml` : les commandes ci-dessous sont à exécuter **depuis la racine du dépôt**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Le cœur de `src/` utilise **NumPy** et **SciPy**. Le fichier `requirements.txt` installe également Matplotlib, SymPy, Jupyter et VTK pour les figures, les validations et les notebooks. La compilation du rapport nécessite en outre **LaTeX**, avec `pdflatex` et `latexmk`.

## Démarrage rapide

### Tests unitaires

```bash
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s validation -p 'test_*.py' -v
```

À la rédaction de ce README, **20 tests cœur et 19 tests de validation passent**.

### Exemple complet à 30 GHz

```bash
python3 -m src.example_30ghz
```

Cet exemple calcule l’admittance de rayonnement puis le cornet complet avec 48 sections et 12 modes. Il affiche notamment $\Gamma$, les puissances, la directivité, les HPBW et les contrôles de cohérence. **Le calcul complet est coûteux.**

### Validation contre une publication

```bash
python3 validation/run_validation.py
```

Cette commande réutilise les runs MOM locaux, évalue indépendamment les équations publiées et régénère les comparaisons ainsi que les figures. Le répertoire `validation/output/` étant ignoré par Git, un clone neuf ne contient pas nécessairement ces runs : dans ce cas, le pilote demande un recalcul explicite.

```bash
# Recalculer le cas principal, y compris depuis un clone neuf
python3 validation/run_validation.py --run-mom

# Régénérer toute la série de convergence, séquentiellement et plus coûteusement
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python3 validation/run_validation.py --sweep --run-mom
```

Les figures stables sont versionnées dans [`validation/figures/`](validation/figures/). Les détails, options et résultats sont dans [`validation/README.md`](validation/README.md).

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `src/` | Implémentation actuelle des modes, jonctions, cascades, rayonnement, MoM et exemples |
| `tests/` | Tests de la cascade, des définitions de puissance et de la validation spectrale |
| `validation/` | Benchmark Aboserwal PIER B 55, pilote unique, figures et tests associés |
| `rapport/` | Source LaTeX, figures et PDF généré localement |
| `requirements.txt` | Dépendances Python épinglées |
| `*.py`, `*.ipynb` à la racine | Prototypes et notebooks historiques, non points d’entrée principaux |
| `horn_30ghz_results.npz` | Résultat numérique historique conservé |

Dans `src/`, les modules principaux sont :

- `modes.py` : classe unique `CircularMode` et normalisation modale ;
- `junction.py` : couplage, matrices S et produit de Redheffer ;
- `free_space.py` : admittance de rayonnement et quadratures spectrales ;
- `horn.py` : cascade intérieure et système de Galerkin ;
- `radiation.py` : champ lointain, directivité et coupes E/H ;
- `spectral_validation.py` et `spectral_convergence.py` : protocole borné de convergence spectrale ;
- `regenerate_figures.py` : régénération séquentielle des résultats et figures du rapport.

## Conventions et hypothèses

- Convention temporelle $e^{i\omega t}$ et propagation guidée en $e^{-i\beta z}$.
- Modes TE/TM normalisés selon les définitions du rapport ; l’exemple principal utilise le bloc azimutal $n=1$ co-polarisé.
- Parois et baffle supposés **PEC** ; les pertes ohmiques sont négligées.
- Le rayonnement est calculé sur un **baffle PEC infini**, sans courants de paroi externe.
- Les puissances distinguent $P_{inc}$, $P_{ref}$, $P_{acc}=P_{inc}-P_{ref}$ et $P_{rad}$.
- La convergence de la directivité ne suffit pas à certifier celle de $\Gamma$ : les deux grandeurs sont suivies séparément.

## Validation Aboserwal PIER B 55

Le benchmark versionné compare le modèle à une évaluation indépendante des équations (1)–(4) de :

> N. A. Aboserwal, C. A. Balanis and C. R. Birtcher, “Impact of Finite Ground Plane Edge Diffractions on Radiation Patterns of Aperture Antennas,” *Progress In Electromagnetics Research B*, vol. 55, pp. 1–21, 2013. [DOI 10.2528/PIERB13082702](https://doi.org/10.2528/PIERB13082702).

À 10,3 GHz, deux géométries sont conservées car les dimensions imprimées ne sont pas exactement cohérentes. Pour $N_s=64$ et 12 modes TE + 12 modes TM :

| Cas | $D$ `src/` | $D$ équations PIER | Écart |
|---|---:|---:|---:|
| `aperture_priority` | 20,7471 dBi | 20,7845 dBi | −0,0373 dB |
| `length_priority` | 20,5991 dBi | 20,6220 dBi | −0,0229 dB |

Il s’agit d’une **comparaison à des équations publiées, pas d’une validation expérimentale complète**. Les mesures utilisent un baffle fini, PIER ne fournit pas de $S_{11}$ de référence exploitable ici, et $\Gamma$ n’est pas complètement convergé.

## Régénération des calculs et figures

```bash
# Exemple de convergence spectrale bornée
python3 -m src.spectral_convergence

# Toutes les étapes de régénération du cas 30 GHz — calcul long
python3 -m src.regenerate_figures

# Étapes possibles séparément
python3 -m src.regenerate_figures reference
python3 -m src.regenerate_figures convergence
python3 -m src.regenerate_figures yfs
python3 -m src.regenerate_figures sweep
python3 -m src.regenerate_figures figures
```

`src.regenerate_figures` écrit des données intermédiaires dans `/tmp/opencode/lot5_*` et régénère les figures de `rapport/`. Il n’écrase pas `horn_30ghz_results.npz`. Pour l’étape `figures` seule, les fichiers de référence et de balayage correspondants doivent déjà exister. Voir [`src/README.md`](src/README.md) pour le protocole spectral et les gardes mémoire.

## Compilation du rapport

Les figures nécessaires sont présentes dans le dépôt. Depuis le dossier `rapport/` :

```bash
cd rapport
latexmk -pdf -interaction=nonstopmode report.tex
```

Le PDF est produit dans `rapport/report.pdf` — 93 pages lors de la dernière vérification. Ne pas éditer manuellement `report.aux`, `report.toc` ou `report.log`, qui sont régénérés par LaTeX.

## État de validation

Les vérifications effectuées lors de la rédaction de ce README sont :

- 39 tests unitaires réussis ;
- exécution réussie de `python3 validation/run_validation.py` sur les 34 runs locaux ;
- compilation LaTeX réussie du rapport avec les figures de `validation/figures/`.

Ces contrôles logiciels et numériques ne constituent pas une certification expérimentale du modèle.
