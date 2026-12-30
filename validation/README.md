# Validation ouverte et allégée du cornet circulaire

Ce répertoire contient une chaîne de validation **open source et modulaire** pour le modèle modal du cornet. Il sépare :

1. une référence modale exécutable sans solveur pleine ondes ;
2. un benchmark openEMS d’un guide circulaire uniforme ;
3. un cas openEMS du cornet à \(N_s=8\), avec dé-embedding et champ lointain ;
4. une comparaison automatique des grandeurs, **sans critère de certification automatique**.

> **État actuel :** la référence modale a été exécutée avec succès sur l’hôte (`run_benchmark.py --modal-only`). Les scripts pleine ondes sont préparés pour **openEMS 0.37+**, mais le solveur n’est pas installé sur l’hôte ; aucun résultat pleine onde n’est présenté comme déjà validé.

## Fichiers

| Fichier | Rôle |
|---|---|
| `modal_reference.py` | Guide uniforme analytique et cornet modal à \(N_s=8\), \(N_{TE}=N_{TM}=3\) |
| `uniform_guide.py` | Simulation openEMS du guide uniforme et comparaison de \(S_{21}\) à \(e^{-i\beta L_{ref}}\) |
| `horn_ns8.py` | Cornet à \(N_s=8\), port TE\(_{11}\), baffle fini, dé-embedding et NF2FF |
| `compare_results.py` | Écarts modaux/openEMS, sans verdict automatique |
| `run_benchmark.py` | Orchestration de toute la chaîne ou du mode `--modal-only` |
| `io_utils.py` | Chemins de sortie et sérialisation JSON/NPZ |
| `Dockerfile` | Compilation officielle d’openEMS 0.37 et de CSXCAD, sans GUI |
| `docker-compose.yaml` | Exécution limitée à **4 Go et 2 CPU** |
| `requirements-modal.txt` | Dépendances Python de la référence modale uniquement |

## Démarrage rapide sans openEMS

Depuis la racine du projet :

```bash
python3 validation/modal_reference.py
# ou toute la chaîne en mode modal uniquement :
python3 validation/run_benchmark.py --modal-only
```

Ces commandes ne requièrent que NumPy/SciPy et le code `src/` du projet. Elles écrient :

- `validation/output/modal_reference.json` ;
- `validation/output/modal_reference.npz` ;
- `validation/output/comparison.json` (statut `modal_only`).

## Exécution avec openEMS

### Prérequis

- **openEMS 0.37 ou plus récent**, avec CSXCAD et les bindings Python.
- Les APIs utilisées sont celles des tutoriels officiels :
  - [guide circulaire](https://docs.openems.de/en/stable/python/openEMS/Tutorials/Circ_Waveguide.html) ;
  - [cornet conique](https://docs.openems.de/en/latest/python/openEMS/Tutorials/Conical_Horn_Antenna.html) ;
  - [ports](https://docs.openems.de/en/stable/python/openEMS/ports.html) ;
  - [NF2FF](https://docs.openems.de/en/stable/python/openEMS/nf2ff.html).

Ne pas installer le placeholder PyPI nommé `openEMS`. Suivre la [procédure officielle de compilation](https://docs.openems.de/en/latest/install/clone-build-install.html), puis installer les dépendances légères :

```bash
python3 -m venv .venv-validation
source .venv-validation/bin/activate
pip install -r validation/requirements-modal.txt
```

Lancer ensuite :

```bash
python3 validation/run_benchmark.py \
  --uniform-resolution 1.0 \
  --horn-resolution 2.0
```

Options utiles :

```bash
# Réutiliser les résultats de simulation sans relancer le FDTD :
python3 validation/run_benchmark.py --post-proc-only

# Profil lissé au lieu de l'escalier Ns=8 :
python3 validation/horn_ns8.py --smooth --resolution 1.0

# Comparaison seule, après des simulations déjà effectuées :
python3 validation/compare_results.py
```

## Exécution Docker

Depuis ce répertoire :

```bash
cd validation
# Le contexte de build est limité à ce dossier.
docker compose build
docker compose run --rm validation
```

Pour ne calculer que la référence modale :

```bash
docker compose run --rm validation python validation/run_benchmark.py --modal-only
```

Pour un maillage plus fin du cornet :

```bash
docker compose run --rm validation python validation/horn_ns8.py --resolution 1.0
```

La composition monte la racine du projet en **lecture seule** dans `/workspace` et utilise le volume `validation-output` pour les résultats. La limite `mem_limit: 4g` et `cpus: 2` s’applique à l’**exécution**, pas nécessairement à la compilation de l’image, qui peut demander davantage de ressources et un accès réseau.

## Plans de référence et signes

### Guide uniforme

`S21` est comparé à

\[
S_{21}^{expected}=e^{-i\beta L_{ref}},
\]

où \(L_{ref}\) est la distance **entre les plans `stop` des deux sondes**, et non la longueur physique totale du guide. Cela évite une comparaison avec une mauvaise référence de phase.

### Cornet

Le plan de sonde du port est dans le guide d’alimentation, en amont du col \(z=0\). Le script applique :

\[
\Gamma_{col}=\Gamma_{stop}\,e^{+2i\beta d},
\qquad d=-z_{stop}.
\]

Le centre NF2FF est placé dans le plan d’ouverture \(z=L\). Toutes les grandeurs utilisent la convention \(e^{i\omega t}\) du rapport ; il faut vérifier une éventuelle conjugaison dans l’export du solveur.

## Portée et limites

- Le maillage par défaut est volontairement grossier (**1 mm** pour le guide, **2 mm** pour le cornet). Il s’agit d’un *smoke test*, pas d’une certification. `--resolution 1.0`, puis `0.5`, permet de raffiner au prix d’un coût accru.
- Le baffle openEMS est **fini** (\(R=40\) mm) et la paroi a une épaisseur de **0,15 mm**. Le modèle modal suppose un baffle infini et une paroi idéale : des écarts sont attendus et ne constituent pas nécessairement des erreurs de code.
- Le solveur pleine ondes contient tous les modes physiques, tandis que la référence modale de ce cas utilise six modes (\(N_{TE}=N_{TM}=3\)). Les comparaisons doivent donc être interprétées avec les troncatures correspondantes.
- Le script léger ne certifie **pas** la queue réactive, le baffle infini ni l’identification avec une partie finie de Hadamard. Une validation réactive nécessitera d’exporter \(E_t\) et \(H_t\) sur l’ouverture et de calculer une admittance ou une puissance réactive avec la même convention harmonique.
- Il n’y a pas de balayage fréquentiel complet par défaut. Commencer à 30 GHz, puis ajouter des fréquences et des tailles de baffle seulement après convergence du cas de base.

## Dépannage

- **`ImportError: openEMS` ou `CSXCAD`** : utiliser Docker ou suivre l’installation officielle ; ne pas installer le placeholder PyPI.
- **Erreur de placement du port** : réduire la valeur de `--resolution` (maillage plus fin) ou augmenter la longueur du guide d’alimentation dans `horn_ns8.py`.
- **Mémoire insuffisante** : augmenter `--resolution` (maillage plus grossier), réduire le domaine ou le rayon du baffle dans les constantes du script, et conserver `OPENBLAS_NUM_THREADS=1`.
- **Résultats NF2FF inattendus après modification** : ne pas utiliser `--post-proc-only` avec d’anciens réglages ; laisser le recalcul avec `read_cached=False`.
- **Boîte NF2FF incorrecte** : vérifier qu’elle englobe l’ouverture et tout le baffle. Sur un maillage très grossier, adapter les indices `start`/`stop` de `CreateNF2FFBox` dans `horn_ns8.py`.

## Sorties

Les résultats sont écrits dans `validation/output/` (ou dans `VALIDATION_OUTPUT` si cette variable est définie) :

- `modal_reference.json` et `.npz` ;
- `uniform_guide_openems.json` et `.npz` ;
- `horn_ns8_openems.json` et `.npz` ;
- `comparison.json` ;
- sous-dossier `simulations/` pour les fichiers FDTD/HDF5.

Les comparaisons sont des **mesures d’écart**, pas des affirmations de validation. Les tolérances doivent être choisies après convergence du maillage, du baffle et des troncatures modales.
