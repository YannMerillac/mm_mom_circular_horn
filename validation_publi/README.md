# Validation MOM contre Aboserwal et al. (PIER B 55)

Ce répertoire compare le modèle **mode matching + méthode des moments (MOM) de `src/`** à une référence publiée :

> N. A. Aboserwal, C. A. Balanis and C. R. Birtcher, “Impact of Finite Ground Plane Edge Diffractions on Radiation Patterns of Aperture Antennas,” *Progress In Electromagnetics Research B*, vol. 55, pp. 1–21, 2013. DOI : [10.2528/PIERB13082702](https://doi.org/10.2528/PIERB13082702).

La comparaison quantitative utilise une **évaluation indépendante des équations (1)–(4) de l’article**, et non une numérisation des mesures. Le chapitre 5 de `rapport/report.tex` présente la géométrie, le protocole, les résultats et les limites.

## Contenu nettoyé

| Élément | Rôle |
|---|---|
| `run_validation.py` | **Pilote unique** : références, comparaisons, tableaux JSON/CSV et toutes les figures |
| `aboserwal_pier.py` | Géométries candidates et calcul MOM, appelé seulement avec `--run-mom` |
| `pier_reference.py` | Évaluation indépendante des équations PIER et directivités absolues |
| `figures/` | Figures PDF/PNG stables, notamment celles utilisées par le rapport LaTeX |
| `output/` | Calculs MOM, références et synthèses régénérables ; répertoire ignoré par Git |
| `test_*.py` | Tests de géométrie, équations, métriques, convergence et workflow sans MOM |

Les anciens scripts de tracé séparés et les overlays dépendant de `/tmp/opencode` ont été supprimés. Les séries `quick` et `default` sont conservées sous des noms et étiquettes distincts ; les doublons dont les NPZ étaient strictement identiques ont été retirés.

## Géométrie de départ

À **10,3 GHz**, l’article donne un cornet d’ouverture totale **35°** (demi-angle **17,5°**), un guide de diamètre **0,9 in**, un diamètre d’ouverture de **5,36 in** et une longueur virtuelle de **8,2 in**. Ces dimensions ne sont pas exactement cohérentes. Deux interprétations sont donc conservées :

| Cas | Rayon du col | Rayon d’ouverture | Longueur physique | Longueur virtuelle | Priorité |
|---|---:|---:|---:|---:|---|
| `aperture_priority` | 11,43 mm | 68,072 mm | 179,645 mm | 215,897 mm (8,500 in) | diamètre de 5,36 in et angle |
| `length_priority` | 11,43 mm | 65,670 mm | 172,029 mm | 208,280 mm (8,2 in) | longueur virtuelle et angle |

Le second cas donne un diamètre de **5,171 in**. Pour les deux profils linéaires :

\[
L_v=\frac{b}{\tan\alpha},\qquad
L_{\mathrm{phys}}=L_v-\frac{a}{\tan\alpha}.
\]

`src/` suppose un **baffle PEC infini** et néglige les courants de paroi externe. Les mesures PIER utilisent au contraire un baffle fini de **12,2 in**.

## Commande unique

Depuis la racine du projet :

```bash
python3 validation_publi/run_validation.py
```

Par défaut, **aucun calcul MOM n’est lancé**. Le script :

1. vérifie les runs principaux `Ns=64`, `NTE=NTM=12`, quadrature `default` ;
2. réévalue les équations PIER avec `nr=256` ;
3. régénère les comparaisons de directivité, efficacité, HPBW, RMSE et \(\Gamma\) ;
4. analyse les séries de convergence sans mélanger les quadratures ou les familles de modes ;
5. écrit `output/summary.json`, `output/summary.csv`, `output/convergence.json` et `.csv` ;
6. régénère les quatre figures PDF/PNG dans `figures/`.

Si le run principal est absent, le script demande explicitement `--run-mom` au lieu de lancer silencieusement un calcul coûteux.

### Recalculer le cas principal

```bash
python3 validation_publi/run_validation.py --run-mom
```

### Recalculer toute la série prédéfinie

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python3 validation_publi/run_validation.py --sweep --run-mom
```

Cette seconde commande est **nettement plus coûteuse**. Les calculs restent séquentiels et les étiquettes `_qquick`/`_qdefault` empêchent les écrasements entre quadratures. Elle n’est pas nécessaire pour régénérer les figures à partir des runs existants.

Autres options utiles :

```bash
# Un seul cas géométrique
python3 validation_publi/run_validation.py --case aperture_priority

# Cas principal avec quadrature réduite, recalcul explicite
python3 validation_publi/run_validation.py --qtag quick --run-mom

# Répertoires de sortie personnalisés
python3 validation_publi/run_validation.py --output /chemin/output --figures /chemin/figures
```

## Figures produites

| Fichier | Contenu |
|---|---|
| `figures/pier_geometry.pdf` et `.png` | Deux profils candidats, col, ouverture et sommet virtuel |
| `figures/pier_directivity.pdf` et `.png` | Directivité absolue E/H en dBi, `src/` contre équations PIER |
| `figures/pier_patterns.pdf` et `.png` | Diagrammes normalisés, HPBW et RMSE |
| `figures/pier_convergence.pdf` et `.png` | Directivité et \(\Gamma\) en fonction de \(N_s\), séries distinctes |

Les coupes PIER enregistrées dans les NPZ sont de vraies directivités linéaires, calculées avec la même puissance rayonnée intégrale que la directivité scalaire. L’axe \(\vartheta=0\) est évalué explicitement, et non approché par le nœud de Gauss–Legendre le plus proche.

## Résultats principaux

Run principal : **\(N_s=64\), 12 modes TE + 12 modes TM, quadrature complète**.

| Grandeur | `aperture_priority` src / PIER | `length_priority` src / PIER |
|---|---:|---:|
| Directivité axiale (dBi) | 20,7471 / 20,7845 | 20,5991 / 20,6220 |
| Écart \(D_{src}-D_{PIER}\) (dB) | −0,0373 | −0,0229 |
| Efficacité d’ouverture | 0,55003 / 0,55478 | 0,57119 / 0,57420 |
| HPBW E (°) | 14,206 / 13,647 | 14,018 / 14,048 |
| HPBW H (°) | 16,184 / 16,023 | 16,680 / 16,570 |
| RMSE E, 0–30° (dB) | 0,517 | 0,315 |
| RMSE H, 0–30° (dB) | 0,140 | 0,140 |
| RMSE E, 0–90° (dB) | 1,430 | 1,048 |
| RMSE H, 0–90° (dB) | 0,362 | 0,622 |
| \(\Gamma\) src (dB) | −31,884 | −50,136 |
| Puissance réfléchie src | 0,0648 % | 0,000969 % |

Dispersion sur les autres troncatures, dans l’ordre `aperture_priority` puis `length_priority` :

| \(N_s\) | TE/TM | Directivités (dBi) |
|---:|---:|---:|
| 64 | 12/12 | 20,7471 / 20,5991 |
| 256 | 12/12 | 20,6936 / 20,6739 |
| 64 | 24/24 | 20,6559 / 20,5073 |

La directivité est proche des équations publiées, mais il ne faut pas sélectionner uniquement la troncature donnant le meilleur accord. **\(\Gamma\) n’est pas complètement convergé**, notamment pour `length_priority` : −50,136, −44,802 et −42,464 dB pour \(N_s=64,128,256\) à 12/12 modes.

## Limites

1. **Référence analytique, pas expérimentale.** Les RMSE comparent `src/` aux équations PIER, pas aux mesures.
2. **Baffle infini contre fini.** Les diffractions d’arête du baffle fini mesuré ne sont pas représentées par `src/`.
3. **Pas de \(S_{11}\) publié.** Les valeurs de \(\Gamma\) sont des diagnostics numériques sans référence expérimentale correspondante.
4. **Pas de RMSE sur les mesures.** Le lobe principal est occulté par HFSS dans les figures publiées ; les anciens fragments de numérisation n’étaient pas exploitables. Les overlays temporaires ne font donc plus partie du workflow.
5. **Portée de \(D_{max}\).** Les comparaisons de maximum utilisent les deux mêmes coupes avant, \(\varphi=0^\circ,90^\circ\) et \(\vartheta=0\ldots90^\circ\), pas un maximum 3D certifié.
6. **Hypothèse monomode non démontrée.** À 10,3 GHz, la coupure TM\(_{01}\) du guide de 22,86 mm vaut environ 10,039 GHz. La symétrie idéale conserve \(n=1\), mais une transition réelle peut exciter d’autres modes.

## Rapport LaTeX

Le chapitre 5, `chap:validation_reference`, dans `rapport/report.tex`, reprend la géométrie, la référence bibliographique, les tableaux et les quatre figures. Après régénération des figures :

```bash
cd rapport
latexmk -pdf -g -interaction=nonstopmode report.tex
```

Ne pas éditer manuellement `report.toc`, `report.aux` ou `report.log` : `latexmk` les régénère.

## Tests

```bash
python3 -m unittest discover -s validation_publi -p 'test_*.py' -v
python3 -m unittest discover -s validation -p 'test_*.py' -v
```

Les tests du pilote utilisent des JSON/NPZ synthétiques et vérifient notamment qu’**aucun MOM n’est exécuté** pendant la génération des comparaisons et figures.
