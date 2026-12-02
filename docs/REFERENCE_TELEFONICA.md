# Telefónica — référence pour la comparaison avec le BTC

**Source :** [`fit-signal.ipynb`](https://github.com/Nathxxxn/P15-Finance/blob/nathan/feat/multi-kappa/fit-signal.ipynb), sur la branche `nathan/feat/multi-kappa`.

| Mesure | Résultat |
| :--- | ---: |
| Période | 3 janvier 2000 – 16 octobre 2007 |
| Séances et investisseurs dans les données | 1 966 séances · 458 investisseurs |
| Investisseurs analysés | 408 |
| Signaux testés par investisseur | 184 (23 indicateurs × 8 horizons) |
| **Investisseurs avec un signal retenu** | **246** |
| **Retour/contrariant** | **147 · 59,8 % des 246** |
| **Tendance** | **99 · 40,2 % des 246** |
| Sans signal retenu | 162 des 408 analysés |
| Horizon du signal retenu | Moyenne : 27,1 jours · médiane : 7 jours |

Le notebook retient, pour chaque investisseur, le signal décalé d'un jour ayant la plus forte corrélation de Spearman en valeur absolue avec sa variation de position, parmi ceux dont `p < 0,05`. Le seuil d'activité est de 20 jours selon le calcul du notebook.

**Pour la comparaison :** les proportions 59,8 % et 40,2 % portent sur les 246 investisseurs retenus. Les anciens poids `βₖ` issus du seul signal mémoriel ne sont pas les résultats de cette méthode. Le GMM du dépôt teste des prix simulés ; κ et γ n'ont pas été estimés par ce GMM sur Telefónica.

**Limite :** le seuil `p < 0,05` n'est pas corrigé pour les nombreux signaux testés. Le signe de la corrélation ne décrit pas toujours directement un comportement de tendance ou de retour, selon l'indicateur choisi.
