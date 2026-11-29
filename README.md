# Données locales

Les CSV d’entrée ne sont pas versionnés sur GitHub : ils représentent environ 389 Mo.
Ils restent présents dans la copie de travail locale afin que le benchmark soit directement exécutable.

Pour exécuter un clone GitHub, placer les fichiers suivants :

- `df_2005.csv` à `df_2012.csv` dans `data/raw/` ;
- `df_2005_wmask.csv` à `df_2012_wmask.csv` dans `data/masks/`.

Les scripts utilisent ces chemins par défaut. Des emplacements alternatifs sont possibles avec
`--data-dir` et `--mask-dir`.
