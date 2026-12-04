"""Every experimental choice of the benchmark is declared here."""

from pathlib import Path

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "raw"
DEFAULT_MASK_DIR = ROOT / "data" / "masks"
RANDOM_MASK_DIR = ROOT / "data" / "masks_random"
YEARS = range(2005, 2013)
TARGETS = ("htot", "ir5", "v")
GROUP_COLUMNS = ("npp", "ess", "dimess_2")
KEYS = ("npp", "a")
MASK_COLUMNS = tuple(f"is_ref_{i}" for i in range(1, 7))
SKLEARN_METHODS = (
    "mean", "median", "most_frequent", "iterative_bayes", "iterative_ridge",
    "iterative_lasso", "iterative_elastic_net", "iterative_rf", "iterative_et",
    "iterative_gb", "iterative_knn", "iterative_dt",
)
HYPERIMPUTE_METHODS = ("hyperimpute_hy",)
HYPERIMPUTE_PLUGIN_BY_METHOD = {
    "hyperimpute_hy": "hyperimpute",
}
DEFAULT_METHODS = SKLEARN_METHODS + HYPERIMPUTE_METHODS
ONE_HOT_DEFAULT_METHODS = SKLEARN_METHODS + ("hyperimpute_hy",)

# Variable types, declared explicitly. Any text column is also treated as categorical.
CATEGORICAL_COLUMNS = {
    "ess", "dimess_2", "esspre", "esspre_fr", "tcar", "sfo_nm", "pro_psg", "ser_86",
    "pro_nm", "regn", "ori", "lib", "espar",
}
# Numeric: c13, gtot, sumgtot, ratio_gtot, Ginigtot, gtot_squared, mean_gtot_squared,
# zp, troph_r, hydr_r, reserutile.
EXCLUDED_PREDICTORS = {"r", "w", "incref", "simplif", "cible"}
ONE_HOT_COLUMNS = {"ser_86", "lib", "esspre_fr", "pro_psg", "ori", "pro_nm"}
INDIVIDUAL_TARGET_ENCODING_COLUMNS = ("ser_86", "lib", "esspre_fr", "pro_psg", "ori", "pro_nm", "regn")
TARGET_ENCODING_GROUPS = (
    ("npp", "ess", "dimess_2"),
    ("ser_86", "pro_psg", "pro_nm", "espar", "esspre_fr", "esspre", "lib", "ori", "dimess_2"),
    ("regn",),  # many categories: encoded on its own rather than one-hot
)

ESTIMATORS = {
    "bayes": BayesianRidge(),
    "ridge": Ridge(),
    "lasso": Lasso(alpha=1.0, max_iter=10000),
    "elastic_net": ElasticNet(alpha=1.0, max_iter=10000),
    "rf": RandomForestRegressor(n_estimators=200, max_features=0.75, n_jobs=-1, random_state=43),
    "et": ExtraTreesRegressor(n_estimators=100, n_jobs=-1, random_state=43),
    "gb": GradientBoostingRegressor(n_estimators=100, random_state=43),
    "knn": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    "dt": DecisionTreeRegressor(random_state=43),
}

# Blend of each hierarchy level with its parent (0 = no smoothing).
TARGET_ENCODING_SMOOTHING = 0.0

ENCODINGS = ("no_encoding", "one_hot", "target_encoding", "target_encoding_individual")
