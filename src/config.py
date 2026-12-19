"""Configuration centrale : colonnes, classes, chemins et graine aléatoire."""
from pathlib import Path

# Racine du dépôt (le dossier qui contient src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# --- Chemins par défaut ---
DEFAULT_DATA_PATH = ROOT_DIR / "dataset" / "raw" / "BDD_ICP.xlsx"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_MODEL_PATH = MODELS_DIR / "geochem_pipeline.joblib"

# --- Reproductibilité ---
RANDOM_STATE = 42

# --- Cible ---
TARGET_COL = "Type"
# Ordre "logique" des classes, du moins au plus minéralisé (affichage, rapports)
CLASSES = ["STERILE", "POTENTIEL", "MINERAI"]
POSITIVE_CLASS = "MINERAI"

# --- Variables explicatives : 10 oxydes, 25 éléments, PF (perte au feu) ---
OXIDE_COLUMNS = [
    "SiO2 (%)", "Al2O3 (%)", "Fe2O3 (%)", "CaO (%)", "MgO (%)",
    "K2O (%)", "MnO (%)", "TiO2 (%)", "P2O5 (%)", "Na2O (%)",
]
ELEMENT_COLUMNS = [
    "Ag (g/t)", "As (ppm)", "B (g/t)", "Ba (g/t)", "Be (g/t)", "Bi (g/t)",
    "Cd (g/t)", "Co (ppm)", "Cr (g/t)", "Cu (g/t)", "Ge (g/t)", "Hg (ppm)",
    "Li (g/t)", "Mo (ppm)", "Nb (g/t)", "Ni (g/t)", "Pb (g/t)", "S (%)",
    "Sb (ppm)", "Se (g/t)", "Sn (g/t)", "Sr (g/t)", "W (g/t)", "Y (g/t)",
    "Zn (g/t)",
]
FEATURE_COLUMNS = OXIDE_COLUMNS + ELEMENT_COLUMNS + ["PF (%)"]

# Colonnes acceptées en entrée mais non utilisées par le modèle de production.
# Décision issue de experiments/robustness (REPORT.md) : Nb et PF ont plus de 30 %
# de valeurs manquantes, avec un taux très différent selon la classe ; les retirer
# coûte moins de 0,01 de macro-F1 en validation croisée répétée.
EXCLUDED_FEATURES = ["Nb (g/t)", "PF (%)"]
MODEL_FEATURES = [c for c in FEATURE_COLUMNS if c not in EXCLUDED_FEATURES]

# Colonnes où une valeur négative est physiquement possible et doit être
# conservée telle quelle (la perte au feu peut être négative en cas de gain
# de masse par oxydation). Pour les autres colonnes, une valeur négative est
# la convention de laboratoire pour "< |x|".
SIGNED_COLUMNS = ["PF (%)"]

# Éléments clés (traceurs de minéralisation) pour les analyses de seuils
KEY_ELEMENTS = [
    "Ag (g/t)", "Pb (g/t)", "Zn (g/t)", "Cu (g/t)",
    "As (ppm)", "Sb (ppm)", "S (%)",
]
