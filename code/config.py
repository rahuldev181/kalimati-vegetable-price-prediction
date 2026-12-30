"""All settings in one place. Other files import this."""

from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT
OUTPUTS = ROOT / "outputs"

# Separate folders created by each stage
PREPROCESS_DIR = OUTPUTS / "preprocessing"
PRODUCT_A_DIR = OUTPUTS / "product_a_five_vegetables"
PRODUCT_B_DIR = OUTPUTS / "product_b_kvpi"
PRESENTATION_DIR = OUTPUTS / "presentation_charts"
MODELS_DIR = OUTPUTS / "models"
REPORTS_DIR = OUTPUTS / "reports"

PRICE_CSV = DATA_DIR / "kalimati_2014_today_English_cleaned.csv"
WEATHER_CSV = DATA_DIR / "Weather_Final_cleaned.csv"
FUEL_CSV = DATA_DIR / "Nepal_Fuel_Prices_Merged.csv"
CALENDAR_CSV = DATA_DIR / "Nepal_Calendar_Festivals_2070-2083.csv"

FIVE_CROPS = [
    "Cauli Local",
    "Cabbage(Local)",
    "Potato Red(Long)",
    "Carrot(Local)",
    "Tomato Small(Local)",
]

HORIZON_DAYS = 7
MAX_INPUT_FILL_DAYS = 7
IQR_K = 2.5
RANDOM_SEED = 42

# 80/10/10 split (approximately)
# Train: 2014-2023 (10 years = 80%)
# Valid: 2024 (1 year = 8%)
# Test: 2025-2026.5 (1.5 years = 12%)
TRAIN_START = "2014-01-01"
TRAIN_END = "2023-12-31"
VALID_START = "2024-01-01"
VALID_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-06-20"

FESTIVAL_NAMES = [
    "Dashain",
    "Tihar",
    "Chhath",
    "Holi",
    "Maghe Sankranti",
    "Nepali New Year",
]

WEATHER_LOCATION = "Kathmandu"
FUEL_PETROL_COL = "Petrol_Price (NPR/L)"
FUEL_DIESEL_COL = "Diesel_Price (NPR/L)"

KVPI_MIN_TRAIN_OBS = 365
KVPI_MIN_TRAIN_FRAC = 0.85
KVPI_COVERAGE_MIN = 0.90
KVPI_STALE_DAYS = 7

NON_VEGETABLE = {
    "Amla", "Apple(Fuji)", "Apple(Jholey)", "Avocado",
    "Banana(Malbhog)", "Banana(Nepali)",
    "Coconut(Green)", "Coconut(Tender)", "Clive Dry", "Clive Green",
    "Fish Dry", "Fish Fresh", "Fish Fresh(Bachuwa)", "Fish Fresh(Chhadi)",
    "Fish Fresh(Mungari)", "Fish Fresh(Rahu)",
    "Grapes(Black)", "Grapes(Green)", "Guava", "Gundruk", "Jack Fruit",
    "Kinnow", "Kiwi", "Lemon", "Lime", "Litchi(Indian)", "Litchi(Local)",
    "Maize", "Maize(Green)", "Mandarin",
    "Mango(Calcutte)", "Mango(Chousa)", "Mango(Dushari)", "Mango(Maldah)",
    "Mombin", "Musk Melon", "Orange(Indian)", "Orange(Nepali)",
    "Papaya(Indian)", "Papaya(Nepali)", "Pear(Chinese)", "Pear(Local)",
    "Pineapple", "Pomegranate", "Sarifa", "Strawberry", "Sugarcane",
    "Sweet Lime", "Sweet Orange", "Tamarind", "Tofu",
    "Water Melon(Dotted)", "Water Melon(Green)",
}

# XGBoost parameters (optimized based on KVPI paper: depth 3, lower learning rate)
XGB_PARAMS = dict(
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.0122,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=4,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=RANDOM_SEED,
    n_jobs=4,
    tree_method="hist",
    early_stopping_rounds=50,
)

# GRU parameters
GRU_LOOKBACK = 30
GRU_HIDDEN = 32
GRU_LAYERS = 1
GRU_EPOCHS = 20
GRU_BATCH = 64
GRU_LR = 1e-3
GRU_CHANNELS = [
    "input_price",
    "Temp_Mean",
    "Humidity_Mean",
    "Rain_mm",
    "petrol",
    "diesel",
    "is_saturday",
    "fest_any",
    "stl_trend",
    "stl_seasonal",
    "stl_residual",
]

# STL parameters
STL_PERIOD = 365  # yearly seasonality
STL_TREND_WINDOW = 365
STL_SEASONAL_WINDOW = 365
STL_LOW_PASS_WINDOW = 365

# ── Dark chart style (GitHub dark theme) ──────────────────────────────────
PLOT_STYLE = {
    "bg": "#0D1117", "panel": "#161B22", "accent": "#58A6FF",
    "green": "#3FB950", "orange": "#E3B341", "red": "#F85149",
    "purple": "#BC8CFF", "text": "#C9D1D9", "grid": "#21262D",
}


def ensure_preprocess_dirs() -> None:
    PREPROCESS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_train_dirs() -> None:
    for path in (PRODUCT_A_DIR, PRODUCT_B_DIR, PRESENTATION_DIR, MODELS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
        (path / "figures").mkdir(exist_ok=True)
        (path / "charts").mkdir(exist_ok=True)
