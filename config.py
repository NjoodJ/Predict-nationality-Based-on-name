from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "names-by-nationality.csv"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_DIR.mkdir(exist_ok=True)
ASSETS_DIR.mkdir(exist_ok=True)


TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
