from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"

# default parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
SMOTE_K = 5
AUTOENCODER_EPOCHS = 50
AUTOENCODER_BATCH = 512
ENCODING_DIM = 7
