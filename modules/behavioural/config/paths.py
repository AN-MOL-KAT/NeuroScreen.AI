from pathlib import Path

# ============================================================
# Project Root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ============================================================
# Data Directories
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "sample_videos"
FRAMES_DIR = DATA_DIR / "frames"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

# ============================================================
# Output Directories
# ============================================================

OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "behavioural"

OUTPUT_IMAGES_DIR = OUTPUTS_DIR / "images"
OUTPUT_VIDEOS_DIR = OUTPUTS_DIR / "videos"
OUTPUT_REPORTS_DIR = OUTPUTS_DIR / "reports"
OUTPUT_JSON_DIR = OUTPUTS_DIR / "json"
OUTPUT_DEBUG_DIR = OUTPUTS_DIR / "debug"

# ============================================================
# Models
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"

# ============================================================
# Logs
# ============================================================

LOGS_DIR = PROJECT_ROOT / "logs"

# ============================================================
# Documentation
# ============================================================

DOCS_DIR = PROJECT_ROOT / "docs"

# ============================================================
# Notebooks
# ============================================================

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ============================================================
# Automatically Create Required Directories
# ============================================================

DIRECTORIES = [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLES_DIR,
    FRAMES_DIR,
    ANNOTATIONS_DIR,
    OUTPUTS_DIR,
    OUTPUT_IMAGES_DIR,
    OUTPUT_VIDEOS_DIR,
    OUTPUT_REPORTS_DIR,
    OUTPUT_JSON_DIR,
    OUTPUT_DEBUG_DIR,
    MODELS_DIR,
    LOGS_DIR,
    DOCS_DIR,
    NOTEBOOKS_DIR,
]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)