"""Filesystem locations. Override with env vars CG_MODEL_DIR / CG_BASE_DIR / CG_DATA_DIR / CG_RESULTS."""
import os
from pathlib import Path

MODEL_DIR = Path(os.environ.get("CG_MODEL_DIR", "/home/user/models/cellgemma"))
BASE_DIR = Path(os.environ.get("CG_BASE_DIR", "/home/user/models/gemma4_e4b_it_text"))
DATA_DIR = Path(os.environ.get("CG_DATA_DIR", "/home/user/data"))
RESULTS = Path(os.environ.get("CG_RESULTS", Path(__file__).resolve().parents[1] / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
BASE_REPO_URL = "https://huggingface.co/google/gemma-4-E4B-it/resolve/main/model.safetensors"
