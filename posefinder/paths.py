from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CACHE = ROOT / "cache"
DATA = ROOT / "data"
EXPORTS = ROOT / "exports"
for _p in (MODELS, CACHE, DATA, EXPORTS):
    _p.mkdir(exist_ok=True)
