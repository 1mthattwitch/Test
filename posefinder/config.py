import tomllib

from .paths import ROOT

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8765},
    "folders": [],
    "google": {"api_key": "", "cx": ""},
    "vlm": {"api": "ollama", "base_url": "http://localhost:11434", "model": ""},
    "models": {"roots": [], "llama_server": ""},
}


def load() -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in DEFAULTS.items()}
    for name in ("config.toml", "config.local.toml"):
        p = ROOT / name
        if p.exists():
            data = tomllib.loads(p.read_text(encoding="utf-8"))
            for k, v in data.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
    return cfg
