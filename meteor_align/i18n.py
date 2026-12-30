"""Translate by original Chinese text; the Chinese text itself is the fallback."""
import json
import os
from pathlib import Path

LANGUAGES = {"zh": "简体中文", "en": "English"}
_DIR = Path(__file__).resolve().parent / "locales"
_catalogs = {}


def language():
    value = os.environ.get("METEOR_LANG", "zh")
    return value if value in LANGUAGES else "zh"


def _catalog(code):
    if code not in _catalogs:
        path = _DIR / (code + ".json")
        _catalogs[code] = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    return _catalogs[code]


def tr(text, **fields):
    text = _catalog(language()).get(text, text)
    return text.format(**fields) if fields else text


def saved_language(settings_dir):
    """Return 'en'/'zh' from the saved choice, or None on first run."""
    try:
        value = (Path(settings_dir) / "language.txt").read_text("utf-8").strip()
    except OSError:
        return None
    return value if value in LANGUAGES else None


def save_language(settings_dir, code):
    if code not in LANGUAGES:
        raise ValueError(code)
    Path(settings_dir).mkdir(parents=True, exist_ok=True)
    (Path(settings_dir) / "language.txt").write_text(code, "utf-8")
