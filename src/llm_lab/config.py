"""Central project configuration for the LLM-research workspace (Scheme A).

The project root is resolved from the ``LLM_RESEARCH_ROOT`` environment variable
so the exact same code runs locally (``E:\\llm-research``) and on a mounted
Google Colab Drive (``/content/drive/MyDrive/llm-research``) without edits.

Typical use::

    from llm_lab.config import ROOT, MODELS_BASE, MODELS_DERIVED, DATA_DIR, RUNS_DIR
    from llm_lab.config import resolve_model

    model_dir = resolve_model("Recurloop-766M")
    soup_dir  = resolve_model("Recurloop-766M-soup2-0.25-0.25")

All public paths are ``pathlib.Path`` objects and are relative to ``ROOT``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Union

__all__ = [
    "ROOT",
    "HF_CACHE",
    "MODELS_DIR",
    "MODELS_BASE",
    "MODELS_DERIVED",
    "DATA_DIR",
    "RUNS_DIR",
    "SRC_DIR",
    "PACKAGE_DIR",
    "SCRIPTS_DIR",
    "CONFIGS_DIR",
    "NOTEBOOKS_DIR",
    "REPOS_DIR",
    "DOCS_DIR",
    "ENV_PYTHON",
    "BENCHES_DIR",
    "SYNTHESIS_DIR",
    "EVAL_RESULTS_DIR",
    "LOGS_DIR",
    "LEGACY_RUNS_DIR",
    "resolve",
    "resolve_model",
    "list_base_models",
    "list_derived_models",
    "list_benches",
    "list_template_names",
]

# --------------------------------------------------------------------------- #
# Root resolution
# --------------------------------------------------------------------------- #
# Derive the default root from this file's location (src/llm_lab/config.py ->
# <root>/src/llm_lab), so the package works locally and on Colab without any
# drive-letter literal.  LLM_RESEARCH_ROOT still takes precedence.
_DEFAULT_ROOT: Path = Path(__file__).resolve().parents[2]
ROOT: Path = Path(os.environ.get("LLM_RESEARCH_ROOT", str(_DEFAULT_ROOT))).expanduser()

# --------------------------------------------------------------------------- #
# Top-level layout
# --------------------------------------------------------------------------- #
MODELS_DIR: Path = ROOT / "models"
MODELS_BASE: Path = MODELS_DIR / "base"
MODELS_DERIVED: Path = MODELS_DIR / "derived"

DATA_DIR: Path = ROOT / "data"
RUNS_DIR: Path = ROOT / "runs"

SRC_DIR: Path = ROOT / "src"
PACKAGE_DIR: Path = SRC_DIR / "llm_lab"
SCRIPTS_DIR: Path = ROOT / "scripts"
CONFIGS_DIR: Path = ROOT / "configs"
NOTEBOOKS_DIR: Path = ROOT / "notebooks"
REPOS_DIR: Path = ROOT / "repos"
DOCS_DIR: Path = ROOT / "docs"

ENV_PYTHON: Path = ROOT / "envs" / "recurloop" / "Scripts" / "python.exe"

# Hugging Face cache: honour the caller's HF_HOME, otherwise use the in-project
# cache (which is ignored by git and shared with Colab via LLM_RESEARCH_ROOT).
HF_CACHE: Path = Path(os.environ.get("HF_HOME", str(ROOT / "cache" / "huggingface"))).expanduser()

# Frequently used sub-paths.
BENCHES_DIR: Path = DATA_DIR / "benches"
SYNTHESIS_DIR: Path = DATA_DIR / "synthesis"
EVAL_RESULTS_DIR: Path = RUNS_DIR / "eval_results"
LOGS_DIR: Path = RUNS_DIR / "logs"
LEGACY_RUNS_DIR: Path = RUNS_DIR / "legacy_2026-12-05"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def resolve(path: Union[str, Path]) -> Path:
    """Resolve ``path`` relative to :data:`ROOT` (absolute paths pass through)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def _series_dirs() -> List[Path]:
    """Return the ``<series>`` directories that directly contain model folders.

    Layout (Scheme A):
      * ``models/base/Recurloop/<model>``
      * ``models/base/<vendor>/<series>/<model>``
      * ``models/derived/<series>/<model>``
    """
    series: List[Path] = []
    if MODELS_BASE.is_dir():
        series.append(MODELS_BASE / "Recurloop")
        for vendor in MODELS_BASE.iterdir():
            if not vendor.is_dir() or vendor.name.startswith(".") or vendor.name == "Recurloop":
                continue
            for sub in vendor.iterdir():
                if sub.is_dir() and not sub.name.startswith("."):
                    series.append(sub)
    if MODELS_DERIVED.is_dir():
        for sub in MODELS_DERIVED.iterdir():
            if sub.is_dir() and not sub.name.startswith("."):
                series.append(sub)
    return series


def _iter_model_dirs() -> List[Path]:
    """Return every model directory under ``models/base`` and ``models/derived``.

    Uses the declared series layout so that very large, partially-downloaded
    checkpoints (which may contain only a ``.cache`` folder) are still counted
    and resolvable.
    """
    out: List[Path] = []
    for sdir in _series_dirs():
        if not sdir.is_dir():
            continue
        for child in sdir.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                out.append(child)
    return out


_INDEX: Optional[Dict[str, Path]] = None


def _model_index() -> Dict[str, Path]:
    """Lazy ``basename -> model dir`` index (also keyed by vendor--name)."""
    global _INDEX
    if _INDEX is None:
        idx: Dict[str, Path] = {}
        for d in _iter_model_dirs():
            idx.setdefault(d.name, d)
            # Legacy ``<org>--<name>`` alias, e.g. openbmb--MiniCPM5-1B.
            try:
                rel = d.relative_to(MODELS_DIR)
                parts = rel.parts
                if "base" in parts:
                    i = parts.index("base")
                    org = parts[i + 1]
                    idx.setdefault(f"{org}--{d.name}", d)
                elif "derived" in parts:
                    i = parts.index("derived")
                    org = parts[i + 1]
                    idx.setdefault(f"{org}--{d.name}", d)
            except ValueError:
                pass
        _INDEX = idx
    return _INDEX


def resolve_model(name: Union[str, Path]) -> Path:
    """Resolve a model name, legacy ``org--name`` alias, or relative/absolute path.

    Resolution order:
      1. absolute path that exists;
      2. path relative to the project root that exists;
      3. exact basename match under ``models/base`` or ``models/derived``;
      4. legacy ``<vendor>--<model>`` alias.

    Raises
    ------
    FileNotFoundError
        If no directory matches; the message lists close candidates.
    """
    p = Path(name).expanduser()
    if p.is_absolute() and p.exists():
        return p

    rel = ROOT / p
    if rel.exists() and rel.is_dir():
        return rel

    key = p.name if (p.parent != Path(".")) else str(p)
    if key.endswith(("/", "\\")):
        key = key.rstrip("/\\")

    idx = _model_index()
    if key in idx:
        return idx[key]

    # Also accept a path fragment such as models/base/openbmb/MiniCPM-5/MiniCPM5-1B.
    norm = str(p).replace("\\", "/").strip("/")
    if norm.startswith("models/"):
        cand = ROOT / norm
        if cand.is_dir():
            return cand

    # Fuzzy candidates for a helpful error message.
    low = key.lower()
    near = sorted(n for n in idx if low in n.lower())[:8]
    hint = f" Candidates: {near}" if near else ""
    raise FileNotFoundError(f"Cannot resolve model {name!r} under {MODELS_BASE} / {MODELS_DERIVED}.{hint}")


# --------------------------------------------------------------------------- #
# Inventory helpers (used by the Colab quick-start notebook)
# --------------------------------------------------------------------------- #
def list_base_models() -> List[str]:
    """Return sorted model names available under ``models/base``."""
    return sorted(d.name for d in _iter_model_dirs() if MODELS_BASE in d.parents)


def list_derived_models() -> List[str]:
    """Return sorted model names available under ``models/derived``."""
    return sorted(d.name for d in _iter_model_dirs() if MODELS_DERIVED in d.parents)


def list_benches() -> List[str]:
    """Return the official benchmark files under ``data/benches``."""
    if not BENCHES_DIR.is_dir():
        return []
    return sorted(p.name for p in BENCHES_DIR.iterdir() if p.is_file())


def list_template_names() -> List[str]:
    """Return the synthetic template family files (names only)."""
    tdir = SYNTHESIS_DIR / "templates"
    if not tdir.is_dir():
        return []
    return sorted(p.name for p in tdir.glob("templates_*.json"))


if __name__ == "__main__":  # tiny self-test: `python -m llm_lab.config`
    print(f"ROOT           = {ROOT}")
    print(f"PACKAGE_DIR    = {PACKAGE_DIR}")
    print(f"MODELS_BASE    = {MODELS_BASE} ({len(list_base_models())} models)")
    print(f"MODELS_DERIVED = {MODELS_DERIVED} ({len(list_derived_models())} models)")
    print(f"DATA_DIR       = {DATA_DIR}")
    print(f"RUNS_DIR       = {RUNS_DIR}")
    print(f"benches        = {list_benches()}")
    for n in ("Recurloop-766M", "Recurloop-766M-soup2-0.25-0.25", "openbmb--MiniCPM5-1B"):
        print(f"resolve_model({n!r}) -> {resolve_model(n)}")
