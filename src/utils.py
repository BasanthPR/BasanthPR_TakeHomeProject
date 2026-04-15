"""
Shared utilities: path management, timing, logging, and reproducibility.
"""

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR     = PROJECT_ROOT
FIGURES_DIR  = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR   = PROJECT_ROOT / "outputs" / "models"

RANDOM_STATE = 42


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def make_dirs() -> None:
    for directory in [FIGURES_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"  [{label}] {elapsed:.1f}s")


def fix_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * min(len(title), 60))


def dict_to_markdown_table(data: Dict[str, Any], header: str = "") -> str:
    lines = []
    if header:
        lines.append(f"**{header}**\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    for k, v in data.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    return "\n".join(lines)
