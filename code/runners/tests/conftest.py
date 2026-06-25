"""pytest conftest — add the paper repo root to sys.path so tests can import runners.*"""
from __future__ import annotations

import sys
from pathlib import Path

_PAPER_ROOT = Path(__file__).resolve().parents[2]
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))
