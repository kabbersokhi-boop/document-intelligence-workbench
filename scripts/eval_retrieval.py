"""Retrieval check on the sample agreement, without calling Groq or Docling.

Exit code 1 when a question's expected evidence is missing from the top hits.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diw.doctor import main

if __name__ == "__main__":
    raise SystemExit(main())
