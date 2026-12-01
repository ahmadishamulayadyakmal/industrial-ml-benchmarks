"""Keep checked-in evidence in sync with the code that produced it."""

from __future__ import annotations

import json
from pathlib import Path

from src.bof_soft_sensor import run_case

RESULTS_JSON = Path(__file__).resolve().parents[1] / "docs" / "results.json"


def test_checked_in_results_match_a_fresh_run() -> None:
    assert RESULTS_JSON.exists(), "docs/results.json is missing; run 'python scripts/run_case.py'"
    stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    fresh = run_case()
    assert stored == fresh, "docs/results.json is stale; run 'python scripts/run_case.py'"
