# File: tests/test_quality_check.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for the scoring in scripts/quality_check.py (no models).

from scripts.quality_check import flagged, summary
from src.common.schemas import Finding


def finding(kind, evidence):
    return Finding(type=kind, severity="low", confidence=0.5, evidence=evidence)


def test_math_planted_counts_only_the_planted_equation():
    assert flagged("math_checker", [finding("math_unsure", "Equation (2): x")], "2")
    assert not flagged("math_checker", [finding("math_error", "Equation (3): x")], "2")


def test_math_clean_counts_only_errors():
    assert flagged("math_checker", [finding("math_error", "Equation (1): x")])
    assert not flagged("math_checker", [finding("math_unsure", "Equation (1): x")])


def test_figure_scoring_needs_a_mismatch_on_the_changed_number():
    wrong = [finding("figure_mismatch", "Figure 1: the text says 96.1 but ...")]
    assert flagged("figure_checker", wrong, "96.1")
    assert not flagged("figure_checker", wrong, "8.7")
    assert flagged("figure_checker", wrong)
    assert not flagged("figure_checker", [finding("figure_unsure", "x")])


def test_summary_counts():
    rows = [{"agent": "a", "model": "m", "planted": p, "flagged": True, "seconds": 2.0,
             "failed_calls": 0} for p in (True, False)]
    assert "found 1/1  false alarms 1/1  mean 2.0 s" in summary(rows)
