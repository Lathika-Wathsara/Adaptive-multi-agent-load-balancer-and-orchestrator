# File: tests/test_score_flaws.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for scoring against planted errors (made-up key).

from scripts.score_flaws import planted_errors, score

KEY = [{"paper_id": "p", "errors": [
    {"type": "math_error", "location": "Equation (2)"},
    {"type": "table_mismatch", "location": "Section 4, text citing Table 1",
     "planted_text": "At 8 bits it is 55.5 dB", "correct_text": "At 8 bits it is 44.5 dB"}]}]


def row(kind, item, status, findings):
    return {"paper_id": "p", "task_type": kind, "item_id": item, "status": status,
            "decision": {"model": "m"}, "agent_result": {"findings": findings}}


def test_planted_and_clean_outcomes():
    errors = planted_errors(KEY)
    assert errors == {("p", "math", "2"): set(), ("p", "vision", "Table 1"): {"55.5"}}
    wrong = {"type": "table_mismatch", "evidence": "Table 1: the text says 55.5dB, the table has 4"}
    other = {"type": "table_mismatch", "evidence": "Table 1: the text says 8, the table has 55.5"}
    rows = [row("math", "2", "completed", [{"type": "math_error", "evidence": ""}]),
            row("math", "1", "completed", []), row("math", "3", "failed", []),
            row("vision", "Table 1", "incomplete", [wrong]),
            row("vision", "Table 1", "completed", [other]),
            row("vision", "Figure 1", "completed", [other])]
    table = score(rows, errors)
    assert table[("math", "m")]["found"] == 1 and table[("math", "m")]["passed"] == 1
    assert table[("math", "m")]["clean_no_answer"] == 1
    vision = table[("vision", "m")]
    assert (vision["found"], vision["missed"], vision["false_alarm"]) == (1, 1, 1)
