# File: tests/test_verifier.py
# Created: 2026-11-27
# Created by: Lathika
# Purpose: Tests for src/agents/verifier.py with a scripted fake model (no Ollama).

import asyncio
import base64

from src.agents import verifier as v
from src.common.schemas import AgentResult, Finding, ModelResponse
from src.ingest.models import EquationInfo, FigureInfo, ParsedPaper


class FakeClient:
    """Replies in order; an Exception in the list is raised. Remembers every call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    async def call_model(self, model, messages, images=None):
        self.calls.append({"model": model, "messages": messages, "images": images})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ModelResponse(text=reply, model_name=model, latency=0.1)


PAPER = ParsedPaper(id="p", equation_meta=[
    EquationInfo(index=0, number="1", latex=r"d = |a - b|^{2}", source="tex"),
    EquationInfo(index=1, number="2", latex=r"d = |a|^{2} + |b|^{2}", source="pdf")])


def math_result(kind="math_error", confidence=0.5, number="2"):
    return AgentResult(findings=[Finding(type=kind, severity="medium", confidence=confidence,
                                         evidence=f"Equation ({number}): a term is missing.")])


def run(client, result, paper=PAPER, agent="math_checker", model="deepseek-r1:7b", **options):
    return asyncio.run(v.verify_findings(paper, agent, result, client, model, **options))


def replies(verdict):
    return FakeClient("Show the cross term.", "The cross term is gone.",
                      f'{{"verdict": "{verdict}", "reason": "because"}}')


def test_one_round_with_the_right_models_and_history():
    client = replies("confirmed")
    [record] = run(client, math_result())
    assert record["debated"] and not record["same_model"]
    assert [c["model"] for c in client.calls] == ["qwen3:14b", "deepseek-r1:7b", "qwen3:14b"]
    first = client.calls[0]["messages"]
    assert first[0]["role"] == "system" and "sceptical" in first[0]["content"]
    assert r"|a|^{2}" in first[1]["content"] and "garbled" in first[1]["content"]
    assert "Show the cross term." in client.calls[1]["messages"][1]["content"]
    last = client.calls[2]["messages"]      # the verifier keeps its own conversation
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user"]
    assert last[2]["content"] == "Show the cross term."
    assert "The cross term is gone." in last[3]["content"]


def test_pdf_text_alone_cannot_confirm():
    [record] = run(replies("confirmed"), math_result())
    assert record["verdict"] == "needs_human" and "needs a human" in record["reason"]


def test_latex_equation_can_be_confirmed():
    assert run(replies("confirmed"), math_result(number="1"))[0]["verdict"] == "confirmed"


def with_copy(*rest, verdict="confirmed"):
    return FakeClient(*rest, "Q?", "A.", f'{{"verdict": "{verdict}", "reason": "because"}}')


def test_image_copy_is_blind_and_goes_into_the_debate(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: (b"png", 1, (0, 0, 1, 1)))
    client = with_copy("d = |a|^2 - COPY")
    [record] = run(client, math_result(), pdf_path="paper.pdf")
    assert record["verdict"] == "needs_human" and record["image_copy"] == "d = |a|^2 - COPY"
    copy_call = client.calls[0]
    assert copy_call["model"] == "qwen2.5vl:7b" and copy_call["images"]
    assert "(2)" in copy_call["messages"][0]["content"]
    assert "a term is missing" not in str(copy_call["messages"])
    for call in client.calls[1:3]:
        text = call["messages"][1]["content"]
        assert "Equation (2): d = |a|^2 - COPY" in text and "copied from an image" in text
        assert "Warning: this equation was read" not in text
        assert text.count("\nEquation (2):") == 1


def test_rejected_stays_rejected_with_a_copy(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: (b"png", 1, (0, 0, 1, 1)))
    client = with_copy("copy", verdict="rejected")
    assert run(client, math_result(), pdf_path="p.pdf")[0]["verdict"] == "rejected"


def test_failed_copy_still_debates_but_cannot_confirm(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: (b"png", 1, (0, 0, 1, 1)))
    [record] = run(with_copy(TimeoutError("slow")), math_result(), pdf_path="p.pdf")
    assert record["debated"] and record["verdict"] == "needs_human"
    assert "TimeoutError" in record["copy_error"]


def test_equation_not_on_the_page_cannot_confirm(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: None)
    [record] = run(with_copy(), math_result(), pdf_path="p.pdf")
    assert record["image_copy"] == "" and record["verdict"] == "needs_human"


def test_equation_image_is_saved_for_the_human(monkeypatch, tmp_path):
    monkeypatch.setattr(v, "equation_png", lambda path, number: (b"png", 1, (0, 0, 1, 1)))
    [record] = run(with_copy(TimeoutError("slow")), math_result(), pdf_path="paper.pdf",
                   crop_dir=tmp_path / "crops")
    saved = tmp_path / "crops" / "paper_eq2.png"
    assert record["image_path"] == str(saved) and saved.read_bytes() == b"png"


def test_latex_equation_is_not_copied(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: 1 / 0)
    [record] = run(with_copy(), math_result(number="1"), pdf_path="p.pdf")
    assert record["verdict"] == "confirmed" and record["copy_error"] == ""


def test_rejected_and_needs_human():
    assert run(replies("rejected"), math_result())[0]["verdict"] == "rejected"
    assert run(replies("needs human"), math_result())[0]["verdict"] == "needs_human"


def test_unreadable_verdict_goes_to_a_human():
    [record] = run(FakeClient("a", "b", "I think so"), math_result())
    assert record["verdict"] == "needs_human" and record["debated"]


def test_failed_call_goes_to_a_human():
    [record] = run(FakeClient("a", TimeoutError("slow")), math_result())
    assert record["verdict"] == "needs_human" and not record["debated"]
    assert "TimeoutError" in record["reason"]


def test_confident_findings_are_left_alone():
    client = FakeClient()
    assert run(client, math_result(confidence=0.9)) == []
    assert client.calls == []


def test_unsure_type_is_checked_even_when_confident():
    assert len(run(replies("confirmed"), math_result("math_unsure", 0.9))) == 1


def test_verifier_off_makes_no_calls():
    client = FakeClient()
    [record] = run(client, math_result(), enabled=False)
    assert record["verdict"] == "needs_human" and not record["debated"] and client.calls == []


def test_same_model_is_flagged():
    [record] = run(replies("confirmed"), math_result(), model="qwen3:14b")
    assert record["same_model"]


def test_unknown_equation_makes_no_calls():
    client = FakeClient()
    [record] = run(client, math_result(number="9"))
    assert record["verdict"] == "needs_human" and client.calls == []


def test_other_agents_are_not_debated():
    assert run(FakeClient(), math_result(), agent="novelty") == []


def test_result_is_not_changed():
    result = math_result()
    before = result.model_dump()
    run(replies("rejected"), result)
    assert result.model_dump() == before


def figure_paper(path):
    return ParsedPaper(id="f", figure_meta=[FigureInfo(
        id="Figure 2", page=1, caption="Accuracy", path=str(path), citing_paragraphs=["It is 96%."])])


FIGURE_RESULT = AgentResult(findings=[Finding(
    type="figure_mismatch", severity="medium", confidence=0.6,
    evidence="Figure 2: the text says 96, the figure shows 91.")])


def test_figure_image_goes_with_every_call(tmp_path):
    image = tmp_path / "fig.png"
    image.write_bytes(b"png")
    client = replies("confirmed")
    [record] = run(client, FIGURE_RESULT, figure_paper(image), "figure_checker", "gemma3:4b")
    assert record["verdict"] == "confirmed"
    assert [c["model"] for c in client.calls] == ["qwen2.5vl:7b", "gemma3:4b", "qwen2.5vl:7b"]
    assert all(c["images"] == [base64.b64encode(b"png").decode()] for c in client.calls)


def test_missing_image_makes_no_calls(tmp_path):
    client = FakeClient()
    [record] = run(client, FIGURE_RESULT, figure_paper(tmp_path / "none.png"),
                   "figure_checker", "gemma3:4b")
    assert record["verdict"] == "needs_human" and client.calls == []
