# File: tests/test_verifier.py
# Created: 2026-11-27
# Created by: Lathika
# Purpose: Tests for src/agents/verifier.py with a scripted fake model (no Ollama).

import asyncio
import base64

import pytest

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


def math_result(kind="math_error", confidence=0.5, number="1"):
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
    assert "|a - b|^{2}" in first[1]["content"]
    assert "Show the cross term." in client.calls[1]["messages"][1]["content"]
    last = client.calls[2]["messages"]      # the verifier keeps its own conversation
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user"]
    assert last[2]["content"] == "Show the cross term."
    assert "The cross term is gone." in last[3]["content"]


PDF_RESULT = math_result(number="2")
COPY = "d = |a|^{2} + |b|^{2} - COPY"


def fake_image(monkeypatch, found=(b"png", 1, (0, 0, 1, 1))):
    monkeypatch.setattr(v, "equation_png", lambda path, number: found)


def answer(verdict):
    return f'{{"verdict": "{verdict}", "reason": "fresh reason", "confidence": 0.9}}'


def test_pdf_equation_is_checked_afresh_from_the_image(monkeypatch):
    fake_image(monkeypatch)
    client = FakeClient(COPY, answer("ok"))
    [record] = run(client, PDF_RESULT, pdf_path="paper.pdf")
    assert record["verdict"] == "rejected" and record["rechecked"] and not record["debated"]
    assert [c["model"] for c in client.calls] == ["qwen2.5vl:7b", "qwen3:14b"]
    assert client.calls[0]["images"] and "(2)" in client.calls[0]["messages"][0]["content"]
    assert f"Equation (2): {COPY}" in client.calls[1]["messages"][1]["content"]
    assert "a term is missing" not in str([c["messages"] for c in client.calls])


def test_pdf_error_goes_to_a_human(monkeypatch):
    fake_image(monkeypatch)
    client = FakeClient(COPY, answer("error"), "NONE")      # "NONE": no numeric test
    [record] = run(client, PDF_RESULT, pdf_path="paper.pdf")
    assert record["verdict"] == "needs_human" and record["reason"] == "fresh reason"


def test_pdf_unsure_or_unreadable_is_not_verified(monkeypatch):
    fake_image(monkeypatch)
    assert run(FakeClient(COPY, answer("unsure")), PDF_RESULT,
               pdf_path="p.pdf")[0]["verdict"] == "not_verified"
    assert run(FakeClient(COPY, "maybe", "maybe"), PDF_RESULT,
               pdf_path="p.pdf")[0]["verdict"] == "not_verified"


def test_disagreement_with_the_numeric_test_is_not_verified():
    def checked(verdict, test):
        return v.recheck_verdict({"verdict": verdict, "test": {"status": test}})
    assert checked("error", "fail") == "needs_human" and checked("error", "error") == "needs_human"
    assert checked("error", "pass") == "not_verified" and checked("ok", "fail") == "not_verified"
    assert checked("ok", "pass") == "rejected" and checked("unchecked", "none") == "not_verified"


def test_no_image_means_not_verified_without_calls(monkeypatch):
    fake_image(monkeypatch, None)
    for options in ({}, {"pdf_path": "p.pdf"}):
        client = FakeClient()
        [record] = run(client, PDF_RESULT, **options)
        assert record["verdict"] == "not_verified" and client.calls == []


def test_empty_copy_or_failed_call_is_not_verified(monkeypatch):
    fake_image(monkeypatch)
    assert run(FakeClient(""), PDF_RESULT, pdf_path="p.pdf")[0]["verdict"] == "not_verified"
    [record] = run(FakeClient(TimeoutError("slow")), PDF_RESULT, pdf_path="p.pdf")
    assert record["verdict"] == "not_verified" and "TimeoutError" in record["reason"]


def test_equation_image_is_saved_for_the_human(monkeypatch, tmp_path):
    fake_image(monkeypatch)
    [record] = run(FakeClient(TimeoutError("slow")), PDF_RESULT, pdf_path="paper.pdf",
                   crop_dir=tmp_path / "crops")
    saved = tmp_path / "crops" / "paper_eq2.png"
    assert record["image_path"] == str(saved) and saved.read_bytes() == b"png"


def test_latex_equation_is_not_copied(monkeypatch):
    monkeypatch.setattr(v, "equation_png", lambda path, number: 1 / 0)
    [record] = run(replies("confirmed"), math_result(), pdf_path="p.pdf")
    assert record["verdict"] == "confirmed" and not record["rechecked"]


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


class SlowClient:
    """Never replies; records whether its call was cancelled."""

    def __init__(self):
        self.started, self.cancelled = asyncio.Event(), False

    async def call_model(self, model, messages, images=None):
        self.started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def test_cancelling_stops_the_running_model_call():
    async def go():
        client = SlowClient()
        task = asyncio.create_task(v.verify_findings(PAPER, "math_checker", math_result(),
                                                     client, "deepseek-r1:7b"))
        await asyncio.wait_for(client.started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert client.cancelled

    asyncio.run(go())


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
    assert record["verdict"] == "not_verified" and client.calls == []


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
