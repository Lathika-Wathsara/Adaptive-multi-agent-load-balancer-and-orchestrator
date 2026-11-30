# File: src/agents/verifier.py
# Created: 2026-11-27
# Created by: Lathika
# Purpose: A second model challenges the checker's uncertain math and figure findings.
#          Updated 2026-11-30: PDF-text equations are also copied from an image of the page
#          and always end with a human check instead of "confirmed".

import base64
import re
import time
from pathlib import Path

from ag2 import Agent
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput

from src.agents import math_checker, vision_checker
from src.tools.equation_image import equation_png

# The verifier model is fixed (only the checker's model is chosen by the router).
VERIFIER_MODELS = {"math_checker": "qwen3:14b", "figure_checker": "qwen2.5vl:7b"}
CONFIDENT = 0.80                    # findings below this confidence (or "..._unsure") are checked
VERDICTS = ("confirmed", "rejected", "needs_human")
COPY_MODEL = VERIFIER_MODELS["figure_checker"]      # copies an equation from its image

VERIFIER_PROMPT = ("You are a sceptical reviewer. Another model reported a possible flaw in a "
                   "research paper. You test that report against the material you are given. "
                   "You never guess.")
CHECKER_PROMPT = ("You reported a possible flaw in a research paper. Answer the reviewer's "
                  "challenge honestly using only the material given. Withdraw the report if it "
                  "is wrong.")

# The copy request never mentions the reported flaw, so the model cannot just agree with it.
COPY_PROMPT = ("The image shows an equation from a research paper, with its number ({n}). Copy only "
               "the equation numbered ({n}) as LaTeX, exactly as printed: every sign, exponent, "
               "subscript, bar and summation limit. Do not correct or simplify anything. Reply with "
               "the LaTeX only.")

_EQUATION = re.compile(r"^Equation \((\S+?)\):")


# ------------------------------------------------------ AG2 model backed by our own client
class PoolConfig:
    """AG2 model setting that sends each call through a client with
    async call_model(model=..., messages=..., images=...), so latency is measured as usual."""

    provider = "ollama"

    def __init__(self, client, model, images=None):
        self.client, self.model, self.images = client, model, images

    def copy(self):
        return self

    def create(self):
        return self._call

    async def _call(self, events, context, **_):
        messages = [{"role": "system", "content": "\n".join(context.prompt)}]
        for event in events:
            if isinstance(event, ModelRequest):
                text = "\n".join(p.content for p in event.parts if isinstance(p, TextInput))
                messages.append({"role": "user", "content": text})
            elif isinstance(event, ModelResponse):
                messages.append({"role": "assistant", "content": event.content or ""})
        reply = await self.client.call_model(model=self.model, messages=messages, images=self.images)
        message = ModelMessage(reply.text)
        await context.send(message)
        return ModelResponse(message)


# -------------------------------------------------------------- what the verifier looks at
def is_uncertain(finding):
    return finding.confidence < CONFIDENT or finding.type.endswith("_unsure")


def find_material(paper, agent, finding, image_root=vision_checker.REPO_ROOT, copy=""):
    """(text, images, number) the finding is about, or None if it cannot be located in the paper.
    number is set only for an equation that was read from PDF text. copy: that equation as read
    from the page image; it then replaces the garbled text, so the models see one version."""
    if agent == "math_checker":
        found = _EQUATION.match(finding.evidence)
        steps = math_checker.build_steps(paper, numbers=[found.group(1)]) if found else []
        if not steps:
            return None
        from_pdf = steps[0]["source"] == "pdf"
        step, warning = steps[0], ""
        if from_pdf and copy:
            step = {**step, "latex": copy}
            warning = (f"Equation ({step['number']}) below was copied from an image of the page; "
                       "the copy may contain small mistakes. The other text and equations were "
                       "read from PDF text and may be garbled.\n")
        elif from_pdf:
            warning = "Warning: this equation was read from PDF text and may be garbled.\n"
        return (warning + math_checker.make_context(step), None,
                steps[0]["number"] if from_pdf else None)
    for item in vision_checker.build_items(paper, max_items=None):
        if finding.evidence.startswith(item["id"] + ":"):
            text = (f"{item['id']} caption: {item['caption']}\n"
                    f"Text citing it: {' '.join(item['paragraphs'])}\n")
            if item["kind"] == "table":
                return text + f"Table text:\n{item['text']}\n", None, None
            image = vision_checker.load_image(item["path"], image_root)
            return (text + "The figure is attached as an image.\n", [image], None) if image else None
    return None


def save_crop(image, crop_dir, pdf_path, number):
    """Save the equation image for the human check and return its path."""
    path = Path(crop_dir) / f"{Path(pdf_path).stem}_eq{number}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image)
    return str(path)


async def copy_equation(client, image, number):
    """The equation as the vision model reads it from the page image."""
    reply = await client.call_model(
        model=COPY_MODEL, images=[base64.b64encode(image).decode("ascii")],
        messages=[{"role": "user", "content": COPY_PROMPT.format(n=number)}])
    return reply.text.strip()


def read_verdict(text):
    """(verdict, reason). Anything unreadable goes to a human."""
    data = vision_checker.read_json(text) or {}
    verdict = str(data.get("verdict", "")).strip().lower().replace(" ", "_")
    if verdict not in VERDICTS:
        return "needs_human", "the verifier's verdict could not be read"
    return verdict, str(data.get("reason", "")).strip()


# ---------------------------------------------------------------------- one conversation
async def debate(material, images, finding, client, checker_model, verifier_model):
    """One round: the verifier challenges, the checker answers, the verifier decides."""
    verifier = Agent("verifier", prompt=VERIFIER_PROMPT,
                     config=PoolConfig(client, verifier_model, images))
    checker = Agent("checker", prompt=CHECKER_PROMPT,
                    config=PoolConfig(client, checker_model, images))
    case = f"{material}\nReported finding ({finding.type}): {finding.evidence}\n\n"

    challenge = await verifier.ask(
        case + "Do not solve the problem yet. Ask the checker one short question (at most 60 "
               "words) whose answer would show whether this report is right.")
    answer = await checker.ask(
        case + f"Reviewer's challenge: {challenge.body}\n\n"
               "Answer in at most 150 words and say whether you still stand by the report.")
    decision = await challenge.ask(
        f"The checker answered: {answer.body}\n\n"
        "Check the material yourself and decide. confirmed: the paper really has this flaw. "
        "rejected: the paper is correct here. needs_human: you cannot tell from this material. "
        'Reply with one JSON object only: {"verdict": "confirmed" or "rejected" or '
        '"needs_human", "reason": "one sentence"}')
    verdict, reason = read_verdict(decision.body or "")
    return {"verdict": verdict, "reason": reason,
            "challenge": challenge.body, "answer": answer.body}


async def verify_findings(paper, agent, result, client, checker_model, verifier_model=None,
                          enabled=True, image_root=vision_checker.REPO_ROOT, pdf_path=None,
                          crop_dir=None):
    """One record per uncertain math or figure finding; result itself is not changed.

    client: used only for the debate, so its time stays out of the checker's latency.
    enabled=False: no model calls, every uncertain finding goes to a human.
    pdf_path: the paper's PDF, used to copy PDF-text equations from the page image. Leave it
    out if the paper's text was altered, because the page would not show the same equation.
    crop_dir: folder where that image is saved, so a human can look at it.
    A PDF-text equation never ends as "confirmed": it goes to a human ("rejected" can stay).
    """
    if agent not in VERIFIER_MODELS:
        return []
    verifier_model = verifier_model or VERIFIER_MODELS[agent]
    records = []
    for index, finding in enumerate(result.findings):
        if not is_uncertain(finding):
            continue
        record = {"finding_index": index, "type": finding.type, "confidence": finding.confidence,
                  "verdict": "needs_human", "reason": "", "debated": False,
                  "checker_model": checker_model, "verifier_model": verifier_model,
                  "same_model": checker_model == verifier_model,
                  "challenge": "", "answer": "", "image_copy": "", "copy_error": "",
                  "image_path": "", "seconds": 0.0}
        records.append(record)
        if not enabled:
            record["reason"] = "the verifier is switched off"
            continue
        start = time.perf_counter()
        try:
            material = find_material(paper, agent, finding, image_root)
            if material is None:
                record["reason"] = "the equation, figure or table was not found"
                continue
            text, images, number = material
            if number and pdf_path:
                try:
                    found = equation_png(pdf_path, number)
                    if found:
                        if crop_dir:
                            record["image_path"] = save_crop(found[0], crop_dir, pdf_path, number)
                        record["image_copy"] = await copy_equation(client, found[0], number)
                except Exception as error:          # debate without the copy
                    record["copy_error"] = f"{type(error).__name__}: {error}"[:300]
            if record["image_copy"]:
                text = find_material(paper, agent, finding, image_root, record["image_copy"])[0]
            record.update(await debate(text, images, finding, client, checker_model,
                                       verifier_model))
            record["debated"] = True
            if number and record["verdict"] == "confirmed":
                record["verdict"] = "needs_human"
                record["reason"] = ("an equation read from PDF text needs a human to confirm it: "
                                    + record["reason"])
        except Exception as error:                  # one failed call must not lose the others
            record["reason"] = f"the debate failed: {type(error).__name__}: {error}"[:300]
        record["seconds"] = time.perf_counter() - start
    return records
