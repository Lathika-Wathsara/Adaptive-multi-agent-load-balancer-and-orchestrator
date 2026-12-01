# File: src/agents/verifier.py
# Created: 2026-11-27
# Created by: Lathika
# Purpose: A second model challenges the checker's uncertain math and figure findings.
#          Updated 2026-11-30: a flagged PDF-text equation is not debated. It is copied from an
#          image of the page and checked afresh; a human sees it only if an error is found.
#          Updated 2026-12-01: the debate runs on Microsoft AutoGen Core.

import asyncio
import base64
import re
import time
from dataclasses import dataclass
from pathlib import Path

from autogen_core import (AgentId, CancellationToken, MessageContext, RoutedAgent,
                          SingleThreadedAgentRuntime, message_handler)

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


# ------------------------------------------- AutoGen agent that answers through our client
@dataclass
class Ask:
    text: str


@dataclass
class Reply:
    text: str


class ModelAgent(RoutedAgent):
    """An AutoGen agent backed by one model. It keeps its own conversation and calls it through
    a client with async call_model(model=..., messages=..., images=...), so latency is measured
    as usual."""

    def __init__(self, prompt, client, model, images=None):
        super().__init__("Take part in the check of one finding.")
        self.client, self.model, self.images = client, model, images
        self.messages = [{"role": "system", "content": prompt}]

    @message_handler
    async def answer(self, message: Ask, ctx: MessageContext) -> Reply:
        messages = [*self.messages, {"role": "user", "content": message.text}]
        call = asyncio.ensure_future(self.client.call_model(
            model=self.model, messages=messages, images=self.images))
        ctx.cancellation_token.link_future(call)    # cancelling the debate stops the call
        reply = await call
        self.messages = [*messages, {"role": "assistant", "content": reply.text}]
        return Reply(reply.text)


# -------------------------------------------------------------- what the verifier looks at
def is_uncertain(finding):
    return finding.confidence < CONFIDENT or finding.type.endswith("_unsure")


def find_step(paper, finding):
    """The math checker's step for the equation a finding is about, or None."""
    found = _EQUATION.match(finding.evidence)
    steps = math_checker.build_steps(paper, numbers=[found.group(1)]) if found else []
    return steps[0] if steps else None


def find_material(paper, agent, finding, image_root=vision_checker.REPO_ROOT):
    """(text, images) the finding is about, or None if it cannot be located in the paper."""
    if agent == "math_checker":
        step = find_step(paper, finding)
        return (math_checker.make_context(step), None) if step else None
    for item in vision_checker.build_items(paper, max_items=None):
        if finding.evidence.startswith(item["id"] + ":"):
            text = (f"{item['id']} caption: {item['caption']}\n"
                    f"Text citing it: {' '.join(item['paragraphs'])}\n")
            if item["kind"] == "table":
                return text + f"Table text:\n{item['text']}\n", None
            image = vision_checker.load_image(item["path"], image_root)
            return (text + "The figure is attached as an image.\n", [image]) if image else None
    return None


# ------------------------------------------- PDF-text equations: copy the image, check afresh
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


def recheck_verdict(checked):
    """Only an error goes to a human. If the model and its numeric test disagree, or there is
    no readable answer, the equation is "not_verified"."""
    verdict, test = checked["verdict"], checked["test"]["status"]
    if verdict == "error" and test != "pass":
        return "needs_human"
    if verdict == "ok" and test != "fail":
        return "rejected"
    return "not_verified"


async def check_from_image(step, record, client, pdf_path, crop_dir):
    """Copy the equation from the page image and check that copy with the math checker's own
    prompt. The first report is not passed on, so the model cannot just agree with it."""
    found = equation_png(pdf_path, step["number"]) if pdf_path else None
    if not found:
        record["reason"] = "no image of the equation was available"
        return
    if crop_dir:
        record["image_path"] = save_crop(found[0], crop_dir, pdf_path, step["number"])
    record["image_copy"] = await copy_equation(client, found[0], step["number"])
    if not record["image_copy"]:
        record["reason"] = "the image copy was empty"
        return
    checked = await math_checker.check_step({**step, "latex": record["image_copy"]}, client,
                                            record["verifier_model"])
    record.update(verdict=recheck_verdict(checked), reason=checked["reason"], recheck=checked,
                  rechecked=True)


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
    runtime = SingleThreadedAgentRuntime()
    cancellation = CancellationToken()
    await ModelAgent.register(runtime, "verifier", lambda: ModelAgent(
        VERIFIER_PROMPT, client, verifier_model, images))
    await ModelAgent.register(runtime, "checker", lambda: ModelAgent(
        CHECKER_PROMPT, client, checker_model, images))
    runtime.start()

    async def ask(name, text):
        reply = await runtime.send_message(Ask(text), recipient=AgentId(name, "default"),
                                           cancellation_token=cancellation)
        return reply.text

    case = f"{material}\nReported finding ({finding.type}): {finding.evidence}\n\n"
    try:
        challenge = await ask(
            "verifier", case + "Do not solve the problem yet. Ask the checker one short question "
                               "(at most 60 words) whose answer would show whether this report "
                               "is right.")
        answer = await ask(
            "checker", case + f"Reviewer's challenge: {challenge}\n\n"
                              "Answer in at most 150 words and say whether you still stand by "
                              "the report.")
        decision = await ask(
            "verifier",
            f"The checker answered: {answer}\n\n"
            "Check the material yourself and decide. confirmed: the paper really has this flaw. "
            "rejected: the paper is correct here. needs_human: you cannot tell from this "
            "material. "
            'Reply with one JSON object only: {"verdict": "confirmed" or "rejected" or '
            '"needs_human", "reason": "one sentence"}')
    finally:
        cancellation.cancel()
        try:
            await runtime.stop_when_idle()
        finally:
            await runtime.close()
    verdict, reason = read_verdict(decision)
    return {"verdict": verdict, "reason": reason, "challenge": challenge, "answer": answer}


async def verify_findings(paper, agent, result, client, checker_model, verifier_model=None,
                          enabled=True, image_root=vision_checker.REPO_ROOT, pdf_path=None,
                          crop_dir=None):
    """One record per uncertain math or figure finding; result itself is not changed.

    client: used only for the verifier, so its time stays out of the checker's latency.
    enabled=False: no model calls, every uncertain finding goes to a human.
    pdf_path: the paper's PDF, used to copy PDF-text equations from the page image. Leave it
    out if the paper's text was altered, because the page would not show the same equation.
    crop_dir: folder where that image is saved, so a human can look at it.

    Verdicts: LaTeX equations and figures are debated and end "confirmed", "rejected" or
    "needs_human". PDF-text equations are checked from the image and end "needs_human" (error
    found), "rejected" (no error) or "not_verified" (unsure, no image, or a failed call). An equation
    that cannot be located is also "not_verified".
    """
    if agent not in VERIFIER_MODELS:
        return []
    verifier_model = verifier_model or VERIFIER_MODELS[agent]
    records = []
    for index, finding in enumerate(result.findings):
        if not is_uncertain(finding):
            continue
        record = {"finding_index": index, "type": finding.type, "confidence": finding.confidence,
                  "verdict": "needs_human", "reason": "", "debated": False, "rechecked": False,
                  "checker_model": checker_model, "verifier_model": verifier_model,
                  "same_model": checker_model == verifier_model,
                  "challenge": "", "answer": "", "image_copy": "", "image_path": "",
                  "recheck": None, "seconds": 0.0}
        records.append(record)
        if not enabled:
            record["reason"] = "the verifier is switched off"
            continue
        start = time.perf_counter()
        try:
            step = find_step(paper, finding) if agent == "math_checker" else None
            if step and step["source"] == "pdf":
                record["verdict"] = "not_verified"
                await check_from_image(step, record, client, pdf_path, crop_dir)
            else:
                material = find_material(paper, agent, finding, image_root)
                if material is None:
                    if agent == "math_checker":     # nothing to show a human
                        record["verdict"] = "not_verified"
                    record["reason"] = "the equation, figure or table was not found"
                    continue
                record.update(await debate(*material, finding, client, checker_model,
                                           verifier_model))
                record["debated"] = True
        except Exception as error:                  # one failed call must not lose the others
            record["reason"] = f"the verifier failed: {type(error).__name__}: {error}"[:300]
        record["seconds"] = time.perf_counter() - start
    return records
