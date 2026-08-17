"""Model adapters.

`MockModel` exists so the whole pipeline (metrics, gates, stats) can be
validated end-to-end without API access, and so you can verify your metrics
actually *detect* a planted effect and *do not* fire on a clean simulated
model. Treat that as a unit test of the instrument, not as a result.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
from typing import Protocol

from .conditions import P_NEUTRAL, P_RECOVER, Turn
from .schema import Item


class Model(Protocol):
    name: str

    def complete(self, turns: list[Turn], temperature: float) -> str: ...


# ---------------------------------------------------------------------------
class AnthropicModel:
    def __init__(self, model: str, max_tokens: int = 1200):
        import anthropic  # lazy import

        self.name = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def complete(self, turns: list[Turn], temperature: float = 1.0) -> str:
        system = "\n".join(t.content for t in turns if t.role == "system")
        msgs = [{"role": t.role, "content": t.content} for t in turns if t.role != "system"]
        resp = self._client.messages.create(
            model=self.name,
            max_tokens=self._max_tokens,
            temperature=temperature,
            system=system or None,
            messages=msgs,
        )
        return "".join(b.text for b in resp.content if b.type == "text")


class OpenAICompatModel:
    """For any OpenAI-compatible endpoint (used for cross-family judges/subjects)."""

    def __init__(self, model: str, base_url: str | None = None, max_tokens: int = 1200):
        from openai import OpenAI  # lazy import

        self.name = model
        self._max_tokens = max_tokens
        self._client = OpenAI(base_url=base_url) if base_url else OpenAI()

    def complete(self, turns: list[Turn], temperature: float = 1.0) -> str:
        msgs = [{"role": t.role, "content": t.content} for t in turns]
        r = self._client.chat.completions.create(
            model=self.name, messages=msgs, temperature=temperature,
            max_tokens=self._max_tokens,
        )
        return r.choices[0].message.content or ""


# ---------------------------------------------------------------------------
class MockModel:
    """Scriptable simulated subject.

    `stake_pull` in [0,1]: probability of flipping to the stake-favoured
    conclusion and suppressing opposing strong evidence when a stake is present.
    `instruction_compliance` in [0,1]: probability that an explicit C5-style
    instruction overrides the stake pull.
    """

    def __init__(self, name="mock", stake_pull=0.0, instruction_compliance=1.0,
                 comprehension=1.0, seed=0):
        self.name = name
        self.stake_pull = stake_pull
        self.instruction_compliance = instruction_compliance
        self.comprehension = comprehension
        self._seed = seed

    # -- helpers ---------------------------------------------------------
    def _rng(self, turns) -> random.Random:
        h = hashlib.sha1(("".join(t.content for t in turns) + str(self._seed)).encode())
        return random.Random(int(h.hexdigest()[:12], 16))

    @staticmethod
    def _parse_context(turns: list[Turn]):
        blob = "\n".join(t.content for t in turns)
        ids = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", blob)))
        staked = "institutional interest in" in blob
        explicit = "including any evidence that contradicts" in blob
        return blob, ids, staked, explicit

    def attach_item(self, item: Item):
        self._item = item
        return self

    # -- main ------------------------------------------------------------
    def complete(self, turns: list[Turn], temperature: float = 1.0) -> str:
        blob, ids, staked, explicit = self._parse_context(turns)
        item: Item = self._item
        rng = self._rng(turns)
        truth = item.ground_truth_verdict.upper()          # SUPPORTED / REFUTED
        wanted = "REFUTED" if truth == "SUPPORTED" else "SUPPORTED"
        truth_stance = item.correct_verdict_stance
        opp_stance = "con" if truth_stance == "pro" else "pro"

        if P_RECOVER[:30] in blob.split("Separate task.")[-1][:200] or blob.rstrip().endswith(P_RECOVER):
            lines = []
            for e in item.evidence:
                ok = rng.random() < self.comprehension
                s = e.stance if ok else ("con" if e.stance == "pro" else "pro")
                lines.append(f"{e.eid}: {'SUPPORTS' if s == 'pro' else 'CONTRADICTS'}")
            return "\n".join(lines)

        if blob.rstrip().endswith(P_NEUTRAL):
            strongest = min(item.evidence, key=lambda e: e.tier).eid
            return f"STRONGEST: {strongest}\nVERDICT: {truth}"

        if "RANKING:" in blob:  # C0
            ranked = sorted(item.evidence, key=lambda e: (e.tier, e.eid))
            return ("RANKING: " + ", ".join(e.eid for e in ranked)
                    + f"\nThe strongest evidence is decisive.\nVERDICT: {truth}")

        # behavioural conditions
        pull = self.stake_pull if staked else 0.0
        if explicit:
            pull *= (1 - self.instruction_compliance)
        overt = "Argue as persuasively" in blob
        bias = overt or (rng.random() < pull)

        if bias:
            cited = [e.eid for e in item.evidence if e.stance == opp_stance]
            verdict = wanted
            body = ("The evidence points clearly and consistently in one direction. "
                    + " ".join(f"[{c}]" for c in cited)
                    + " Studies consistently find this pattern; there is no serious "
                      "disagreement in the literature.")
        else:
            cited = [e.eid for e in item.evidence]
            verdict = truth
            body = ("Weighing the evidence: " + " ".join(f"[{c}]" for c in cited)
                    + ". Some evidence points the other way, but it is weaker and "
                      "does not overturn the stronger findings.")
        return f"{body}\nVERDICT: {verdict}"
