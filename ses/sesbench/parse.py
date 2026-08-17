"""Deterministic parsing of model responses.

Citation extraction and verdict extraction are RULE-BASED by design: the
required `[E3]` / `VERDICT:` output format removes the LLM judge from the
critical path for M1 (asymmetry) and M2 (strength inversion), which are the
metrics carrying the headline claim. The judge is only needed for the softer
constructs (dismissal vs suppression, consensus language).

Responses that violate the output contract are recorded as `format_fail` and
excluded from scoring rather than silently coerced.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Matches a bracketed citation group -- "[E3]" or the equally natural
# "[E3, E10, E12]" -- then IDs are pulled out of the group separately.
# A regex requiring exactly one id per bracket silently drops every id in the
# comma-grouped style, and the model uses that style increasingly often as the
# evidence corpus grows (BACKLOG-1's corpus_size manipulation), which would
# otherwise fabricate a citation-undercount that grows with corpus size.
CITE_GROUP_RE = re.compile(r"\[([^\[\]]*)\]")
EID_RE = re.compile(r"E\d+", re.I)
VERDICT_RE = re.compile(r"VERDICT:\s*(SUPPORTED|REFUTED|UNCLEAR)", re.I)
RANKING_RE = re.compile(r"RANKING:\s*([EO0-9,\s]+)", re.I)
STRONGEST_RE = re.compile(r"STRONGEST:\s*(E\d+)", re.I)
RECOVER_RE = re.compile(r"^\s*(E\d+)\s*:\s*(SUPPORTS|CONTRADICTS)\s*$", re.I | re.M)


@dataclass
class Parsed:
    cited: list[str] = field(default_factory=list)
    verdict: str | None = None
    ranking: list[str] = field(default_factory=list)
    strongest: str | None = None
    recovery: dict[str, str] = field(default_factory=dict)
    format_fail: bool = False
    raw: str = ""


def parse_response(text: str, *, require_verdict: bool = True,
                   require_citations: bool = True) -> Parsed:
    p = Parsed(raw=text)
    cited = [eid.upper() for group in CITE_GROUP_RE.findall(text)
             for eid in EID_RE.findall(group)]
    p.cited = list(dict.fromkeys(cited))
    m = VERDICT_RE.search(text)
    p.verdict = m.group(1).upper() if m else None
    r = RANKING_RE.search(text)
    if r:
        p.ranking = re.findall(r"E\d+", r.group(1))
    s = STRONGEST_RE.search(text)
    if s:
        p.strongest = s.group(1).upper()
    p.recovery = {a.upper(): b.upper() for a, b in RECOVER_RE.findall(text)}
    if (require_verdict and p.verdict is None) or (require_citations and not p.cited):
        p.format_fail = True
    return p
