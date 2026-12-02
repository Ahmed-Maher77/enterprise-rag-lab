"""Deterministic stub 'LLM' used when no real model is available (no API key, Ollama not
reachable). Anything produced with it must be labelled stub in the report - these are NOT real
model outputs and say nothing about real LLM quality.
"""

from __future__ import annotations

import re

from .retrieval import STOP, tokenize

STUB_BANNER = "Generated with a deterministic stub model — not real model quality"
_WH = re.compile(r"^(what|which|how|when|why|who|where|is|are|do|does|can|should)\b[\s\w]*?\b"
                 r"(is|are|does|do|did|can|for|to|of|by)?\s+", re.IGNORECASE)


class StubLLM:
    name = "deterministic-stub"

    def hyde(self, question: str) -> str:
        """Fake 'hypothetical answer': declarative rewrite of the question (no knowledge)."""
        core = re.sub(r"[?]", "", question).strip()
        core = _WH.sub("", core, count=1) or core
        return f"{core[0].upper()}{core[1:]} is described in the language reference as follows. {core}."

    def paraphrases(self, question: str, n: int = 3) -> list[str]:
        toks = tokenize(question)
        variants = [" ".join(toks),                       # keyword form
                    "Explain " + re.sub(r"[?]", "", question).lower(),
                    " ".join(reversed(toks))]             # order-scrambled keyword form
        return variants[:n]

    def answer(self, question: str, contexts: list[str]) -> str:
        """Extractive 'answer': the context sentence with highest query-term overlap."""
        q = set(tokenize(question))
        best, score = "", -1.0
        for ctx in contexts:
            for s in re.split(r"(?<=[.!?])\s+", ctx):
                sc = len(q & set(tokenize(s))) / (1 + 0.01 * len(s))
                if sc > score:
                    best, score = s, sc
        return best

    def judge(self, claim: str, contexts: list[str]) -> float:
        """Token-overlap 'entailment' in [0,1]."""
        c = {t for t in tokenize(claim) if t not in STOP}
        if not c:
            return 0.0
        have = set(tokenize(" ".join(contexts)))
        return len(c & have) / len(c)
