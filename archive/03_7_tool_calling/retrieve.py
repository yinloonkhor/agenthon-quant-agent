"""Pick the skill and helper groups for a task by BM25 over their texts (offline, a few milliseconds).

In twelve runs of version 02 the model loaded nothing; with a load reminder it loaded something but often the wrong
skill (backtesting for a variance swap and for an FX carry task). On the eight validation units BM25 put a correct
helper group first in 7 and within the top two in 8, and the right skill first in 5 (the misses were close calls).
So helper groups are preloaded; a skill is preloaded only when it clearly wins, and otherwise the two best are named.
"""
from __future__ import annotations

import math
import re
from collections import Counter

WORD = re.compile(r"[a-z][a-z0-9]+")
STOP = set("the a an and or of to in for on with by is are be as at from that this it its each use using your you "
           "not no all any must should will can into per than then when which".split())
SKILL_CLEAR = 1.5  # a skill is preloaded only when its score is at least this multiple of the next one
HELPER_CLOSE = 0.8  # a second helper group is preloaded when its score is at least this share of the first
GENERIC_GROUPS = {"data"}  # matches almost every task (file reading, cleaning): never picked by search


def tokens(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 2]


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.names = list(docs)
        self.toks = [tokens(docs[n]) for n in self.names]
        self.tf = [Counter(t) for t in self.toks]
        self.avg = (sum(map(len, self.toks)) / len(self.toks)) if self.toks else 1.0
        df = Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def ranked(self, query: str) -> list[tuple[float, str]]:
        q = set(tokens(query))
        out = []
        for name, tf, toks in zip(self.names, self.tf, self.toks):
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avg)
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
            out.append((s, name))
        return sorted(out, reverse=True)


def pick(instruction: str, skills: dict[str, str], groups: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """(skills to preload, helper groups to preload, skills to name as candidates). skills and groups map a name to
    its searchable text (card plus full text)."""
    load_skills: list[str] = []
    candidates: list[str] = []
    if skills:
        ranked = BM25(skills).ranked(instruction)
        top, nxt = ranked[0], (ranked[1] if len(ranked) > 1 else (0.0, ""))
        if top[0] > 0 and top[0] >= SKILL_CLEAR * nxt[0]:
            load_skills = [top[1]]
        elif top[0] > 0:
            candidates = [top[1], nxt[1]]
    load_groups: list[str] = []
    usable = {g: t for g, t in groups.items() if g not in GENERIC_GROUPS}
    if usable:
        ranked = BM25(usable).ranked(instruction)
        if ranked[0][0] > 0:
            load_groups = [ranked[0][1]]
            if len(ranked) > 1 and ranked[1][0] >= HELPER_CLOSE * ranked[0][0]:
                load_groups.append(ranked[1][1])
    return load_skills, load_groups, candidates
