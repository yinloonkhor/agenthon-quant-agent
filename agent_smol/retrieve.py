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
# 4_16: words of task boilerplate (files, columns, output, dates) that appear in most instructions whatever the
# domain; they matched by chance and decided close calls (realized volatility went to backtesting on "trading",
# "dates", "calendar"). They are dropped from the task text only; domain words (risk, volatility, price) are kept.
GENERIC_WORDS = set("""across annualized app appear before benchmark both calendar column columns compute corpora csv
daily data date dates day file files first float given index input int json last log max mean missing never number
numpy observations one only order output over parameters positive python report results rows same scipy standard
step sum summary task these time total training uses value values where zero""".split())
SKILL_CLEAR = 1.5  # a skill is preloaded only when its score is at least this multiple of the next one
SKILL_LEAD = 1.2  # 4_16: between this and SKILL_CLEAR the leading family loads too and the runner-up is named,
BOTH_CLOSE = 1.0  # 4_16: load both of two close families (0 names them instead)
LEAD_MIN = 5.0  # a family loads only with at least this score (a word or two matched by chance)
HELPER_CLOSE = 0.8  # a second helper group is preloaded when its score is at least this share of the first
# 4_16: the helper groups each skill's guidance names (its main group first)
SKILL_GROUPS = {"derivatives-pricing": ["options"], "volatility-surfaces": ["options"],
                "fixed-income": ["fixed_income", "fx"], "interest-rate-models": ["fixed_income", "processes"],
                "curve-construction": ["fixed_income"], "risk-measurement": ["risk", "garch"],
                "credit-and-loss-models": ["risk"], "multivariate-risk-and-portfolios": ["risk", "regression"],
                "backtesting": ["performance", "data", "garch"], "event-studies-and-tests": ["regression"],
                "sec-filings": ["sec", "data"]}
MAX_GROUPS = 4
RUNNER_UP_TRIGGERS = {"backtesting": {"strategy", "backtest", "signal", "signals", "positions", "rebalance"},
                      "derivatives-pricing": {"option", "options", "strike", "greeks", "barrier"}}
GENERIC_GROUPS = {"data"}  # matches almost every task (file reading, cleaning): never picked by search
# 4_16: specialised skills and the family skill they extend
CHILDREN = {"volatility-surfaces": "derivatives-pricing", "interest-rate-models": "fixed-income",
            "curve-construction": "fixed-income", "credit-and-loss-models": "risk-measurement",
            "multivariate-risk-and-portfolios": "risk-measurement", "event-studies-and-tests": "backtesting"}
CHILD_OVER_PARENT = 0.85  # a child is loaded with its family when it scores at least this share of the family skill
CHILD_CARD_FULL = 0.7  # ... or when its card beats the family's and its text is at least this share
CHILD_CARD_MIN = 0.6  # a child whose text beats its family's still needs this share of its card score
CHILD_CLEAR = 1.2  # with no clear family, a child loads (with its family) when it beats every other family by this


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
        q = set(tokens(query)) - GENERIC_WORDS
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
    # 4_16: specialised skills are children of a family skill. The family is chosen exactly as before, by BM25 over
    # the family skills alone (so a close cousin cannot block a clear pick); then a child whose text matches the task
    # better than its family's is loaded too (with 11 skills in one index, 29 of 86 units lost their skill).
    parents = {n: t for n, t in skills.items() if n not in CHILDREN}
    if parents:
        ranked = BM25(parents).ranked(instruction)
        top, nxt = ranked[0], (ranked[1] if len(ranked) > 1 else (0.0, ""))
        full = dict((n, sc) for sc, n in BM25(skills).ranked(instruction))
        # the card is the first line of a skill's text: a curated list of its topics, a steadier signal than the body
        cards = {n: t.split("\n", 1)[0] for n, t in skills.items()}
        on_card = dict((n, sc) for sc, n in BM25(cards).ranked(instruction))

        def family_of(parent: str) -> list[str]:
            # 4_16: on full text alone a child's score was noisy (realized volatility matched credit on "rows", "grid");
            # a child loads when its text beats its family's, or comes close on both its text and its card
            kids = [c for c, p in CHILDREN.items() if p == parent and c in skills]
            best = max(kids, key=lambda c: full[c]) if kids else None
            if best and ((full[best] >= full[parent] and on_card[best] >= CHILD_CARD_MIN * on_card[parent])
                         or (full[best] >= CHILD_OVER_PARENT * full[parent]
                             and on_card[best] >= CHILD_OVER_PARENT * on_card[parent])
                         or (full[best] >= CHILD_CARD_FULL * full[parent] and on_card[best] >= on_card[parent])):
                return [parent, best]
            return [parent]

        if top[0] < LEAD_MIN and top[0] >= SKILL_CLEAR * nxt[0]:
            candidates = [top[1], nxt[1]]  # a "clear" win on a few chance words
        elif top[0] > 0 and top[0] >= SKILL_CLEAR * nxt[0]:
            load_skills = family_of(top[1])
        elif top[0] > 0:
            # the families are close, but a specialised skill may still clearly fit the task (Hull-White, caps and
            # floors): load it with its family when it beats every skill outside its family by CHILD_CLEAR
            best_score, best = max((sc, n) for n, sc in full.items())
            rival = 0.0
            if best in CHILDREN:
                family = {best, CHILDREN[best]} | {c for c, p in CHILDREN.items() if p == CHILDREN[best]}
                rival = max((sc for n, sc in full.items() if n not in family), default=0.0)
            if best in CHILDREN and best_score >= CHILD_CLEAR * rival:
                load_skills = [CHILDREN[best], best]
                candidates = [p for p in (top[1], nxt[1]) if p != CHILDREN[best]][:1]  # the other close family
            elif top[0] >= SKILL_LEAD * nxt[0] and top[0] >= LEAD_MIN:
                # 4_16: on all 86 units, 32 loaded no skill at SKILL_CLEAR; a leading family was the right one in
                # most of them, so it loads and the runner-up is still named in case the lead was wrong
                load_skills, candidates = family_of(top[1]), [nxt[1]]
                # 5_1: a runner-up whose core activity the task names loads too (a CTA capital task builds strategy
                # returns, so it needs backtesting's lag rule even when the VaR text leads)
                if RUNNER_UP_TRIGGERS.get(nxt[1]) and RUNNER_UP_TRIGGERS[nxt[1]] & set(tokens(instruction)):
                    load_skills, candidates = load_skills + [nxt[1]], []
            elif BOTH_CLOSE and nxt[0] >= LEAD_MIN:
                # two close families: most such tasks span both (a barrier option and its GARCH VaR, Kelly sizing
                # under a VaR limit), so both load, the leader with its specialist
                load_skills = family_of(top[1]) + [nxt[1]]
            else:
                candidates = [top[1], nxt[1]]
        # 4_16: a specialist that leads on both its text and its card loads even when its family lost (a CDS hazard
        # curve reads like fixed income, but the credit skill is the one that fits)
        lead_full, lead_card = max(full, key=full.get), max(on_card, key=on_card.get)
        if lead_full == lead_card and lead_full in CHILDREN and lead_full not in load_skills and full[lead_full] > 0:
            load_skills.append(lead_full)
            candidates = [c for c in candidates if c != lead_full]
    load_groups: list[str] = []
    usable = {g: t for g, t in groups.items() if g not in GENERIC_GROUPS}
    second: list[str] = []
    if usable:
        ranked = BM25(usable).ranked(instruction)
        if ranked[0][0] > 0:
            load_groups = [ranked[0][1]]
            if len(ranked) > 1 and ranked[1][0] >= HELPER_CLOSE * ranked[0][0]:
                second = [ranked[1][1]]
    # 4_16: a loaded skill brings the helper groups its text relies on (the audit found the CTA unit with the risk
    # skill but not helpers.garch, cleaning tasks without helpers.data): each skill's
    # main group, the search's first, a named runner-up skill's main group (a structured note whose risk text won
    # still gets the option helpers), the skills' second groups, then the search's second, up to MAX_GROUPS
    if groups:
        main = lambda names: [SKILL_GROUPS[n][0] for n in names if SKILL_GROUPS.get(n)]  # noqa: E731
        order = main(load_skills) + load_groups + (main(candidates) if load_skills else [])
        order += [g for s in load_skills for g in SKILL_GROUPS.get(s, [])[1:]] + second
        load_groups = []
        for g in order:
            if g in groups and g not in load_groups and len(load_groups) < MAX_GROUPS:
                load_groups.append(g)
    return load_skills, load_groups, candidates
