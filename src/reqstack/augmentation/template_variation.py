"""Template-based user-story variation (Fig. 2, step 3.3).

Parses a Connextra-style story ("As a <role>, I want <goal> so that <benefit>") and
re-renders it with alternative templates, role synonyms and request verbs. The goal
clause, which carries the requirement semantics, is kept intact, so intent and label
are preserved by construction. Non-story requirements receive light lexical edits.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

from reqstack.augmentation.base import Augmenter
from reqstack.data.preprocessing import parse_user_story

STORY_TEMPLATES = [
    "As a {role}, I want {goal} so that {benefit}.",
    "As a {role}, I need {goal} so that {benefit}.",
    "As a {role}, I would like {goal} so that {benefit}.",
    "As a {role}, I want {goal} in order that {benefit}.",
    "As a {role}, I expect {goal}, so that {benefit}.",
    "As a {role}, I want {goal}.",
    "As a {role}, I need {goal}.",
    "In order that {benefit}, as a {role} I want {goal}.",
]

ROLE_SYNONYMS: Dict[str, List[str]] = {
    "user": ["end user", "system user", "registered user"],
    "customer": ["client", "buyer", "shopper"],
    "administrator": ["admin", "system administrator", "site administrator"],
    "admin": ["administrator", "system administrator"],
    "manager": ["project manager", "team lead", "supervisor"],
    "developer": ["software developer", "engineer", "programmer"],
    "student": ["learner", "pupil"],
    "teacher": ["instructor", "lecturer"],
    "doctor": ["physician", "clinician"],
    "visitor": ["guest", "site visitor"],
    "tester": ["qa engineer", "quality analyst"],
}

# Conservative, meaning-preserving substitutions for non-story requirements.
LEXICAL_SWAPS: Dict[str, List[str]] = {
    "shall": ["must", "should"],
    "must": ["shall", "should"],
    "should": ["shall", "must"],
    "the system": ["the application", "the software"],
    "the application": ["the system", "the software"],
    "able to": ["capable of being able to"],
    "users": ["end users"],
}


class TemplateVariator(Augmenter):
    name = "template_variation"

    def __init__(self, seed: int = 42, default_benefit: str = "the product meets stakeholder needs") -> None:
        self.rng = random.Random(seed)
        self.default_benefit = default_benefit

    def _role_variants(self, role: str) -> List[str]:
        r = role.lower().strip()
        out = [r]
        for key, syns in ROLE_SYNONYMS.items():
            if r == key or r.endswith(" " + key):
                out.extend(r[: len(r) - len(key)] + s for s in syns)
        return out

    @staticmethod
    def _article(role: str) -> str:
        return "an" if role[:1].lower() in "aeiou" else "a"

    def _render(self, tpl: str, role: str, goal: str, benefit: Optional[str]) -> str:
        if "{benefit}" in tpl and not benefit:
            benefit = self.default_benefit
        txt = tpl.format(role=role, goal=goal, benefit=benefit or "")
        txt = txt.replace("As a " + role, f"As {self._article(role)} {role}")
        txt = txt.replace("as a " + role, f"as {self._article(role)} {role}")
        return txt[0].upper() + txt[1:]

    def _story_variants(self, parsed: dict, n: int, original: str) -> List[str]:
        # The goal clause carries the requirement semantics and is reused verbatim.
        goal_options = [parsed["goal"]]
        cands = set()
        roles = self._role_variants(parsed["role"])
        for _ in range(n * 8):
            tpl = self.rng.choice(STORY_TEMPLATES)
            if not parsed.get("benefit") and "{benefit}" in tpl and self.rng.random() < 0.7:
                continue
            c = self._render(tpl, self.rng.choice(roles), self.rng.choice(goal_options), parsed.get("benefit"))
            if c.lower().strip(" .") != original.lower().strip(" ."):
                cands.add(c)
            if len(cands) >= n:
                break
        return list(cands)[:n]

    def _lexical_variants(self, text: str, n: int) -> List[str]:
        cands = set()
        low = text.lower()
        for src, alts in LEXICAL_SWAPS.items():
            if src in low:
                for alt in alts:
                    cands.add(low.replace(src, alt, 1))
        cands.discard(low)
        out = list(cands)
        self.rng.shuffle(out)
        return out[:n]

    def generate(self, texts: Sequence[str], n: int = 2) -> List[List[str]]:
        out = []
        for t in texts:
            parsed = parse_user_story(t)
            out.append(self._story_variants(parsed, n, t) if parsed else self._lexical_variants(t, n))
        return out
