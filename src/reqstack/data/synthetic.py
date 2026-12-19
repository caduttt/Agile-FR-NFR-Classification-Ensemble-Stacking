"""Synthetic agile user-story generator.

This is NOT the paper's dataset. It exists so that every script, notebook and test can
run end-to-end without the real corpus (e.g. in CI). It reproduces the class imbalance
of Table 1 and includes deliberately overlapping vocabulary between CM/PO and MN/RL so
that the stacking ensemble has something non-trivial to resolve.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

import pandas as pd

from reqstack.data.labels import LABELS, PAPER_DISTRIBUTION

ROLES = [
    "customer", "administrator", "student", "teacher", "doctor", "nurse", "patient", "manager",
    "developer", "tester", "visitor", "registered user", "shop owner", "librarian", "driver",
    "data analyst", "support agent", "accountant", "product owner", "guest",
]

FR_GOALS = [
    "create a new {obj}", "edit my {obj}", "delete an existing {obj}", "search for a {obj} by name",
    "export the {obj} list to csv", "upload a {obj}", "view the details of a {obj}",
    "receive an email when a {obj} is approved", "assign a {obj} to a colleague", "filter {obj}s by date",
    "print a {obj} summary", "share a {obj} with my team", "archive an old {obj}", "comment on a {obj}",
    "reset my password via email", "book an appointment for a {obj}", "add a {obj} to my cart",
]
OBJECTS = ["order", "invoice", "report", "course", "appointment", "ticket", "profile", "document", "project",
           "product", "booking", "record", "message", "task", "playlist", "event"]
BENEFITS = ["i can finish my work", "i save time", "i stay informed", "my records are complete",
            "the team can collaborate", "i can track progress", "nothing gets lost"]

NFR_GOALS: Dict[str, List[str]] = {
    "SE": ["my personal data to be encrypted at rest", "only authorised staff to access the {obj} records",
           "the system to lock my account after five failed login attempts", "two-factor authentication on sign in",
           "all {obj} actions to be logged for audit", "passwords to be stored as salted hashes",
           "sessions to expire after fifteen minutes of inactivity", "role based access control for every {obj}"],
    "PE": ["the {obj} page to load in under two seconds", "search results returned within one second",
           "the system to handle 1000 concurrent users without slowing down", "reports generated in less than five seconds",
           "low memory usage on the {obj} screen", "fast response time when saving a {obj}",
           "the dashboard to refresh quickly with large data volumes"],
    "US": ["the {obj} form to be easy to understand for first time users", "clear error messages when input is wrong",
           "an intuitive navigation menu", "the interface to be consistent on every screen",
           "the app to be accessible to users with visual impairments", "helpful tooltips on each {obj} field",
           "to learn the system in less than ten minutes"],
    "RL": ["the system to be available 99.9 percent of the time", "no {obj} data lost if the server crashes",
           "the service to recover automatically after a failure", "the system to keep running when one node goes down",
           "automatic backups of every {obj} each night", "the system to tolerate network interruptions",
           "the application to operate without errors for long periods"],
    "CM": ["the system to integrate with our existing erp", "the {obj} module to exchange data with third party apis",
           "the app to work alongside other installed software", "{obj} export compatible with microsoft excel",
           "the platform to support the legacy {obj} database", "the system to share data with the hospital information system",
           "the app to support different devices and browsers"],
    "PO": ["the app to run on android and ios", "the system to be installable on windows linux and mac",
           "to move the {obj} service to another cloud provider easily", "the application to be deployed in docker containers",
           "the system to run on different operating systems", "the client to be adaptable to new hardware platforms",
           "the app to support different devices and screen sizes"],
    "MN": ["the code to be modular so that {obj} features can be changed easily", "each {obj} component to be unit tested",
           "the system to be easy to maintain and update", "clear documentation of every {obj} api",
           "to fix defects quickly without affecting other modules", "logging that helps diagnose {obj} errors",
           "the system to keep running reliably after updates are applied"],
}

TEMPLATES = [
    "As a {role}, I want {goal} so that {benefit}.",
    "As a {role}, I want {goal}.",
    "As a {role}, I need {goal} so that {benefit}.",
    "As an {role}, I would like {goal}.",
]
NFR_BENEFITS = {
    "SE": ["my information stays private", "attackers cannot misuse the system"],
    "PE": ["i do not have to wait", "the system stays responsive"],
    "US": ["i can use it without training", "i make fewer mistakes"],
    "RL": ["my work is never interrupted", "the service is always there when i need it"],
    "CM": ["our tools work together", "we avoid duplicate data entry"],
    "PO": ["i can use it anywhere", "we are not locked into one platform"],
    "MN": ["future changes are cheap", "developers can work faster"],
}


def _story(label: str, rng: random.Random, distractor_rate: float = 0.35) -> str:
    """The goal clause determines the label; with probability ``distractor_rate`` the
    benefit clause is borrowed from a *different* class to create misleading cues."""
    role = rng.choice(ROLES)
    obj = rng.choice(OBJECTS)
    other = [k for k in NFR_BENEFITS if k != label]
    if label == "FR":
        goal = rng.choice(FR_GOALS).format(obj=obj)
        benefit = rng.choice(NFR_BENEFITS[rng.choice(other)]) if rng.random() < distractor_rate else rng.choice(BENEFITS)
        goal = goal if goal.startswith("to ") else "to " + goal
    else:
        goal = rng.choice(NFR_GOALS[label]).format(obj=obj)
        r = rng.random()
        if r < distractor_rate / 2:
            benefit = rng.choice(NFR_BENEFITS[rng.choice(other)])
        elif r < distractor_rate:
            benefit = rng.choice(BENEFITS)
        else:
            benefit = rng.choice(NFR_BENEFITS[label])
    tpl = rng.choice(TEMPLATES)
    article_fix = tpl.replace("As an {role}", "As a {role}") if role[0] not in "aeiou" else tpl
    return article_fix.format(role=role, goal=goal, benefit=benefit)


def generate_synthetic_dataset(
    n_total: int = 2000,
    seed: int = 42,
    distribution: Optional[Dict[str, int]] = None,
    label_noise: float = 0.03,
    distractor_rate: float = 0.35,
) -> pd.DataFrame:
    """Generate ``n_total`` stories with the Table-1 class proportions."""
    rng = random.Random(seed)
    dist = distribution or PAPER_DISTRIBUTION
    total = sum(dist.values())
    counts = {lab: max(8, round(n_total * dist[lab] / total)) for lab in LABELS}
    rows, seen = [], set()
    for lab, n in counts.items():
        tries = 0
        made = 0
        while made < n and tries < n * 50:
            tries += 1
            s = _story(lab, rng, distractor_rate)
            if s in seen:
                continue
            seen.add(s)
            y = lab
            if rng.random() < label_noise:
                y = rng.choice(LABELS)
            rows.append({"text": s, "label": y})
            made += 1
    rng.shuffle(rows)
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover
    df = generate_synthetic_dataset(1000)
    print(df.label.value_counts())
    print(df.head(10).to_string())
