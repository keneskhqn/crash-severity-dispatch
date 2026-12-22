"""Rule-based fact extraction from an English emergency-call transcript."""
import re

from src.schema import CALLER_FIELDS, RED_FLAGS

NEG_WORDS = {
    "not", "no", "nobody", "never", "without", "isn't", "wasn't", "aren't", "weren't",
    "doesn't", "didn't", "don't", "cannot", "can't", "neither", "nor", "none", "isnt", "wasnt",
}
NEG_WINDOW = 4  # look this many words back, inside the same clause

NUMBERS = {
    "a": 1, "an": 1, "one": 1, "another": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
}

VEHICLE_NOUN = (
    r"(?:cars?|vans?|vehicles?|lorr(?:y|ies)|trucks?|hgvs?|buses|bus|coach(?:es)?|minibus(?:es)?|"
    r"motorbikes?|motorcycles?|mopeds?|scooters?|bikes?|bicycles?|cyclists?|taxis?|tractors?|jeeps?|suvs?|pickups?)"
)
VEHICLE_NOUN = VEHICLE_NOUN.replace("|bus|", "|bus(?! stop| lane| station)|")

# field -> (yes pattern)
FIELD_PATTERNS = {
    "has_motorcycle": r"\b(motor ?bikes?|motorcycles?|mopeds?|scooters?|bikers?|motor cycles?)\b",
    "has_bicycle": r"\b(bicycles?|push ?bikes?|pedal ?bikes?|cyclists?|cycling)\b",
    "has_hgv": r"\b(lorr(?:y|ies)|trucks?|hgvs?|articulated|artics?|tankers?)\b",
    "has_bus": r"\b(buses|bus(?! stop| lane| station)|coach(?:es)?|minibus(?:es)?)\b",
    "pedestrian_involved": (
        r"\b(pedestrians?|on foot|someone walking|man walking|woman walking|knocked down|"
        r"hit a (?:man|woman|child|boy|girl|person|lady|kid)|ran over|run over)\b"
    ),
}

# flag -> list of (pattern, check_negation)
FLAG_PATTERNS = {
    "unconscious": [
        (r"\b(unconscious|unresponsive|passed out|blacked out|knocked out|collapsed)\b", True),
        (r"\b(?:not|isn't|aren't|won't|isnt)\s+(?:\w+\s+)?(?:responding|waking|wake|answering)\b", False),
        (r"\bwon't wake up\b", False),
    ],
    "not_breathing": [
        (r"\b(?:not|isn't|aren't|isnt|no longer|stopped|barely|can't|cannot)\s+(?:\w+\s+)?(?:breathing|breathe)\b", False),
        (r"\bstopped breathing\b", False),
        (r"\bno breathing\b", False),
    ],
    "not_moving": [
        (r"\b(?:not|isn't|aren't|isnt|no longer|won't|can't|cannot)\s+(?:\w+\s+){0,2}(?:moving|move)\b", False),
        (r"\b(lying still|motionless|lies still)\b", True),
    ],
    "bleeding": [
        (r"\b(bleeding|lots of blood|a lot of blood|covered in blood|blood everywhere|heavy bleeding)\b", True),
    ],
    "trapped": [
        (r"\b(trapped|stuck inside|stuck in the|pinned|pinned in|can't get out|cannot get out|"
         r"can't be freed|crushed)\b", True),
    ],
    "fire": [
        (r"(?<!\b(?:the ))\b(on fire|burning|flames|smoke|smoking|caught fire)\b", True),
        (r"\bfire\b(?!\s*(?:brigade|service|engine|department|crew|truck))", True),
    ],
}


def _clean(text):
    t = text.lower().replace("\u2019", "'").replace("`", "'")
    return re.sub(r"\s+", " ", t).strip()


def _negated(text, start):
    """True if a negation word is within NEG_WINDOW words before `start` (same clause)."""
    before = text[:start]
    clause = re.split(r"[.;,!?]| but | and then ", before)[-1]
    words = clause.split()[-NEG_WINDOW:]
    return any(w.strip("'\"") in NEG_WORDS for w in words)


def _count_vehicles(t):
    """Return "1" / "2" / "3+" or None if no vehicle is mentioned."""
    if re.search(r"\b(three or more|more than two|several|multiple|many)\b", t):
        return "3+"
    if re.search(r"\b(single|one|1)[- ](vehicle|car) (crash|collision|accident)\b", t):
        return "1"
    total = 0
    pat = re.compile(
        r"\b(a|an|one|another|two|three|four|five|six|\d+)\s+(?:[a-z\-]+\s+){0,2}?(" + VEHICLE_NOUN + r")\b"
    )
    for m in pat.finditer(t):
        if _negated(t, m.start()):
            continue
        q = m.group(1)
        n = int(q) if q.isdigit() else NUMBERS.get(q, 1)
        total += n
    if total == 0:  # "the car hit a tree", "car and motorbike": count distinct vehicle words
        kinds = set()
        for m in re.finditer(r"\b(" + VEHICLE_NOUN + r")\b", t):
            if not _negated(t, m.start()):
                kinds.add(m.group(1).rstrip("s").replace("lorrie", "lorry"))
        total = len(kinds)
    if total == 0:
        return None
    return "1" if total == 1 else "2" if total == 2 else "3+"


def extract_facts(transcript: str) -> dict:
    t = _clean(transcript or "")
    facts, flags, evidence = {}, [], {}

    # vehicle-type fields
    for field, pat in FIELD_PATTERNS.items():
        for m in re.finditer(pat, t):
            if _negated(t, m.start()):
                facts.setdefault(field, "no")
                evidence.setdefault(field, t[max(0, m.start() - 12): m.end()])
            else:
                facts[field] = "yes"
                evidence[field] = m.group(0)
                break

    # "just two cars" / "only cars" / "no one else involved": nothing else was involved
    m = re.search(r"\b(just|only)\s+(?:\w+\s+)?(?:cars?|vans?|vehicles?)\b|\bno ?one else (?:involved|hurt)\b|\bnobody else involved\b", t)
    if m:
        for field in ("has_motorcycle", "has_bicycle", "has_hgv", "has_bus", "pedestrian_involved"):
            if field not in facts:
                facts[field] = "no"
                evidence[field] = m.group(0)

    n = _count_vehicles(t)
    if n:
        facts["n_vehicles"] = n

    # red flags (recall matters most)
    for flag, patterns in FLAG_PATTERNS.items():
        for pat, check_neg in patterns:
            hit = False
            for m in re.finditer(pat, t):
                if check_neg and _negated(t, m.start()):
                    continue
                flags.append(flag)
                evidence[flag] = m.group(0)
                hit = True
                break
            if hit:
                break

    # keep only allowed values
    facts = {k: v for k, v in facts.items() if k in CALLER_FIELDS and v in CALLER_FIELDS[k]}
    flags = [f for f in RED_FLAGS if f in flags]
    return {"caller_facts": facts, "red_flags": flags, "evidence": evidence}
