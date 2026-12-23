"""Rule-based fact extraction from an English emergency-call transcript.

    extract_facts("A motorbike hit a car, the rider isn't moving")
    -> {"caller_facts": {"n_vehicles": "2", "has_motorcycle": "yes"}, "red_flags": ["not_moving"],
        "evidence": {"has_motorcycle": "motorbike", ...}}

Only what the caller said is returned: a fact that was not mentioned is left out (the model gets "unknown").
Unclear wording about the people hurt leans towards a red flag: a false alarm is safer than a missed one.
"""
import re

from src.schema import ALL_CALLER_FIELDS, RED_FLAGS

NEG_WORDS = {
    "not", "no", "nobody", "nobody's", "never", "without", "isn't", "wasn't", "aren't", "weren't",
    "doesn't", "didn't", "don't", "cannot", "can't", "neither", "nor", "none", "isnt", "wasnt",
}
NEG_WINDOW = 4  # look this many words back, inside the same clause
# "no fire the driver is trapped": a new subject ends the negation, unless it is "I don't think he's trapped"
SUBJECTS = {"he", "she", "they", "the", "my", "someone", "somebody", "driver", "passenger", "rider"}
OPINIONS = {"think", "believe", "look", "looks", "seem", "seems"}

NUMBERS = {
    "a": 1, "an": 1, "one": 1, "another": 1, "two": 2, "both": 2, "couple of": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
NUMBER = r"(?:a|an|one|another|two|both|couple of|three|four|five|six|seven|eight|nine|ten|\d+)"

VEHICLE_NOUN = (
    r"(?:cars?(?! (?:park|door|seat|horn|alarm|key))|vans?|vehicles?|lorr(?:y|ies)|"
    r"pick-?ups?(?: trucks?)?|(?<!fire )(?<!tow )(?<!recovery )trucks?|hgvs?|buses|bus(?! (?:stop|lane|station|shelter))|coach(?:es)?|minibus(?:es)?|"
    r"motorbikes?|motorcycles?|motorcyclists?|mopeds?|scooters?|bikes?|bicycles?|cyclists?|bikers?|"
    r"taxis?|tractors?|jeeps?|suvs?)"
)
# different words for the same kind of vehicle: "a motorbike ... the bike" is one vehicle
KINDS = [("van", r"van|pick-?up"), ("bike", r"bik|cycl|moped|scooter"), ("car", r"car|taxi|jeep|suv"), ("lorry", r"lorr|truck|hgv"),
         ("bus", r"bus|coach"), ("tractor", r"tractor")]

PERSON = (
    r"(?:pedestrian|man|woman|lady|gentleman|guy|bloke|lad|boy|girl|child|kid|toddler|baby|teenager|student|pensioner|"
    r"person|someone|somebody|friend|mate|wife|husband|son|daughter|mum|dad|mother|father|brother|sister|"
    r"grandmother|grandfather|grandma|grandad|granddad|nan|jogger|runner|walker|people|children|kids)"
)
HIT = r"(?:hit|struck|knocked (?:down|over)|run over|ran over|mowed down|clipped|bumped)"
ANIMAL = r"\b(?:deer|dog|cat|horse|cow|sheep|fox|badger|animal)s?\b"
ON_BIKE = r"(?! on (?:a|an|his|her|their) (?:\w+ )?(?:bike|bicycle|motorbike|motorcycle|moped|scooter))"

# field -> "yes" pattern
FIELD_PATTERNS = {
    "has_motorcycle": (
        r"\b(motor ?bikes?|motorcycles?|motorcyclists?|mopeds?|(?<!e-)(?<!electric )(?<!mobility )scooters?|"
        r"bikers?|motor cycles?)\b"
    ),
    "has_bicycle": r"\b(bicycles?|push ?bikes?|pedal ?bikes?|e-?bikes?|electric bikes?|cyclists?|cycling)\b",
    "has_hgv": (
        r"\b(lorr(?:y|ies)|(?<!pickup )(?<!pick-up )(?<!fire )(?<!tow )(?<!recovery )trucks?|hgvs?|articulated|"
        r"artics?|tankers?|heavy goods)\b"
    ),
    "has_bus": r"\b(buses|bus(?! (?:stop|lane|station|shelter))|coach(?:es)?|minibus(?:es)?|double[- ]decker)\b",
    "pedestrian_involved": (
        r"\b(pedestrians?(?! crossing)|on foot|(?:someone|man|woman|boy|girl|child|was|were) walking|"
        r"jogger|pushchair|pram|(?:was|were|just) crossing|crossing the (?:road|street)|"
        r"(?:stepped|walked|ran) (?:out )?(?:into|in front)|"
        # "a car hit a little boy"; "a car hit a man on a scooter" and "hit a man's car" are not pedestrians
        rf"{HIT} (?:a|an|the|my|this|some|two|another) (?:[a-z]+ ){{0,2}}?{PERSON}\b(?!'s \w*\s?(?:car|van))" + ON_BIKE + r")\b"
    ),
}
# "he's been hit by a car", "a car hit him": a pedestrian only if no cyclist or motorcyclist was mentioned
HIT_BY_VEHICLE = (
    rf"\b(?:{PERSON}|he|she|they)(?:'s|'ve| has| have| was| were| is| got| just| been)*(?: [a-z]+)? {HIT} by (?:a|an|the|this) (?:[a-z]+ )?{VEHICLE_NOUN}\b"
    rf"|\b{VEHICLE_NOUN}(?: has| have|'s| just)* {HIT} (?:him|her|them)\b"
    r"|\brun over\b|\bknocked (?:(?:a|an|the|some) (?:\w+ )?" + PERSON + r" )?(?:down|over)\b(?! (?:a|the) (?:wall|sign|lamp|post|fence|tree|bollard))"
)

# How callers say that somebody is not doing something: "isn't really moving", "I don't think he's breathing"
NOT = (r"(?:not|isn't|isnt|aren't|wasn't|weren't|doesn't|don't|didn't|won't|can't|cannot|couldn't|never|no longer|"
       r"nobody|nobody's|no one|no one's|neither|stopped|barely|hardly)")
FILL = (r"(?: (?:really|even|actually|properly|able to|of|seem|seems|seeming|look|looks|looking|appear|appearing|like|to|be|"
        r"think|believe|sure|tell|know|see|if|whether|that|is|are|was|he|he's|she|she's|they|they're|him|her|them|"
        r"the|driver|driver's|rider|rider's|man|man's|woman|woman's|anyone|anyone's|anybody|anybody's))*")
SOMEBODY = (r"(?:he|she|they|him|her|them|someone|somebody|one|person|man|woman|lady|child|boy|girl|kid|driver|passenger|"
            r"rider|cyclist|biker|motorcyclist|pedestrian|people)")

# flag -> list of (pattern, check_negation)
FLAG_PATTERNS = {
    "unconscious": [
        (r"\b(unconscious|unresponsive|passed out|blacked out|knocked out|collapsed|out cold|fainted|"
         r"lost consciousness|no response)\b", True),
        (rf"\b{NOT}{FILL} (?:conscious|responding|respond|responsive|waking|wake|answering)\b", False),
    ],
    "not_breathing": [
        (rf"\b{NOT}{FILL} (?:breathing|breathe)\b", False),
        (r"\bno (?:breathing|pulse)\b", False),
        (r"\b(?:struggling|fighting|gasping) (?:to breathe|for breath|for air)\b", True),
        (r"\b(?:trouble|difficulty|problems) breathing\b", True),
        (r"\b(?:cpr|chest compressions)\b", True),
    ],
    "not_moving": [
        (rf"\b{NOT}{FILL} (?:moving|move)\b", False),
        (r"\b(lying still|just lying there|motionless|lies still|lifeless)\b", True),
        (rf"\b{SOMEBODY}(?:'s|'re| is| are| was| looks?| might be| may be| could be| has| have)*(?: \w+)? (?:dead|died|killed)\b", True),
        (r"\b(?:one|two|three|four|five|several|\d+) (?:people )?(?:are |were )?(?:dead|killed)\b", True),
    ],
    "bleeding": [
        (r"\bbleeding\b", True),
        (r"\bblood\b(?! (?:pressure|sugar|test))", True),
    ],
    "trapped": [
        (r"\b(trapped|pinned|wedged|can't be freed|crushed)\b", True),
        (r"\bstuck (?:inside|under|underneath|between|behind the wheel|in (?!(?:a |the )?(?:traffic|jam|queue|middle)))", True),
        (r"\b(?:can't|cannot|couldn't) get (?:(?:him|her|them|the \w+) )?out\b", False),
        (r"\b(?:can't|cannot|couldn't) (?:get|open) (?:the|his|her) doors?\b", False),
        (r"\bcut(?:ting)? (?:him|her|them|the \w+) (?:out|free)\b", False),
        (rf"\b(?:{SOMEBODY}|legs?|arms?|foot|caught)(?:'s|'re| is| are| was| got)*(?: \w+)? under(?:neath)? (?:a|an|the) (?:\w+ )?(?:{VEHICLE_NOUN}|wheels?)\b", True),
    ],
    "fire": [
        (r"\b(burning|flames|smoke|smoking|ablaze|exploded|explosion)\b", True),
        (r"\bfire\b(?!\s*(?:brigade|service|engine|department|crew|truck|station|hydrant|extinguisher))", True),
    ],
}
# "the traffic isn't moving" says nothing about the people hurt
NOT_A_PERSON = r"\b(?:traffic|queue|lanes?|motorway|we're|we are)(?:'s)?(?: \w+)?$"

INJURED = (r"(?:hurt|injured|bleeding|trapped|unconscious|dead|dying|killed|stuck|pinned|unresponsive|motionless|in pain|"
           r"(?:not|isn't|aren't|won't) (?:moving|breathing|responding|waking))")
OBSTACLE = (r"(?:tree|wall|lamp ?post|lamp|pole|post|fence|hedge|barrier|bollard|sign|house|building|shop|"
            r"bus (?:stop|shelter)|ditch|bridge)")
LEFT_ROAD = (
    r"\b(?:went|gone|come|came|ran|run|skidded|slid|veered|spun|crashed|swerved|been|driven|drove)(?: right| straight)? off (?:the )?(?:road|carriageway|motorway)\b"
    r"|\bleft the (?:road|carriageway)\b"
    r"|\b(?:in|into|down|through) (?:a|an|the) (?:\w+ )?(?:ditch|embankment|bank|field|river|canal|hedge|garden|fence)\b"
    r"|\b(?:mounted|onto) the (?:pavement|kerb|verge)\b"
    # police records: 94-100% of the vehicles that hit a roadside object had left the carriageway
    rf"|\b(?:hit|into|against|struck|round|around) (?:a|an|the|my|our|some) (?:\w+ )?{OBSTACLE}\b"
)
ELDERLY = (
    rf"\b(?:elderly|pensioners?|(?<!year )(?<!years )(?<!year-)old (?:man|woman|lady|gentleman|person|people|couple)|"
    r"grandmother|grandfather|grandma|grandad|granddad|nan)\b"
    r"|\bin (?:his|her|their) (?:late |early |mid )?(?:seventies|eighties|nineties|[789]0s)\b"
    r"|\b(?:[789]\d|(?:seventy|eighty|ninety)(?:[- ]\w+)?)[- ]years?[- ]old\b"
    r"|\b(?:he|she)(?:'s| is)(?: about| around| nearly| over)? (?:[789]\d|seventy|eighty|ninety)\b(?! (?:miles|metres|yards|percent))"
)
UNHURT = r"\b(?:fine|okay|ok|all right|alright|unhurt|uninjured|not (?:hurt|injured))\b"


# "the car behind hit me", "we've been hit by a lorry", "a car hit my car": one vehicle more than was named
OWN_VEHICLE_HIT = (
    r"\b(?:hit|into|bumped|rear[- ]ended)(?: the (?:back|side|front) of)? (?:me|us|(?:my|our|[a-z]+'s) (?:car|van))\b"
    r"|\bwe(?:'ve| have| were|'ve just)(?: just)?(?: been)? hit by\b"
)


def _clean(text):
    t = text.lower().replace("\u2019", "'").replace("`", "'")
    return re.sub(r"\s+", " ", t).strip()


def _clause(text, start):
    """The words before `start` in the same clause."""
    return re.split(r"[.;,!?]| but | and then ", text[:start])[-1]


def _negated(text, start):
    """True if a negation word is within NEG_WINDOW words before `start` (same clause)."""
    words = [w.strip("'\"") for w in _clause(text, start).split()[-NEG_WINDOW:]]
    last = max((i for i, w in enumerate(words) if w in NEG_WORDS), default=None)
    if last is None:
        return False
    after = {w.removesuffix("'s") for w in words[last + 1:]}
    return not (after & SUBJECTS) or bool(after & OPINIONS)


def _kind(noun):
    return next((name for name, pat in KINDS if re.search(pat, noun)), noun)


def _count_vehicles(t):
    """Return "1" / "2" / "3+" or None if no vehicle is mentioned."""
    if re.search(rf"\b(?:(?:three|four|five) or more|more than two|several|multiple|many|loads of|lots of) (?:\w+ )?{VEHICLE_NOUN}\b", t):
        return "3+"
    if re.search(r"\b(single|one|1)[- ](vehicle|car) (crash|collision|accident)\b", t):
        return "1"
    total, kinds, generic = 0, set(), False
    pat = re.compile(rf"\b({NUMBER})[ -](?!of )(?:[a-z\-]+ ){{0,2}}?({VEHICLE_NOUN})\b")
    for m in pat.finditer(t):
        on_it = re.search(r"\b(?:on|off) $", t[:m.start()]) and _kind(m.group(2)) in kinds
        if on_it or _negated(t, m.start()):  # "a cyclist on a bike" is one vehicle
            continue
        q = m.group(1)
        total += int(q) if q.isdigit() else NUMBERS[q]
        kinds.add(_kind(m.group(2)))
        generic |= m.group(2).startswith("vehicle") or NUMBERS.get(q, 2) > 1
    if not generic:  # "the car hit a van", "car and motorbike": kinds of vehicle not counted yet
        for m in re.finditer(rf"\b({VEHICLE_NOUN})\b", t):
            kind = _kind(m.group(1))
            if kind not in kinds and not m.group(1).startswith("vehicle") and not _negated(t, m.start()):
                kinds.add(kind)
                total += 1
        if total == 1 and re.search(OWN_VEHICLE_HIT, t) \
                and not re.search(FIELD_PATTERNS["pedestrian_involved"], t):
            total = 2
    if total == 0:
        return "3+" if re.search(r"\bpile[- ]?up\b", t) else "1" if re.search(r"\b(?:the|a|one) vehicle\b", t) else None
    return "1" if total == 1 else "2" if total == 2 else "3+"


def _optional_facts(t):
    """The optional facts of models v2 -> {field: (value, evidence)}, only what was said clearly."""
    out = {}
    # "two people are hurt", "three injured", "both drivers are bleeding", "only one person is hurt"
    m = re.search(rf"\b({NUMBER}|several|many|loads|lots)(?: of (?:the|them))?(?: (?:people|persons?|men|women|kids|children|drivers|"
                  rf"passengers|riders|casualties|of them))?(?: (?:are|is|have been|has been|got|were|was|all|badly|seriously|slightly))* {INJURED}\b", t)
    if m and m.group(1) not in ("a", "an", "another") and not _negated(t, m.start()):
        n = {"several": 3, "many": 3, "loads": 3, "lots": 3}.get(m.group(1)) or (int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)])
        if n > 1 or re.search(r"\b(?:only|just) one\b|\bone person\b", t):
            out["n_casualties"] = ("3+" if n > 2 else str(n), m.group(0))

    for m in re.finditer(LEFT_ROAD, t):
        if not _negated(t, m.start()) and not re.search(r"\b(?:moved|pushed|pulled|towed|got|walked)\b", _clause(t, m.start())):
            out["left_carriageway"] = ("yes", m.group(0))
            break

    for m in re.finditer(ELDERLY, t):
        if not _negated(t, m.start()) and not re.search(UNHURT, re.split(r"[,;]| but ", t[m.start():])[0]):
            out["elderly_casualty"] = ("yes", m.group(0))
            break

    # In STATS19 this means a car or taxi, so "the driver" counts only if no van, lorry or bus is mentioned
    other = re.search(r"\b(?:vans?|lorr(?:y|ies)|trucks?|hgvs?|bus(?:es)?|coach(?:es)?|minibus|tractors?|pick-?ups?)\b", t)
    who = (rf"(?:car|taxi) driver|{SOMEBODY}(?: \w+)? in(?:side)? (?:the|a|his|her|my|their) (?:car|taxi)"
           + ("" if other else r"|driver|passengers?"))
    for m in re.finditer(rf"\b(?:{who})\b", t):
        rest = re.split(r"[.;!?]| but ", t[m.end():])[0][:60]
        hurt = re.search(rf"\b{INJURED}\b", rest)
        if not hurt or not re.search(r"\bcars?\b|\btaxi", t) or _negated(t, m.start()):
            continue
        between = rest[:hurt.start()]  # "the driver is fine, the cyclist is hurt": somebody else is hurt
        if not re.search(rf"\b(?:not|isn't|aren't|nobody|rider|cyclist|biker|motorcyclist|pedestrian)\b|{UNHURT}", between):
            out["hurt_in_car"] = ("yes", t[m.start():m.end() + hurt.end()])
            break
    return out


def extract_facts(transcript: str) -> dict:
    t = _clean(transcript or "")
    facts, flags, evidence = {}, [], {}

    # vehicle types and pedestrians
    for field, pat in FIELD_PATTERNS.items():
        for m in re.finditer(pat, t):
            if field == "pedestrian_involved" and re.search(ANIMAL, _clause(t, m.start())):
                continue  # "a dog ran into the road"
            if _negated(t, m.start()):
                facts.setdefault(field, "no")
                evidence.setdefault(field, t[max(0, m.start() - 12): m.end()])
            else:
                facts[field] = "yes"
                evidence[field] = m.group(0)
                break
    if "pedestrian_involved" not in facts and "yes" not in (facts.get("has_bicycle"), facts.get("has_motorcycle")):
        m = re.search(HIT_BY_VEHICLE, t)
        if m and not _negated(t, m.start()) and not re.search(rf"\bbikes?\b|\b{OBSTACLE}\b[^.]*\bknocked (?:down|over)", t):
            facts["pedestrian_involved"], evidence["pedestrian_involved"] = "yes", m.group(0)

    # "just two cars" / "only one car" / "no one else involved": nothing else was involved
    m = re.search(rf"\b(just|only)\s+(?:{NUMBER}\s+)?(?:cars?|vans?|vehicles?)\b|\b(?:no ?one|nobody|nothing) else (?:is |was )?involved\b", t)
    if m:
        for field in ("has_motorcycle", "has_bicycle", "has_hgv", "has_bus", "pedestrian_involved"):
            if field not in facts:
                facts[field] = "no"
                evidence[field] = m.group(0)

    n = _count_vehicles(t)
    if n:
        facts["n_vehicles"] = n

    for field, (value, said) in _optional_facts(t).items():
        facts[field], evidence[field] = value, said

    # red flags (recall matters most)
    for flag, patterns in FLAG_PATTERNS.items():
        for pat, check_neg in patterns:
            m = next((m for m in re.finditer(pat, t)
                      if not (check_neg and _negated(t, m.start()))
                      and not (flag == "not_moving" and re.search(NOT_A_PERSON, _clause(t, m.start()).strip()))), None)
            if m:
                flags.append(flag)
                evidence[flag] = m.group(0)
                break

    # keep only allowed values
    facts = {k: v for k, v in facts.items() if k in ALL_CALLER_FIELDS and v in ALL_CALLER_FIELDS[k]}
    return {"caller_facts": facts, "red_flags": [f for f in RED_FLAGS if f in flags], "evidence": evidence}
