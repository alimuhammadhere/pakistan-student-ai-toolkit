"""Disaster Preparedness Prioritizer.

A transparent, explainable risk-scoring model built from scratch. It does
not predict disasters and it is not a live alert system: the user picks a
hazard they want to prepare for (flood, heat, earthquake, wildfire smoke,
hurricane or cold snap), describes their household and what supplies they
already have, and the tool returns a prioritized checklist where every
item carries the reason it ranked where it did.

Scoring is deliberately simple and auditable:

    score = hazard relevance (0-10, table below)
          + household modifiers (elderly members, children, medical
            needs, limited mobility, ground floor, power dependence)
          + a gap bonus when the item is missing

Items the household already has are reported separately as "covered",
and a preparedness percentage is the share of total relevance weight
already covered. All weights are planning heuristics written down in
this file, not measured probabilities; the README says so plainly.
"""

from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER = (
    "Preparedness planning aid only, not a live alert system and not "
    "official guidance. It does not predict any disaster. Follow your "
    "local authorities and emergency services first; in an emergency, "
    "call your local emergency number."
)

HAZARDS = ("flood", "heat", "earthquake", "wildfire-smoke", "hurricane",
           "cold-snap")

# Planning assumption, stated in the output: about 4 litres of drinking
# water per person per day (roughly one gallon, the common public
# guidance figure). Heat raises it; the tool says it is an assumption.
WATER_LITRES_PER_PERSON_DAY = 4.0


@dataclass(frozen=True)
class ChecklistItem:
    item_id: str
    title: str
    score: float
    reason: str
    quantity: str | None = None


@dataclass(frozen=True)
class PreparednessResult:
    hazard: str
    people: int
    days: int
    preparedness_percent: float
    priority_items: tuple[ChecklistItem, ...]   # missing, highest first
    covered_items: tuple[ChecklistItem, ...]    # already on hand
    explanation: str
    disclaimer: str = DISCLAIMER


@dataclass(frozen=True)
class _CatalogEntry:
    item_id: str
    title: str
    # hazard -> relevance 0-10; hazards not listed score 0 (not shown
    # unless a household modifier makes the item relevant anyway).
    relevance: dict
    reason: str  # why this item matters, in plain words


_CATALOG: tuple[_CatalogEntry, ...] = (
    _CatalogEntry(
        "water", "Clean drinking water",
        {"flood": 10, "heat": 10, "earthquake": 9, "wildfire-smoke": 6,
         "hurricane": 10, "cold-snap": 7},
        "tap water can become unsafe or unavailable, and people need "
        "water every day"),
    _CatalogEntry(
        "documents", "Documents in a waterproof pouch (ID, copies, cash)",
        {"flood": 10, "heat": 4, "earthquake": 8, "wildfire-smoke": 7,
         "hurricane": 9, "cold-snap": 4},
        "replacing lost ID and records is slow, and aid or shelter "
        "registration usually asks for them"),
    _CatalogEntry(
        "food", "Shelf-stable food that needs no cooking",
        {"flood": 8, "heat": 6, "earthquake": 9, "wildfire-smoke": 6,
         "hurricane": 9, "cold-snap": 8},
        "shops and kitchens may be closed or without power for days"),
    _CatalogEntry(
        "medicines", "Regular medicines, a few extra days' supply",
        {"flood": 8, "heat": 8, "earthquake": 8, "wildfire-smoke": 8,
         "hurricane": 8, "cold-snap": 8},
        "pharmacies can close and regular medication should not be "
        "interrupted; keep your usual supply reachable"),
    _CatalogEntry(
        "torch", "Torch or lantern with spare batteries",
        {"flood": 7, "heat": 5, "earthquake": 9, "wildfire-smoke": 5,
         "hurricane": 9, "cold-snap": 7},
        "power cuts are common and candles are a fire risk indoors"),
    _CatalogEntry(
        "power-bank", "Charged power bank and charging cables",
        {"flood": 7, "heat": 6, "earthquake": 8, "wildfire-smoke": 6,
         "hurricane": 8, "cold-snap": 6},
        "a working phone is how warnings, family contact and help "
        "requests reach you during an outage"),
    _CatalogEntry(
        "first-aid", "Basic first-aid kit",
        {"flood": 7, "heat": 6, "earthquake": 9, "wildfire-smoke": 6,
         "hurricane": 8, "cold-snap": 6},
        "small injuries are common during clean-up and travel to care "
        "can be delayed"),
    _CatalogEntry(
        "shade-cooling", "Shade and cooling plan (coolest room, wet cloths, fan)",
        {"heat": 10, "wildfire-smoke": 4},
        "staying out of direct heat and cooling the body down is the "
        "main protection during a heatwave"),
    _CatalogEntry(
        "check-elderly", "Check-in plan for elderly or unwell members",
        {"heat": 10, "flood": 7, "cold-snap": 9, "wildfire-smoke": 7,
         "hurricane": 7, "earthquake": 7},
        "older and unwell people are hit hardest and may not ask for "
        "help early; agree who checks, and how often"),
    _CatalogEntry(
        "masks", "Well-fitting masks (N95/KN95 style if available)",
        {"wildfire-smoke": 10, "flood": 4, "heat": 3},
        "smoke and dust irritate lungs; a well-fitting mask reduces "
        "what you breathe in outdoors"),
    _CatalogEntry(
        "seal-room", "One cleaner-air room (seal gaps, damp cloth at door)",
        {"wildfire-smoke": 9, "heat": 4},
        "keeping one room's air cleaner gives everyone a place to "
        "rest when outdoor air is bad"),
    _CatalogEntry(
        "evacuation-route", "Evacuation route and meeting point agreed",
        {"flood": 9, "hurricane": 10, "earthquake": 8,
         "wildfire-smoke": 8, "cold-snap": 5},
        "deciding the route and meeting point in advance avoids "
        "splitting up or waiting too long to leave"),
    _CatalogEntry(
        "go-bag", "Go-bag by the door (clothes, hygiene, chargers)",
        {"flood": 8, "hurricane": 9, "earthquake": 8,
         "wildfire-smoke": 8, "cold-snap": 5},
        "leaving quickly is much easier when essentials are already "
        "packed in one place"),
    _CatalogEntry(
        "move-valuables-up", "Move valuables and electrics above floor level",
        {"flood": 9, "hurricane": 7},
        "even shallow water ruins documents, bedding and electrics "
        "left on the floor"),
    _CatalogEntry(
        "warm-layers", "Warm layers, blankets and a way to heat one room safely",
        {"cold-snap": 10, "earthquake": 5, "flood": 5},
        "cold homes are dangerous over several days, especially for "
        "elderly members and children; never use outdoor burners indoors"),
    _CatalogEntry(
        "secure-furniture", "Secure tall furniture and heavy items",
        {"earthquake": 9, "hurricane": 6},
        "falling furniture and objects cause many injuries when "
        "buildings shake"),
    _CatalogEntry(
        "whistle", "Whistle or loud signal in the go-bag",
        {"earthquake": 7, "flood": 6, "hurricane": 6},
        "a whistle carries further than shouting and uses no battery "
        "if you need to attract rescuers"),
    _CatalogEntry(
        "baby-supplies", "Baby and child supplies (food, nappies, comfort item)",
        {"flood": 7, "heat": 7, "earthquake": 7, "wildfire-smoke": 7,
         "hurricane": 7, "cold-snap": 7},
        "children's essentials run out fast and are hard to replace "
        "when shops are shut"),
    _CatalogEntry(
        "mobility-plan", "Mobility and assistance plan (who helps whom)",
        {"flood": 8, "heat": 7, "earthquake": 8, "wildfire-smoke": 7,
         "hurricane": 8, "cold-snap": 8},
        "anyone who cannot move quickly needs a named helper and a "
        "route they can actually use"),
    _CatalogEntry(
        "backup-power-medical", "Backup power plan for medical devices",
        {"flood": 8, "heat": 8, "earthquake": 8, "wildfire-smoke": 7,
         "hurricane": 8, "cold-snap": 8},
        "devices that need electricity cannot wait for the grid to "
        "return; plan charging or relocation early"),
    _CatalogEntry(
        "pet-supplies", "Pet food, lead/carrier and vet records",
        {"flood": 6, "heat": 6, "earthquake": 6, "wildfire-smoke": 6,
         "hurricane": 7, "cold-snap": 6},
        "shelters and transport often separate people from pets "
        "unless supplies and records are ready"),
    _CatalogEntry(
        "radio", "Battery or hand-crank radio for official updates",
        {"flood": 7, "hurricane": 8, "earthquake": 7, "cold-snap": 6,
         "wildfire-smoke": 6, "heat": 5},
        "official updates still arrive by radio when mobile networks "
        "and power are down"),
)

_CATALOG_IDS = tuple(entry.item_id for entry in _CATALOG)


def known_supply_ids() -> tuple[str, ...]:
    """Supply ids the CLI accepts for --supplies."""
    return _CATALOG_IDS


def _modifiers(entry: _CatalogEntry, *, elderly: int, children: int,
               medical_needs: bool, mobility_limited: bool,
               ground_floor: bool, power_dependent: bool,
               pets: bool) -> tuple[float, list[str]]:
    """Household-specific score boosts, each with its stated reason."""
    boost = 0.0
    notes: list[str] = []
    item = entry.item_id
    if elderly > 0 and item in ("check-elderly", "medicines", "water",
                               "warm-layers", "shade-cooling"):
        boost += 3.0
        notes.append(f"{elderly} elderly member(s) in the household")
    if children > 0 and item in ("baby-supplies", "water", "food",
                                "warm-layers"):
        boost += 3.0 if item == "baby-supplies" else 1.5
        notes.append(f"{children} child(ren) in the household")
    if medical_needs and item == "medicines":
        boost += 4.0
        notes.append("someone takes regular medication")
    if mobility_limited and item in ("mobility-plan", "evacuation-route",
                                    "go-bag", "whistle"):
        boost += 4.0 if item == "mobility-plan" else 2.0
        notes.append("someone has limited mobility")
    if ground_floor and item in ("move-valuables-up", "documents",
                                "evacuation-route"):
        boost += 3.0
        notes.append("ground-floor home, first to take in water")
    if power_dependent and item in ("backup-power-medical", "power-bank"):
        boost += 5.0 if item == "backup-power-medical" else 2.0
        notes.append("a medical device depends on electricity")
    if pets and item == "pet-supplies":
        boost += 3.0
        notes.append("household has pets")
    return boost, notes


def _quantity(item_id: str, people: int, days: int, hazard: str) -> str | None:
    if item_id == "water":
        per_day = WATER_LITRES_PER_PERSON_DAY
        if hazard == "heat":
            per_day += 1.0
        litres = per_day * people * days
        return (f"about {litres:g} litres for {people} people over "
                f"{days} day(s), at {per_day:g} litres per person per "
                "day (planning assumption; check local guidance)")
    if item_id == "food":
        return f"about {people * days * 3} simple meals for {people} people over {days} day(s)"
    if item_id == "medicines":
        return f"at least {days} extra day(s) of each regular medicine"
    return None


def prioritize_preparedness(
    hazard: str,
    people: int = 1,
    days: int = 3,
    elderly: int = 0,
    children: int = 0,
    medical_needs: bool = False,
    mobility_limited: bool = False,
    ground_floor: bool = False,
    power_dependent: bool = False,
    pets: bool = False,
    supplies_on_hand: tuple[str, ...] | list[str] = (),
) -> PreparednessResult:
    """Rank missing preparedness items for one hazard and household.

    Every returned item carries a reason. This is a planning heuristic,
    not a prediction and not official guidance.
    """
    hazard = hazard.strip().lower().replace("_", "-").replace(" ", "-")
    if hazard not in HAZARDS:
        raise ValueError(
            f"unknown hazard {hazard!r}; choose one of {', '.join(HAZARDS)}")
    if people < 1:
        raise ValueError("people must be at least 1")
    if days < 1 or days > 30:
        raise ValueError("days must be between 1 and 30")
    if elderly < 0 or children < 0 or elderly + children > people:
        raise ValueError("elderly and children must fit within people")
    on_hand = {s.strip().lower() for s in supplies_on_hand if s.strip()}
    unknown = on_hand - set(_CATALOG_IDS)
    if unknown:
        raise ValueError(
            "unknown supply id(s): " + ", ".join(sorted(unknown))
            + "; known ids: " + ", ".join(_CATALOG_IDS))

    # Household-specific items only appear when they apply, so a
    # household without children is never told to buy baby supplies.
    gated = {
        "baby-supplies": children > 0,
        "mobility-plan": mobility_limited,
        "backup-power-medical": power_dependent,
        "pet-supplies": pets,
        "check-elderly": elderly > 0 or medical_needs,
        "medicines": True,  # a basic supply is sensible for anyone
    }

    scored: list[tuple[_CatalogEntry, float, str]] = []
    for entry in _CATALOG:
        if not gated.get(entry.item_id, True):
            continue
        relevance = float(entry.relevance.get(hazard, 0))
        boost, notes = _modifiers(
            entry, elderly=elderly, children=children,
            medical_needs=medical_needs, mobility_limited=mobility_limited,
            ground_floor=ground_floor, power_dependent=power_dependent,
            pets=pets)
        # A household boost can raise a relevant item, never invent
        # relevance for a hazard the item does not address.
        if relevance <= 0:
            continue
        score = relevance + boost
        reason = entry.reason
        if notes:
            reason += "; boosted because " + ", ".join(notes)
        scored.append((entry, score, reason))

    total_weight = sum(score for _, score, _ in scored)
    covered_weight = sum(score for entry, score, _ in scored
                         if entry.item_id in on_hand)
    percent = (100.0 * covered_weight / total_weight) if total_weight else 100.0

    def to_item(entry, score, reason):
        return ChecklistItem(
            item_id=entry.item_id, title=entry.title,
            score=round(score, 1), reason=reason,
            quantity=_quantity(entry.item_id, people, days, hazard))

    missing = sorted(
        (s for s in scored if s[0].item_id not in on_hand),
        key=lambda s: (-s[1], s[0].item_id))
    covered = sorted(
        (s for s in scored if s[0].item_id in on_hand),
        key=lambda s: (-s[1], s[0].item_id))

    top = ", ".join(entry.title.lower() for entry, _, _ in missing[:3])
    explanation = (
        f"For {hazard.replace('-', ' ')} preparation for {people} "
        f"people over {days} day(s), you already cover about "
        f"{percent:.0f}% of the weighted checklist. "
        + (f"Highest priorities still missing: {top}."
           if missing else "Nothing on this checklist is missing; "
           "recheck expiry dates and keep it reachable.")
    )
    return PreparednessResult(
        hazard=hazard, people=people, days=days,
        preparedness_percent=round(percent, 1),
        priority_items=tuple(to_item(*s) for s in missing),
        covered_items=tuple(to_item(*s) for s in covered),
        explanation=explanation)
