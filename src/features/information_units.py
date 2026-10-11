"""Cookie Theft information-unit scoring.

The Cookie Theft picture from the Boston Diagnostic Aphasia Examination has a
standard content scoring scheme: a fixed inventory of subjects, places, objects
and actions, and you count how many the speaker mentions. Content-unit count is
one of the strongest single discriminators between AD and control narratives,
because AD speech stays fluent and grammatical while carrying less information.
It also survives the thing that sinks most text classifiers here: it does not
care which words were used, only which facts were conveyed.

Most published pipelines skip this and feed raw text to a transformer instead.
That buys accuracy on a single corpus and loses the interpretability and the
cross-corpus transfer, so we implement it explicitly and treat it as the
reference feature set that black-box models have to beat.

Inventory follows the widely used Hier/Croisile variant of the BDAE scheme.
Scoring is lenient on wording (synonym sets) and strict on structure: an action
counts only when its agent and its predicate appear in the same utterance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- entity vocabulary -------------------------------------------------------
# Each unit maps to the surface forms that count as mentioning it.

SUBJECTS: dict[str, set[str]] = {
    "boy": {"boy", "son", "brother", "lad", "kid", "child", "grandson"},
    "girl": {"girl", "sister", "daughter", "granddaughter"},
    "woman": {"woman", "mother", "mom", "mommy", "lady", "mum", "wife", "parent"},
}

PLACES: dict[str, set[str]] = {
    "kitchen": {"kitchen"},
    "exterior": {"outside", "outdoors", "yard", "garden", "lawn", "driveway",
                 "path", "walkway", "street", "tree", "bushes", "shrubs"},
}

OBJECTS: dict[str, set[str]] = {
    "cookie": {"cookie", "cookies", "biscuit", "biscuits"},
    "jar": {"jar", "cookiejar", "canister", "tin"},
    "stool": {"stool", "chair", "seat", "step", "stepstool", "ladder"},
    "sink": {"sink", "basin"},
    "plate": {"plate", "plates", "dish", "dishes", "platter"},
    "dishcloth": {"dishcloth", "cloth", "towel", "rag", "napkin", "washcloth"},
    "water": {"water", "suds", "puddle"},
    "window": {"window", "windows", "windowsill", "sill"},
    "cupboard": {"cupboard", "cabinet", "cabinets", "cupboards", "shelf", "shelves"},
    "curtains": {"curtain", "curtains", "drapes", "blinds"},
    "faucet": {"faucet", "tap", "spigot"},
    "counter": {"counter", "countertop", "worktop"},
    "apron": {"apron"},
}

# --- action vocabulary -------------------------------------------------------
# An action fires when any agent term and any predicate term co-occur in the
# same utterance. `requires` lets an action demand a second object term, which
# stops "the boy is falling" from scoring "boy takes cookie".


@dataclass(frozen=True)
class Action:
    name: str
    agents: frozenset[str]
    predicates: frozenset[str]
    requires: frozenset[str] = frozenset()


def _a(name: str, agents: set[str], preds: set[str], req: set[str] | None = None) -> Action:
    return Action(name, frozenset(agents), frozenset(preds),
                  frozenset(req) if req else frozenset())


_BOY = SUBJECTS["boy"] | {"he", "him", "his"}
_GIRL = SUBJECTS["girl"] | {"she", "her"}
_WOMAN = SUBJECTS["woman"] | {"she", "her"}

ACTIONS: list[Action] = [
    _a("boy_taking_cookie", _BOY,
       {"taking", "take", "takes", "took", "stealing", "steal", "steals",
        "stole", "reaching", "reach", "reaches", "reached", "getting", "get",
        "gets", "got", "grabbing", "grab", "grabs", "grabbed", "helping",
        "swiping", "pinching", "sneaking"},
       OBJECTS["cookie"] | OBJECTS["jar"]),
    _a("boy_or_stool_falling", _BOY | OBJECTS["stool"],
       {"falling", "fall", "falls", "fell", "tipping", "tip", "tips", "tipped",
        "toppling", "topple", "topples", "toppled", "wobbling", "wobbly",
        "unbalanced", "unsteady", "slipping", "tilting", "overturning",
        "collapsing", "about"}),
    _a("girl_reaching", _GIRL,
       {"reaching", "reach", "reaches", "asking", "ask", "asks", "asked",
        "wanting", "want", "wants", "holding", "hold", "holds", "laughing",
        "giggling", "shushing", "signalling", "signaling"}),
    _a("woman_washing_dishes", _WOMAN,
       {"washing", "wash", "washes", "washed", "drying", "dry", "dries",
        "dried", "doing", "cleaning", "clean", "wiping", "wipe", "rinsing",
        "scrubbing"},
       OBJECTS["plate"] | OBJECTS["sink"] | OBJECTS["dishcloth"]),
    _a("water_overflowing", OBJECTS["water"] | OBJECTS["sink"] | OBJECTS["faucet"],
       {"overflowing", "overflow", "overflows", "overflowed", "running",
        "spilling", "spill", "spills", "spilled", "spilt", "flowing",
        "pouring", "dripping", "leaking", "flooding", "over", "onto"}),
    _a("woman_unconcerned", _WOMAN,
       {"unaware", "unconcerned", "oblivious", "daydreaming", "distracted",
        "ignoring", "notice", "noticing", "noticed", "attention", "looking",
        "gazing", "staring", "preoccupied", "indifferent"}),
]

ALL_UNITS = (
    [f"subj_{k}" for k in SUBJECTS]
    + [f"place_{k}" for k in PLACES]
    + [f"obj_{k}" for k in OBJECTS]
    + [f"act_{a.name}" for a in ACTIONS]
)

_NEGATORS = {"not", "no", "never", "cannot", "dont", "doesnt", "isnt", "arent",
             "wasnt", "werent", "nothing", "none"}


@dataclass
class InformationUnitScore:
    """Which content units a narrative conveyed, and derived rates."""

    present: dict[str, bool] = field(default_factory=dict)
    first_mention_word_index: dict[str, int] = field(default_factory=dict)
    n_words: int = 0

    @property
    def n_subjects(self) -> int:
        return sum(v for k, v in self.present.items() if k.startswith("subj_"))

    @property
    def n_places(self) -> int:
        return sum(v for k, v in self.present.items() if k.startswith("place_"))

    @property
    def n_objects(self) -> int:
        return sum(v for k, v in self.present.items() if k.startswith("obj_"))

    @property
    def n_actions(self) -> int:
        return sum(v for k, v in self.present.items() if k.startswith("act_"))

    @property
    def n_total(self) -> int:
        return sum(self.present.values())

    @property
    def efficiency(self) -> float:
        """Content units per 100 words: the 'empty speech' measure.

        AD narratives are often normal length but low yield, so the rate
        separates groups better than the raw count does.
        """
        if self.n_words == 0:
            return 0.0
        return 100.0 * self.n_total / self.n_words

    def as_dict(self, include_binary: bool = True) -> dict[str, float]:
        out: dict[str, float] = {
            "iu_n_subjects": self.n_subjects,
            "iu_n_places": self.n_places,
            "iu_n_objects": self.n_objects,
            "iu_n_actions": self.n_actions,
            "iu_n_total": self.n_total,
            "iu_efficiency": self.efficiency,
            "iu_action_ratio": (self.n_actions / self.n_total) if self.n_total else 0.0,
        }
        # How far into the narrative the first action appears: AD speakers tend
        # to enumerate objects for a long stretch before describing any event.
        action_idx = [
            i for k, i in self.first_mention_word_index.items()
            if k.startswith("act_")
        ]
        out["iu_first_action_position"] = (
            min(action_idx) / self.n_words if action_idx and self.n_words else 1.0
        )
        if include_binary:
            for u in ALL_UNITS:
                out[f"iu_has_{u}"] = float(self.present.get(u, False))
        return out


def score_information_units(
    utterances: list[list[str]],
) -> InformationUnitScore:
    """Score a narrative given its utterances as lists of clean lowercase words.

    Entities are matched anywhere in the narrative; actions require their agent
    and predicate in the same utterance, and are suppressed when that utterance
    negates them ("she is not washing the dishes").
    """
    score = InformationUnitScore()
    for unit in ALL_UNITS:
        score.present[unit] = False

    word_cursor = 0

    def mark(unit: str, index: int) -> None:
        if not score.present[unit]:
            score.present[unit] = True
            score.first_mention_word_index[unit] = index

    for utt in utterances:
        bag = set(utt)
        # Collapse "cookie jar" so the compound also matches the jar synonym.
        for a, b in zip(utt, utt[1:]):
            bag.add(a + b)

        for group, prefix in ((SUBJECTS, "subj"), (PLACES, "place"), (OBJECTS, "obj")):
            for name, forms in group.items():
                hit = bag & forms
                if hit:
                    idx = word_cursor + next(
                        (i for i, w in enumerate(utt) if w in forms), 0
                    )
                    mark(f"{prefix}_{name}", idx)

        negated = bool(bag & _NEGATORS)
        if not negated:
            for act in ACTIONS:
                if not (bag & act.agents):
                    continue
                if not (bag & act.predicates):
                    continue
                if act.requires and not (bag & act.requires):
                    continue
                idx = word_cursor + next(
                    (i for i, w in enumerate(utt) if w in act.predicates), 0
                )
                mark(f"act_{act.name}", idx)

        word_cursor += len(utt)

    score.n_words = word_cursor
    return score
