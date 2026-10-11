"""Generate synthetic CHAT files that imitate the Pitt corpus format.

This exists to test the plumbing, not the science. The generator builds
narratives from templates with group-conditioned parameters, so a classifier
trained on it will separate the groups easily. That result means the parser,
features, splitting and metrics all work end to end. It says nothing about
whether the features detect Alzheimer's disease, because the effects here were
put in by hand.

Never report a number from this data as a finding. Real evaluation needs
DementiaBank; see DATA_ACCESS.md.
"""

from __future__ import annotations

import random
from pathlib import Path

NAK = "\x15"

# Content pieces for the Cookie Theft picture, tiered by specificity.
SPECIFIC_OPENERS = [
    "well there is a little boy reaching up into the cookie jar",
    "the boy is standing on a stool getting cookies out of the jar",
    "a young boy is climbing on a stool to reach the cookie jar",
]
VAGUE_OPENERS = [
    "well there is a boy and he is doing something there",
    "this here is a kid getting into things",
    "there is a little one up there doing that",
]

SPECIFIC_BODY = [
    "the stool is tipping over and he is about to fall",
    "his sister is reaching up to take a cookie from him",
    "the mother is standing at the sink washing the dishes",
    "the water is overflowing from the sink onto the floor",
    "she does not notice the water running over her feet",
    "the girl is laughing and holding her hand up",
    "there is a window behind her looking out onto the garden",
    "she is drying a plate with a dishcloth in her hand",
    "the curtains are open and you can see outside",
    "the cupboard door is standing open above the boy",
]
VAGUE_BODY = [
    "and she is over there doing that thing with the water",
    "the other one wants some of it too I guess",
    "that thing is going to go over I think",
    "there is water and it is doing something",
    "she is busy with the whatchamacallit there",
    "and the stuff is coming out onto the floor there",
    "he is getting into something he should not",
    "that is about all I can say about it",
]

SPECIFIC_CLOSERS = [
    "so the mother is distracted while the children take the cookies",
    "and that is the whole scene in the kitchen",
]
VAGUE_CLOSERS = [
    "and that is it really",
    "I guess that is everything",
    "that is all there is to it",
]

FILLERS = ["&uh", "&um", "&er"]
FIRST_NAMES_UNUSED = ()  # transcripts stay de-identified


def _disfluent(sentence: str, rng: random.Random, p_filler: float,
               p_repeat: float, p_retrace: float, p_pause: float) -> str:
    """Insert CHAT-style disfluency markers into a sentence."""
    words = sentence.split()
    out: list[str] = []
    for w in words:
        if rng.random() < p_filler:
            out.append(rng.choice(FILLERS))
        if rng.random() < p_repeat:
            out.append(f"{w} [/]")
        if rng.random() < p_retrace:
            out.append(f"{w} [//]")
        if rng.random() < p_pause:
            out.append("(..)" if rng.random() < 0.5 else "(.)")
        out.append(w)
    return " ".join(out)


def _make_narrative(rng: random.Random, impaired: bool) -> list[str]:
    """Build one participant's utterances as raw CHAT bodies."""
    if impaired:
        n_body = rng.randint(3, 7)
        spec_frac = rng.uniform(0.1, 0.45)
        p_filler, p_repeat, p_retrace, p_pause = 0.06, 0.035, 0.025, 0.05
        p_trail = 0.22
    else:
        n_body = rng.randint(6, 11)
        spec_frac = rng.uniform(0.75, 1.0)
        p_filler, p_repeat, p_retrace, p_pause = 0.015, 0.008, 0.005, 0.012
        p_trail = 0.05

    def pick(specific: list[str], vague: list[str]) -> str:
        return rng.choice(specific) if rng.random() < spec_frac else rng.choice(vague)

    lines = [pick(SPECIFIC_OPENERS, VAGUE_OPENERS)]
    body_pool = SPECIFIC_BODY.copy()
    rng.shuffle(body_pool)
    for i in range(n_body):
        if rng.random() < spec_frac and body_pool:
            lines.append(body_pool.pop())
        else:
            lines.append(rng.choice(VAGUE_BODY))
    lines.append(pick(SPECIFIC_CLOSERS, VAGUE_CLOSERS))

    out = []
    t = 1000
    for ln in lines:
        s = _disfluent(ln, rng, p_filler, p_repeat, p_retrace, p_pause)
        if rng.random() < p_trail:
            s += " +..."
        else:
            s += " ."
        dur = int(len(ln.split()) * (rng.uniform(420, 620) if impaired
                                     else rng.uniform(300, 420)))
        out.append(f"{s} {NAK}{t}_{t + dur}{NAK}")
        t += dur + rng.randint(200, 900)
    return out


def write_demo_corpus(
    out_dir: str | Path,
    n_control: int = 60,
    n_ad: int = 60,
    seed: int = 7,
) -> Path:
    """Write synthetic .cha files into ``out_dir``/{control,dementia}."""
    rng = random.Random(seed)
    out = Path(out_dir)
    for sub in ("control", "dementia"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in (out / sub).glob("*.cha"):
            f.unlink()

    def emit(idx: int, impaired: bool) -> None:
        group = "ProbableAD" if impaired else "Control"
        sub = "dementia" if impaired else "control"
        age = rng.randint(64, 88) if impaired else rng.randint(60, 85)
        sex = rng.choice(["male", "female"])
        edu = rng.randint(8, 16) if impaired else rng.randint(10, 20)
        mmse = rng.randint(11, 25) if impaired else rng.randint(27, 30)

        lines = [
            "@Begin",
            "@Languages:\teng",
            "@Participants:\tPAR Participant, INV Investigator",
            f"@ID:\teng|DemoPitt|PAR|{age};|{sex}|{group}|||Participant|{edu}|{mmse}|",
            "@ID:\teng|DemoPitt|INV|||||Investigator|||",
            "@Media:\tdemo, audio",
            "*INV:\tokay . tell me everything that you see going on in that picture .",
        ]
        for body in _make_narrative(rng, impaired):
            lines.append(f"*PAR:\t{body}")
        lines.append("*INV:\tanything else ?")
        lines.append("*PAR:\tno that is it .")
        lines.append("@End")

        name = f"{sub[:3]}{idx:03d}.cha"
        (out / sub / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    for i in range(n_control):
        emit(i, impaired=False)
    for i in range(n_ad):
        emit(i, impaired=True)

    return out


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/demo"
    p = write_demo_corpus(target)
    n = len(list(Path(p).glob("**/*.cha")))
    print(f"wrote {n} synthetic .cha files to {p}")
