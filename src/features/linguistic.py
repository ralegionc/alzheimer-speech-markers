"""Lexical, syntactic and disfluency features from a parsed transcript.

Every measure here is length-corrected or length-robust on purpose. Raw
type-token ratio is the standard trap in this literature: it falls
mechanically as a sample gets longer, so a model trained on it can learn
"controls talk more" and look excellent while measuring nothing about
language. MATTR, Honore's statistic and Brunet's index are used instead, and
sample length is kept as an explicit feature so its contribution is visible
rather than smuggled in.

POS-dependent features degrade gracefully: if spaCy is installed they use real
tagging, otherwise they fall back to closed-class word lists, which is crude
for content words but accurate for pronouns, determiners and prepositions
(those classes are effectively closed in English).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from src.data.chat_parser import Transcript
from src.features.information_units import score_information_units

# --- closed-class word lists (fallback when spaCy is absent) -----------------

PRONOUNS = {
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "who", "whom", "whose", "which", "what",
    "something", "someone", "somebody", "anything", "anyone", "anybody",
    "everything", "everyone", "everybody", "nothing", "nobody", "one", "ones",
}

DETERMINERS = {
    "a", "an", "the", "some", "any", "no", "every", "each", "either",
    "neither", "much", "many", "more", "most", "few", "fewer", "little",
    "less", "several", "all", "both", "half", "another", "such",
}

PREPOSITIONS = {
    "about", "above", "across", "after", "against", "along", "among", "around",
    "at", "before", "behind", "below", "beneath", "beside", "besides",
    "between", "beyond", "by", "down", "during", "except", "for", "from",
    "in", "inside", "into", "like", "near", "of", "off", "on", "onto", "out",
    "outside", "over", "past", "since", "through", "throughout", "to",
    "toward", "towards", "under", "underneath", "until", "up", "upon", "with",
    "within", "without",
}

CONJUNCTIONS = {
    "and", "but", "or", "nor", "yet", "so", "for",
    "because", "although", "though", "while", "whereas", "unless", "if",
    "when", "whenever", "where", "wherever", "whether", "since", "as",
    "than", "that", "until", "before", "after",
}

SUBORDINATORS = {
    "because", "although", "though", "while", "whereas", "unless", "if",
    "whenever", "wherever", "whether", "since", "that", "who", "which",
    "whom", "whose", "when", "where", "after", "before", "until",
}

AUXILIARIES = {
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "ought", "going",
}

# Semantically light words that stand in for a specific noun. A rise in these
# alongside a fall in information units is the signature of empty speech.
INDEFINITE_TERMS = {
    "thing", "things", "stuff", "something", "anything", "everything",
    "somebody", "someone", "anybody", "anyone", "everybody", "everyone",
    "somewhere", "anywhere", "everywhere", "whatever", "whatchamacallit",
    "thingy", "thingamajig", "whatnot", "etcetera", "etc",
}

LIGHT_VERBS = {
    "do", "does", "did", "doing", "done", "get", "gets", "getting", "got",
    "go", "goes", "going", "went", "make", "makes", "making", "made",
    "have", "has", "had", "having", "take", "takes", "taking", "took",
    "put", "puts", "putting", "come", "comes", "coming", "came",
}

CLOSED_CLASS = (
    PRONOUNS | DETERMINERS | PREPOSITIONS | CONJUNCTIONS | AUXILIARIES
    | {"not", "no", "yes", "there", "here", "then", "now", "very", "too",
       "also", "just", "only", "well", "okay", "oh", "ah", "hm", "hmm"}
)

# Optional spaCy. Loaded once, never required.
_NLP = None
_SPACY_TRIED = False


def _spacy():
    global _NLP, _SPACY_TRIED
    if _SPACY_TRIED:
        return _NLP
    _SPACY_TRIED = True
    try:
        import spacy  # type: ignore

        _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    except Exception:
        _NLP = None
    return _NLP


# --- lexical diversity -------------------------------------------------------

def mattr(words: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio.

    Mean TTR over every window of `window` tokens. Unlike plain TTR this does
    not decay with sample length, so it is comparable across speakers who
    produced very different amounts of speech.
    """
    n = len(words)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(words)) / n

    counts = Counter(words[:window])
    distinct = len(counts)
    total = distinct
    for i in range(window, n):
        out_w, in_w = words[i - window], words[i]
        if out_w != in_w:
            counts[out_w] -= 1
            if counts[out_w] == 0:
                del counts[out_w]
                distinct -= 1
            if counts[in_w] == 0:
                distinct += 1
            counts[in_w] += 1
        total += distinct
    return (total / (n - window + 1)) / window


def honore_statistic(words: list[str]) -> float:
    """Honore's R: weights words used exactly once (hapax legomena).

    Falls as vocabulary narrows. Undefined when every word is a hapax, so that
    degenerate case is clamped.
    """
    n = len(words)
    if n == 0:
        return 0.0
    counts = Counter(words)
    v = len(counts)
    v1 = sum(1 for c in counts.values() if c == 1)
    ratio = v1 / v if v else 0.0
    if ratio >= 0.9999:
        ratio = 0.9999
    return 100.0 * math.log(max(n, 2)) / (1.0 - ratio)


def brunet_index(words: list[str]) -> float:
    """Brunet's W: lexical richness, nearly independent of text length.

    Lower means richer vocabulary, which is the opposite direction to most
    measures here, so do not flip the sign when interpreting coefficients.
    """
    n = len(words)
    v = len(set(words))
    if n == 0 or v == 0:
        return 0.0
    return n ** (v ** -0.165)


def propositional_idea_density(words: list[str], pos_tags: list[str] | None) -> float:
    """Proportion of tokens that express a proposition.

    Verbs, adjectives, adverbs, prepositions and conjunctions each assert
    something; nouns and determiners largely do not. This is the CPIDR
    approximation, and it drops years before a clinical diagnosis in
    longitudinal writing studies.
    """
    if not words:
        return 0.0
    if pos_tags:
        prop = {"VERB", "AUX", "ADJ", "ADV", "ADP", "CCONJ", "SCONJ", "PART"}
        return sum(1 for t in pos_tags if t in prop) / len(pos_tags)
    # Fallback: count the closed classes we can identify reliably, plus a crude
    # verb/adverb guess from suffixes.
    prop_count = 0
    for w in words:
        if w in PREPOSITIONS or w in CONJUNCTIONS or w in AUXILIARIES:
            prop_count += 1
        elif w.endswith(("ly", "ing", "ed")) and len(w) > 4:
            prop_count += 1
    return prop_count / len(words)


# --- main extractor ----------------------------------------------------------

@dataclass
class FeatureSet:
    values: dict[str, float]
    meta: dict[str, object]


def extract_features(
    tr: Transcript,
    speaker: str = "PAR",
    use_spacy: bool = True,
    include_iu_binary: bool = False,
    include_information_units: bool = True,
) -> FeatureSet:
    """Compute the full feature vector for one transcript.

    Set ``include_information_units=False`` for any task that is not the Cookie
    Theft picture description. The content-unit inventory is specific to that
    picture, so on other material it would score near zero for everyone and add
    nothing but noise and spurious features.
    """
    utts = tr.speaker_utterances(speaker)
    utt_words = [u.words for u in utts if u.words]
    words = [w for uw in utt_words for w in uw]
    n = len(words)
    f: dict[str, float] = {}

    # Sample size is kept explicit so that any model's reliance on it is
    # auditable instead of hidden inside a length-sensitive ratio.
    f["n_words"] = float(n)
    f["n_utterances"] = float(len(utt_words))
    f["mean_utterance_length"] = n / len(utt_words) if utt_words else 0.0
    f["sd_utterance_length"] = (
        float(_sd([len(u) for u in utt_words])) if len(utt_words) > 1 else 0.0
    )

    if n == 0:
        return FeatureSet(f, _meta(tr, speaker, 0))

    # --- lexical diversity
    f["ttr"] = len(set(words)) / n  # kept for comparison; length-confounded
    f["mattr_50"] = mattr(words, 50)
    f["mattr_25"] = mattr(words, 25)
    f["honore_r"] = honore_statistic(words)
    f["brunet_w"] = brunet_index(words)
    counts = Counter(words)
    f["hapax_ratio"] = sum(1 for c in counts.values() if c == 1) / len(counts)
    f["dis_legomena_ratio"] = sum(1 for c in counts.values() if c == 2) / len(counts)
    f["mean_word_length"] = sum(len(w) for w in words) / n

    # --- POS-dependent measures
    pos_tags: list[str] | None = None
    nlp = _spacy() if use_spacy else None
    if nlp is not None:
        doc = nlp(" ".join(words))
        pos_tags = [t.pos_ for t in doc if not t.is_space]
        tag_counts = Counter(pos_tags)
        total_tags = sum(tag_counts.values()) or 1
        for tag in ("NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON",
                    "DET", "ADP", "CCONJ", "SCONJ", "NUM", "INTJ"):
            f[f"pos_{tag.lower()}_rate"] = tag_counts.get(tag, 0) / total_tags
        nouns = tag_counts.get("NOUN", 0) + tag_counts.get("PROPN", 0)
        prons = tag_counts.get("PRON", 0)
        f["pronoun_noun_ratio"] = prons / nouns if nouns else float(prons)
        verbs = tag_counts.get("VERB", 0) + tag_counts.get("AUX", 0)
        f["noun_verb_ratio"] = nouns / verbs if verbs else float(nouns)
        f["has_spacy"] = 1.0
    else:
        prons = sum(1 for w in words if w in PRONOUNS)
        dets = sum(1 for w in words if w in DETERMINERS)
        preps = sum(1 for w in words if w in PREPOSITIONS)
        conjs = sum(1 for w in words if w in CONJUNCTIONS)
        auxes = sum(1 for w in words if w in AUXILIARIES)
        content = sum(1 for w in words if w not in CLOSED_CLASS)
        f["pos_pron_rate"] = prons / n
        f["pos_det_rate"] = dets / n
        f["pos_adp_rate"] = preps / n
        f["pos_cconj_rate"] = conjs / n
        f["pos_aux_rate"] = auxes / n
        f["content_word_rate"] = content / n
        # Approximates the pronoun/noun ratio using content words as the noun
        # proxy. Directionally right, not interchangeable with the tagged value.
        f["pronoun_noun_ratio"] = prons / content if content else float(prons)
        f["noun_verb_ratio"] = 0.0
        f["has_spacy"] = 0.0

    f["idea_density"] = propositional_idea_density(words, pos_tags)

    # --- semantic emptiness
    f["indefinite_rate"] = sum(1 for w in words if w in INDEFINITE_TERMS) / n
    f["light_verb_rate"] = sum(1 for w in words if w in LIGHT_VERBS) / n
    f["subordinator_rate"] = sum(1 for w in words if w in SUBORDINATORS) / n

    # --- disfluency (per 100 words, so they are comparable across samples)
    per100 = 100.0 / n
    f["filler_rate"] = sum(u.n_fillers for u in utts) * per100
    f["repetition_rate"] = sum(u.n_repetitions for u in utts) * per100
    f["retracing_rate"] = sum(u.n_retracings for u in utts) * per100
    f["unintelligible_rate"] = sum(u.n_unintelligible for u in utts) * per100
    f["pause_rate"] = sum(u.n_pauses for u in utts) * per100
    f["long_pause_rate"] = sum(u.n_long_pauses for u in utts) * per100
    f["total_disfluency_rate"] = (
        f["filler_rate"] + f["repetition_rate"] + f["retracing_rate"]
    )
    n_utt = len(utt_words)
    f["trailing_off_rate"] = sum(u.trailing_off for u in utts) / n_utt if n_utt else 0.0
    f["interrupted_rate"] = sum(u.interrupted for u in utts) / n_utt if n_utt else 0.0

    # --- local repetitiveness: how much the narrative circles back
    f["adjacent_utterance_overlap"] = _mean(
        [_jaccard(set(a), set(b)) for a, b in zip(utt_words, utt_words[1:])]
    )
    f["type_reuse_rate"] = 1.0 - (len(counts) / n)

    # --- timing, when the transcript carries media bullets
    durs = [u.duration_ms for u in utts if u.duration_ms and u.duration_ms > 0]
    if durs:
        total_ms = sum(durs)
        f["speech_rate_wpm"] = n / (total_ms / 60000.0)
        f["mean_utterance_ms"] = total_ms / len(durs)
        f["has_timing"] = 1.0
    else:
        f["speech_rate_wpm"] = 0.0
        f["mean_utterance_ms"] = 0.0
        f["has_timing"] = 0.0

    # --- Cookie Theft content units
    if include_information_units:
        iu = score_information_units(utt_words)
        f.update(iu.as_dict(include_binary=include_iu_binary))

    return FeatureSet(f, _meta(tr, speaker, n))


def _meta(tr: Transcript, speaker: str, n_words: int) -> dict[str, object]:
    from pathlib import Path

    return {
        "file": Path(tr.path).name,
        "path": tr.path,
        "speaker": speaker,
        "group": tr.group,
        "label": tr.label,
        "age": tr.age,
        "sex": tr.sex,
        "education": tr.education,
        "mmse": tr.mmse,
        "n_words": n_words,
    }


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "length": ("n_words", "n_utterances", "mean_utterance_length",
               "sd_utterance_length"),
    "lexical": ("ttr", "mattr_50", "mattr_25", "honore_r", "brunet_w",
                "hapax_ratio", "dis_legomena_ratio", "mean_word_length",
                "type_reuse_rate"),
    "syntactic": ("idea_density", "pronoun_noun_ratio", "noun_verb_ratio",
                  "subordinator_rate"),
    "emptiness": ("indefinite_rate", "light_verb_rate", "iu_efficiency"),
    "disfluency": ("filler_rate", "repetition_rate", "retracing_rate",
                   "pause_rate", "long_pause_rate", "total_disfluency_rate",
                   "trailing_off_rate", "interrupted_rate",
                   "unintelligible_rate"),
    "content": ("iu_n_subjects", "iu_n_places", "iu_n_objects",
                "iu_n_actions", "iu_n_total", "iu_action_ratio",
                "iu_first_action_position"),
    "timing": ("speech_rate_wpm", "mean_utterance_ms"),
}
