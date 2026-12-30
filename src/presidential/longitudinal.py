"""Longitudinal trend analysis with interviewer-side confound controls.

The question this module exists to answer: does a president's language change
over a term of office, and does any apparent change survive controls for how
he was being questioned?

Berisha et al. (2015) reported that Reagan's unique-word count fell and his
filler and non-specific-noun use rose across his press conferences, diverging
from George H.W. Bush over the same kind of material. Beckmann (2024) argued
the unique-word trend may be an artifact of changes on the reporters' side
rather than the speaker's.

Both claims are testable on public transcripts, and the difference between them
is a specification choice, so this module fits the specifications side by side
rather than picking one:

``raw``        feature ~ time
``+length``    feature ~ time + log(answer length)     (counts grow sublinearly with length)
``+reporter``  feature ~ time + log(answer length) + question length + question count
``+topic``     adds lexical dissimilarity from the first conference, a crude proxy
               for shifting subject matter, and prepared-statement length

A trend that holds across all four is a claim about the speaker. One that
vanishes at ``+length`` was a counting artifact. One that vanishes at
``+reporter`` is Beckmann's objection confirmed. Reporting only the
specification that agrees with you is how this dispute stayed open, so the
output always shows all of them.

Two speakers is a case study. Nothing here supports a diagnostic claim, and a
significant slope in one person is not evidence of disease.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Features that are meaningful in this setting. Content units are excluded
# because that inventory is specific to the Cookie Theft picture.
DEFAULT_TARGETS = [
    "mattr_50",           # length-robust vocabulary diversity
    "ttr",                # the length-confounded version, kept for contrast
    "n_unique_words",     # the measure the original dispute is about
    "honore_r",
    "brunet_w",
    "idea_density",
    "indefinite_rate",    # "non-specific nouns" in the 2015 paper
    "light_verb_rate",
    "filler_rate",
    "pronoun_noun_ratio",
    "mean_utterance_length",
    "subordinator_rate",
    "hapax_ratio",
]

# Length is controlled on the LOG scale. Vocabulary counts grow sublinearly
# with sample size (Heaps' law), so a linear control is mis-specified and leaves
# a length-driven trend partly uncorrected. This is not a cosmetic choice: on
# the real transcripts, a linear control made George H.W. Bush appear to decline
# at Reagan's rate and erased the difference between them, while the log control
# shows Bush flat and the Reagan-Bush difference significant. The specification
# decided the answer, so it is pinned here and `+length_linear` is kept so the
# two can be compared rather than argued about.
SPECIFICATIONS: dict[str, list[str]] = {
    "raw": [],
    "+length_linear": ["answer_words"],
    "+length": ["log_answer_words"],
    "+reporter": ["log_answer_words", "question_words", "n_questions"],
    "+topic": ["log_answer_words", "question_words", "n_questions",
               "topic_drift", "opening_words"],
}


@dataclass
class TrendResult:
    speaker: str
    feature: str
    spec: str
    slope_per_year: float
    se: float
    t: float
    p: float
    n: int
    r2: float

    @property
    def significant(self) -> bool:
        return self.p < 0.05


@dataclass
class TrendTable:
    rows: list[TrendResult] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame([r.__dict__ for r in self.rows])
        if df.empty:
            return df
        # `significant` is a property, so it is absent from __dict__ and has to
        # be materialised here rather than read off the dataclass.
        df["significant"] = df["p"] < 0.05
        return df

    def robustness(self) -> pd.DataFrame:
        """One row per speaker and feature, showing which specs keep the trend.

        ``surviving_specs`` is the honest headline. A feature that is
        significant under ``raw`` alone is a confound story, not a finding.
        """
        df = self.to_frame()
        if df.empty:
            return df
        out = []
        for (sp, feat), g in df.groupby(["speaker", "feature"], sort=False):
            g = g.set_index("spec")
            specs = [s for s in SPECIFICATIONS if s in g.index]
            sig = [s for s in specs if bool(g.loc[s, "significant"])]
            full = specs[-1] if specs else None
            out.append({
                "speaker": sp,
                "feature": feat,
                "n": int(g["n"].iloc[0]),
                "slope_raw": g.loc["raw", "slope_per_year"] if "raw" in g.index else np.nan,
                "p_raw": g.loc["raw", "p"] if "raw" in g.index else np.nan,
                "slope_full": g.loc[full, "slope_per_year"] if full else np.nan,
                "p_full": g.loc[full, "p"] if full else np.nan,
                "n_specs_significant": len(sig),
                "surviving_specs": ",".join(sig) if sig else "none",
                "robust": len(sig) == len(specs) and len(specs) > 0,
            })
        return (pd.DataFrame(out)
                .sort_values(["robust", "n_specs_significant"], ascending=False)
                .reset_index(drop=True))


def add_context_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Add time and interviewer-side covariates to a per-conference table.

    Expects the columns produced by ``build_presidential_dataset``.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["conf_date"])
    df = df.sort_values(["speaker", "date"]).reset_index(drop=True)

    # Years since each speaker's own first conference, so slopes are per-year
    # and comparable between speakers with different term dates.
    df["years"] = df.groupby("speaker")["date"].transform(
        lambda s: (s - s.min()).dt.days / 365.25
    )

    # Log length, for the reason given at SPECIFICATIONS.
    if "answer_words" in df.columns:
        df["log_answer_words"] = np.log(
            pd.to_numeric(df["answer_words"], errors="coerce").clip(lower=1)
        )

    # Lexical dissimilarity from the speaker's own first conference: a crude
    # proxy for topic change over a term. It cannot separate "new subjects" from
    # "different words for the same subjects", so treat it as a partial control.
    if "top_words" in df.columns:
        drift = []
        first: dict[str, set[str]] = {}
        for _, row in df.iterrows():
            sp = row["speaker"]
            cur = set(str(row["top_words"]).split("|")) if row["top_words"] else set()
            if sp not in first:
                first[sp] = cur
                drift.append(0.0)
            else:
                base = first[sp]
                union = base | cur
                drift.append(1.0 - (len(base & cur) / len(union)) if union else 0.0)
        df["topic_drift"] = drift
    else:
        df["topic_drift"] = 0.0
    return df


def fit_trends(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    specs: dict[str, list[str]] | None = None,
    min_conferences: int = 8,
) -> TrendTable:
    """Fit each target against time under each specification, per speaker."""
    targets = [t for t in (targets or DEFAULT_TARGETS) if t in df.columns]
    specs = specs or SPECIFICATIONS
    table = TrendTable()

    for speaker, g in df.groupby("speaker", sort=False):
        if len(g) < min_conferences:
            print(f"  skipping {speaker}: only {len(g)} conferences "
                  f"(need {min_conferences})")
            continue
        for feat in targets:
            y_all = pd.to_numeric(g[feat], errors="coerce")
            for spec_name, covars in specs.items():
                cols = ["years"] + [c for c in covars if c in g.columns]
                X = g[cols].apply(pd.to_numeric, errors="coerce")
                data = pd.concat([y_all.rename("_y"), X], axis=1).dropna()
                if len(data) < len(cols) + 3:
                    continue
                # Drop covariates with no variance: they make the design
                # singular and tell us nothing.
                usable = [c for c in cols if data[c].std(ddof=0) > 0]
                if "years" not in usable:
                    continue
                if data["_y"].std(ddof=0) == 0:
                    continue  # constant outcome: no trend to fit, and r2 is undefined
                Xd = sm.add_constant(data[usable], has_constant="add")
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = sm.OLS(data["_y"], Xd).fit()
                except Exception:
                    continue
                if "years" not in fit.params.index:
                    continue
                table.rows.append(TrendResult(
                    speaker=str(speaker), feature=feat, spec=spec_name,
                    slope_per_year=float(fit.params["years"]),
                    se=float(fit.bse["years"]),
                    t=float(fit.tvalues["years"]),
                    p=float(fit.pvalues["years"]),
                    n=int(fit.nobs), r2=float(fit.rsquared),
                ))
    return table


def compare_speakers(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    spec: str = "+reporter",
    reference: str | None = None,
) -> pd.DataFrame:
    """Test whether two speakers' time slopes actually differ.

    Two separately significant trends are not evidence of a difference between
    speakers, and neither is one significant and one not. The comparison needs
    an explicit speaker-by-time interaction, which is what this fits.
    """
    targets = [t for t in (targets or DEFAULT_TARGETS) if t in df.columns]
    speakers = list(dict.fromkeys(df["speaker"]))
    if len(speakers) != 2:
        print(f"  compare_speakers needs exactly 2 speakers, got {len(speakers)}")
        return pd.DataFrame()

    ref = reference or speakers[0]
    other = [s for s in speakers if s != ref][0]
    covars = [c for c in SPECIFICATIONS.get(spec, []) if c in df.columns]

    rows = []
    for feat in targets:
        d = df[["speaker", "years", feat] + covars].copy()
        d[feat] = pd.to_numeric(d[feat], errors="coerce")
        d = d.dropna()
        if len(d) < 12:
            continue
        d["is_other"] = (d["speaker"] == other).astype(float)
        d["years_x_other"] = d["years"] * d["is_other"]
        cols = ["years", "is_other", "years_x_other"] + covars
        cols = [c for c in cols if d[c].std(ddof=0) > 0]
        if "years_x_other" not in cols:
            continue
        X = sm.add_constant(d[cols], has_constant="add")
        try:
            fit = sm.OLS(d[feat], X).fit()
        except Exception:
            continue
        rows.append({
            "feature": feat,
            "spec": spec,
            f"slope_{ref}": float(fit.params.get("years", np.nan)),
            "slope_difference": float(fit.params["years_x_other"]),
            "se": float(fit.bse["years_x_other"]),
            "p_interaction": float(fit.pvalues["years_x_other"]),
            "n": int(fit.nobs),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return _add_bh_fdr(out, "p_interaction")


def _add_bh_fdr(df: pd.DataFrame, p_col: str) -> pd.DataFrame:
    """Add Benjamini-Hochberg FDR values, tolerating non-finite p-values.

    A degenerate fit (a constant outcome, say) yields NaN, and a single NaN
    propagates through the cumulative minimum and silently voids the whole
    column. That failure is invisible in the output: every row simply reports
    not-significant. So non-finite rows are excluded from the correction and
    marked, rather than allowed to swallow real results.
    """
    out = df.sort_values(p_col, na_position="last").reset_index(drop=True)
    p = pd.to_numeric(out[p_col], errors="coerce")
    ok = np.isfinite(p)
    m = int(ok.sum())

    out["p_fdr"] = np.nan
    if m > 0:
        vals = p[ok].to_numpy(dtype=float)
        adj = np.minimum.accumulate(
            (vals * m / (np.arange(m) + 1))[::-1]
        )[::-1].clip(0, 1)
        out.loc[ok, "p_fdr"] = adj
    out["significant_fdr_05"] = out["p_fdr"].lt(0.05).fillna(False)
    if m < len(out):
        out["undefined_test"] = ~ok
    return out


def describe_confounds(df: pd.DataFrame) -> pd.DataFrame:
    """Do the interviewer-side variables themselves trend over time?

    This is Beckmann's claim stated directly. If question length or question
    count moves significantly across a term, then any speaker-side measure
    correlated with them is suspect until controlled, whatever the raw
    specification says.
    """
    rows = []
    for speaker, g in df.groupby("speaker", sort=False):
        for var in ("question_words", "n_questions", "answer_words",
                    "mean_question_words", "topic_drift", "opening_words",
                    "opening_share"):
            if var not in g.columns:
                continue
            d = pd.concat([pd.to_numeric(g[var], errors="coerce").rename("_y"),
                           g["years"]], axis=1).dropna()
            if len(d) < 6 or d["years"].std(ddof=0) == 0:
                continue
            if d["_y"].std(ddof=0) == 0:
                # A constant variable has no trend. Regressing on it yields a
                # zero slope with a degenerate p-value, which was being
                # reported as a significant trend: a false alarm that would
                # send someone controlling for something that never moved.
                rows.append({
                    "speaker": str(speaker), "confound": var,
                    "slope_per_year": 0.0, "p": float("nan"),
                    "trends": False, "n": int(len(d)), "constant": True,
                })
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = sm.OLS(d["_y"], sm.add_constant(d[["years"]])).fit()
            rows.append({
                "speaker": str(speaker), "confound": var,
                "slope_per_year": float(fit.params["years"]),
                "p": float(fit.pvalues["years"]),
                "trends": bool(fit.pvalues["years"] < 0.05),
                "n": int(fit.nobs), "constant": False,
            })
    return pd.DataFrame(rows)
