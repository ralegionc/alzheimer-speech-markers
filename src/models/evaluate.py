"""Model fitting and honest evaluation.

Two design decisions carry most of the weight here.

Grouping. The Pitt corpus followed many participants across multiple annual
visits, so the same person appears in several files. Splitting by file leaks
a speaker's idiolect from train into test and inflates accuracy by a wide
margin. Every split here is grouped by participant id.

Length control. Word count differs between groups, and it is the easiest thing
for a model to latch onto. So alongside the main model we fit a length-only
baseline. If the full feature set does not clearly beat it, the model is
measuring how much someone talked, not how they talked.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.chat_parser import parse_corpus
from src.features.linguistic import FEATURE_GROUPS, extract_features

LENGTH_FEATURES = list(FEATURE_GROUPS["length"])


def participant_id(filename: str) -> str:
    """Recover a participant id from a Pitt-style filename.

    Pitt names files ``<subject><visit>-<n>.cha`` (for example ``002-1.cha``),
    so the leading numeric block identifies the person and the suffix the
    visit. Anything unexpected falls back to the stem, which is conservative:
    it makes each file its own group rather than silently merging speakers.
    """
    stem = Path(filename).stem
    m = re.match(r"^(\d{3,4})", stem)
    if m:
        return m.group(1)
    m = re.match(r"^([a-zA-Z]+\d+)", stem)
    if m:
        return m.group(1)
    return stem


def build_dataset(
    corpus_root: str | Path,
    use_spacy: bool = True,
    min_words: int = 20,
) -> pd.DataFrame:
    """Parse a corpus and return one row per transcript.

    Samples under ``min_words`` are dropped: rate features are unstable on very
    short narratives, and a handful of near-empty transcripts can dominate a
    small dataset.
    """
    transcripts = parse_corpus(corpus_root)
    if not transcripts:
        raise FileNotFoundError(f"no .cha files found under {corpus_root}")

    rows, skipped_short, skipped_label = [], 0, 0
    for tr in transcripts:
        fs = extract_features(tr, use_spacy=use_spacy)
        if fs.meta["label"] is None:
            skipped_label += 1
            continue
        if fs.values.get("n_words", 0) < min_words:
            skipped_short += 1
            continue
        row = dict(fs.values)
        row.update({f"meta_{k}": v for k, v in fs.meta.items()})
        row["participant"] = participant_id(str(fs.meta["file"]))
        rows.append(row)

    if skipped_label:
        print(f"  skipped {skipped_label} file(s) with an out-of-scope group label")
    if skipped_short:
        print(f"  skipped {skipped_short} file(s) under {min_words} words")
    if not rows:
        raise ValueError("no usable transcripts after filtering")

    df = pd.DataFrame(rows)
    return df.reindex(sorted(df.columns), axis=1)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if not c.startswith("meta_") and c != "participant"
    ]


def make_models() -> dict[str, Pipeline]:
    """Model set: a chance baseline, a linear model, and a nonlinear one.

    Logistic regression is the model of record. With a few hundred samples and
    a hundred-odd correlated features, a regularised linear model is usually at
    least as accurate as a forest and its coefficients are readable, which is
    the point of building interpretable features in the first place.
    """
    return {
        "chance": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", DummyClassifier(strategy="stratified", random_state=0)),
        ]),
        "logreg_l2": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.1, max_iter=5000, class_weight="balanced", random_state=0)),
        ]),
        "logreg_l1": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1", C=0.2, solver="liblinear", max_iter=5000,
                class_weight="balanced", random_state=0)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                class_weight="balanced", random_state=0, n_jobs=-1)),
        ]),
    }


@dataclass
class CVResult:
    name: str
    n_features: int
    auc: list[float] = field(default_factory=list)
    acc: list[float] = field(default_factory=list)
    bacc: list[float] = field(default_factory=list)
    f1: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        def ms(xs: list[float]) -> tuple[float, float]:
            a = np.asarray(xs, dtype=float)
            return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

        auc_m, auc_s = ms(self.auc)
        acc_m, acc_s = ms(self.acc)
        bacc_m, bacc_s = ms(self.bacc)
        f1_m, f1_s = ms(self.f1)
        return {
            "model": self.name, "n_features": self.n_features,
            "auc": auc_m, "auc_sd": auc_s,
            "accuracy": acc_m, "accuracy_sd": acc_s,
            "balanced_accuracy": bacc_m, "balanced_accuracy_sd": bacc_s,
            "f1": f1_m, "f1_sd": f1_s,
        }


def cross_validate(
    df: pd.DataFrame,
    features: list[str],
    model: Pipeline,
    name: str,
    n_splits: int = 5,
    n_repeats: int = 4,
    seed: int = 0,
) -> CVResult:
    """Repeated stratified group k-fold, grouped by participant."""
    X_all = df[features].to_numpy(dtype=float)
    y = df["meta_label"].to_numpy(dtype=int)
    groups = df["participant"].to_numpy()

    n_groups = len(np.unique(groups))
    splits = min(n_splits, n_groups)
    if splits < 2:
        raise ValueError("need at least 2 participant groups to cross-validate")

    res = CVResult(name=name, n_features=len(features))
    from sklearn.base import clone

    for rep in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed + rep)
        for tr_idx, te_idx in cv.split(X_all, y, groups):
            if len(np.unique(y[te_idx])) < 2:
                continue  # AUC undefined on a single-class fold
            m = clone(model)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X_all[tr_idx], y[tr_idx])
                prob = m.predict_proba(X_all[te_idx])[:, 1]
                pred = m.predict(X_all[te_idx])
            res.auc.append(roc_auc_score(y[te_idx], prob))
            res.acc.append(accuracy_score(y[te_idx], pred))
            res.bacc.append(balanced_accuracy_score(y[te_idx], pred))
            res.f1.append(f1_score(y[te_idx], pred, zero_division=0))
    return res


def ablate_feature_groups(
    df: pd.DataFrame,
    model_name: str = "logreg_l2",
    **cv_kwargs,
) -> pd.DataFrame:
    """Score each feature group alone, and the full set, for comparison.

    The length-only row is the one to read first. Any group that fails to beat
    it is contributing nothing beyond sample size.
    """
    all_feats = feature_columns(df)
    model = make_models()[model_name]
    rows = []

    for group, cols in FEATURE_GROUPS.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        r = cross_validate(df, cols, model, f"{group}_only", **cv_kwargs)
        rows.append(r.summary())

    iu_cols = [c for c in all_feats if c.startswith("iu_")]
    if iu_cols:
        rows.append(cross_validate(
            df, iu_cols, model, "information_units_only", **cv_kwargs).summary())

    no_len = [c for c in all_feats if c not in LENGTH_FEATURES]
    rows.append(cross_validate(df, no_len, model, "all_minus_length", **cv_kwargs).summary())
    rows.append(cross_validate(df, all_feats, model, "all_features", **cv_kwargs).summary())

    out = pd.DataFrame(rows).sort_values("auc", ascending=False)
    return out.reset_index(drop=True)


def fit_and_explain(
    df: pd.DataFrame,
    features: list[str] | None = None,
    model_name: str = "logreg_l2",
    seed: int = 0,
) -> pd.DataFrame:
    """Fit on all data and report coefficients plus permutation importance.

    Fitting on everything is correct for interpretation and wrong for scoring,
    so this function deliberately returns no accuracy metric. Use
    ``cross_validate`` for that.
    """
    features = features or feature_columns(df)
    X = df[features].to_numpy(dtype=float)
    y = df["meta_label"].to_numpy(dtype=int)

    model = make_models()[model_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)

    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        effect = clf.coef_[0]
        label = "coefficient"
    else:
        effect = getattr(clf, "feature_importances_", np.zeros(len(features)))
        label = "impurity_importance"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(
            model, X, y, n_repeats=20, random_state=seed,
            scoring="roc_auc", n_jobs=1,
        )

    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    out = pd.DataFrame({
        "feature": features,
        "group": [group_of.get(f, "iu_detail" if f.startswith("iu_") else "other")
                  for f in features],
        label: effect,
        "perm_importance": perm.importances_mean,
        "perm_sd": perm.importances_std,
    })
    out["abs_effect"] = out[label].abs()
    # Permutation importance collapses to zero for every feature when the model
    # separates the classes perfectly, since permuting one column still leaves
    # the rest sufficient. Effect size breaks that tie so the ranking stays
    # informative instead of falling back to column order.
    return out.sort_values(
        ["perm_importance", "abs_effect"], ascending=False
    ).reset_index(drop=True)


def group_contrasts(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Per-feature group means with Cohen's d and a Mann-Whitney p-value.

    Reported alongside a Benjamini-Hochberg FDR correction, because a hundred
    features means a handful of spurious hits at p < 0.05 by construction.
    """
    from scipy import stats

    features = features or feature_columns(df)
    ad = df[df["meta_label"] == 1]
    hc = df[df["meta_label"] == 0]
    rows = []
    for f in features:
        a = ad[f].dropna().to_numpy(dtype=float)
        h = hc[f].dropna().to_numpy(dtype=float)
        if len(a) < 3 or len(h) < 3:
            continue
        na, nh = len(a), len(h)
        pooled = np.sqrt(
            ((na - 1) * a.var(ddof=1) + (nh - 1) * h.var(ddof=1)) / (na + nh - 2)
        )
        d = (a.mean() - h.mean()) / pooled if pooled > 0 else 0.0
        try:
            _, p = stats.mannwhitneyu(a, h, alternative="two-sided")
        except ValueError:
            p = 1.0
        rows.append({
            "feature": f, "mean_ad": a.mean(), "mean_control": h.mean(),
            "cohens_d": d, "p_value": p,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Non-finite p-values are excluded from the correction: one NaN otherwise
    # propagates through the cumulative minimum and voids the entire column,
    # which shows up as every feature being not-significant.
    out = out.sort_values("p_value", na_position="last").reset_index(drop=True)
    p = pd.to_numeric(out["p_value"], errors="coerce")
    ok = np.isfinite(p)
    m = int(ok.sum())
    out["p_fdr"] = np.nan
    if m > 0:
        vals = p[ok].to_numpy(dtype=float)
        out.loc[ok, "p_fdr"] = np.minimum.accumulate(
            (vals * m / (np.arange(m) + 1))[::-1]
        )[::-1].clip(0, 1)
    out["significant_fdr_05"] = out["p_fdr"].lt(0.05).fillna(False)
    return out.sort_values("cohens_d", key=np.abs, ascending=False).reset_index(drop=True)
