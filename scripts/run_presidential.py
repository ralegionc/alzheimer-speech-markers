"""Longitudinal analysis of presidential news conferences.

Typical use, with pages already saved or cached in data/raw/app:

    python scripts/run_presidential.py --cache data/raw/app --out results/presidential

To fetch from a manifest of URLs (reads the politeness rules in
src/presidential/fetch.py first):

    python scripts/run_presidential.py --manifest urls.txt \\
        --user-agent "my-project/0.1 (me@example.org)" --max-downloads 50

To build a manifest from a search-results page you saved in your browser:

    python scripts/run_presidential.py --from-saved-search search.html --print-urls
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.presidential.dataset import build_presidential_dataset  # noqa: E402
from src.presidential.discover import (  # noqa: E402
    discover, read_manifest as read_csv_manifest, write_manifest,
)
from src.presidential.fetch import (  # noqa: E402
    DEFAULT_USER_AGENT, discover_from_saved_search, fetch_documents,
    read_manifest,
)
from src.presidential.longitudinal import (  # noqa: E402
    add_context_covariates, compare_speakers, describe_confounds, fit_trends,
)


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/raw/app",
                    help="directory of saved/cached APP document pages")
    ap.add_argument("--out", default="results/presidential")
    ap.add_argument("--manifest", help="file of document URLs to fetch")
    ap.add_argument("--from-saved-search",
                    help="saved search-results HTML to extract document URLs from")
    ap.add_argument("--print-urls", action="store_true",
                    help="print discovered URLs and exit without fetching")
    ap.add_argument("--discover", nargs="+", metavar="PRESIDENT",
                    help="search the site for these presidents' news "
                         "conferences and write a manifest (e.g. reagan bush)")
    ap.add_argument("--manifest-csv", default="data/manifests/news_conferences.csv",
                    help="classified manifest written/read by --discover")
    ap.add_argument("--kinds", nargs="+", default=["solo"],
                    help="conference kinds to use: solo, joint_leader, "
                         "special_audience")
    ap.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    ap.add_argument("--max-downloads", type=int, default=None)
    ap.add_argument("--no-spacy", action="store_true")
    ap.add_argument("--min-words", type=int, default=500,
                    help="minimum presidential words per conference")
    ap.add_argument("--min-conferences", type=int, default=8,
                    help="minimum conferences per speaker to fit a trend")
    ap.add_argument("--reference", default=None,
                    help="speaker used as the reference in the interaction test")
    args = ap.parse_args()

    cache = _resolve(args.cache)
    outdir = _resolve(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 60)

    # --- optional discovery
    urls: list[str] = []
    manifest_csv = _resolve(args.manifest_csv)
    if args.discover:
        recs = []
        for who in args.discover:
            print(f"discovering {who} news conferences")
            recs.extend(discover(who, user_agent=args.user_agent))
        write_manifest(recs, manifest_csv)
        from collections import Counter
        print(f"  wrote {len(recs)} rows to {manifest_csv}")
        print(f"  kinds: {dict(Counter(r.kind for r in recs))}")
    if manifest_csv.exists() and not args.manifest:
        picked = read_csv_manifest(manifest_csv, kinds=set(args.kinds))
        urls += picked
        print(f"manifest: {len(picked)} conference(s) of kind "
              f"{', '.join(args.kinds)}")
    if args.from_saved_search:
        urls = discover_from_saved_search(_resolve(args.from_saved_search))
        print(f"discovered {len(urls)} document URLs")
        if args.print_urls:
            for u in urls:
                print(u)
            return 0
    if args.manifest:
        urls += read_manifest(_resolve(args.manifest))

    if urls:
        print(f"fetching up to {len(urls)} documents into {cache}")
        _, stats = fetch_documents(
            urls, cache_dir=cache, user_agent=args.user_agent,
            max_downloads=args.max_downloads,
        )
        print(f"  {stats}")

    if not cache.exists() or not any(cache.glob("*.html")):
        print(f"no saved pages in {cache}")
        print("Save APP document pages there, or pass --manifest / "
              "--from-saved-search. See src/presidential/fetch.py for the "
              "politeness rules before fetching.")
        return 1

    print(f"[1/5] parsing conferences from {cache}")
    df = build_presidential_dataset(
        cache, use_spacy=not args.no_spacy, min_president_words=args.min_words
    )
    df = add_context_covariates(df)
    df.to_csv(outdir / "conferences.csv", index=False)

    counts = df.groupby("speaker").size().sort_values(ascending=False)
    print(f"      {len(df)} conferences across {df['speaker'].nunique()} speaker(s)")
    for sp, n in counts.items():
        g = df[df["speaker"] == sp]
        print(f"        {sp:28} n={n:3d}  {g['conf_date'].min()} to {g['conf_date'].max()}")

    print("\n[2/5] do the interviewer-side variables themselves trend?")
    conf = describe_confounds(df)
    conf.to_csv(outdir / "confound_trends.csv", index=False)
    if not conf.empty:
        print(conf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if bool(conf["trends"].any()):
            print("      -> at least one context variable moves over time, so the")
            print("         controlled specifications below are the ones to trust.")
        else:
            print("      -> no context variable trends; raw and controlled specs")
            print("         should broadly agree.")

    print("\n[3/5] speaker-side trends under four specifications")
    trends = fit_trends(df, min_conferences=args.min_conferences)
    tf = trends.to_frame()
    tf.to_csv(outdir / "trends_by_spec.csv", index=False)
    if tf.empty:
        print("      no speaker had enough conferences to fit a trend")
        return 0

    rob = trends.robustness()
    rob.to_csv(outdir / "trend_robustness.csv", index=False)
    print(rob.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[4/5] between-speaker comparison (time x speaker interaction)")
    if df["speaker"].nunique() == 2:
        cmp_df = compare_speakers(df, reference=args.reference)
        cmp_df.to_csv(outdir / "speaker_comparison.csv", index=False)
        if not cmp_df.empty:
            print(cmp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
            n_sig = int(cmp_df["significant_fdr_05"].sum())
            print(f"      {n_sig}/{len(cmp_df)} features show a slope difference "
                  f"at FDR 0.05")
    else:
        print("      needs exactly 2 speakers; skipped")

    print("\n[5/5] done")
    print(f"wrote csv files to {outdir}")
    print("\nReading the robustness table: 'robust' means the trend held under")
    print("every specification including reporter controls. A feature significant")
    print("only under 'raw' is a context artifact, not a speaker finding.")
    print("\nThis is a case study of individual public figures. It cannot support")
    print("a diagnostic claim about anyone, and a trend is not a diagnosis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
