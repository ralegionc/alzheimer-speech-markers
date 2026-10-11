# The presidential press conference track

A second study built on the same feature layer, using data that needs no access
agreement at all.

## The question

Berisha et al. (2015) analysed Ronald Reagan's unscripted press conferences
against George H.W. Bush's over comparable material. They reported that
Reagan's unique-word count declined and his filler and non-specific-noun use
rose across his two terms, with no such trend for Bush, beginning roughly six
years before his 1994 Alzheimer's diagnosis.

Beckmann (2024) revisited it and argued the unique-word decline may be
spurious: an artifact of changes in how reporters questioned Reagan rather than
a change in Reagan.

That dispute is unresolved, it is about methodology rather than access, and it
runs on transcripts that anyone can read. For a project without institutional
data access, that combination is unusually favourable.

## Why the existing code already fits

The critique is an interviewer-confound argument, which is the same failure mode
flagged in [DATA_ACCESS.md](DATA_ACCESS.md) for the Pitt corpus and the reason
the CHAT parser always kept interviewer turns separate. So the pipeline was
already shaped for this:

- `src/presidential/parse.py` separates the President, the reporters, and third
  parties such as press secretaries, and merges multi-paragraph answers into
  single turns.
- `PressConference.to_transcript()` converts to the same `Transcript` object the
  Cookie Theft code uses, so the whole feature layer applies unchanged. Content
  units are suppressed, since that inventory is specific to the picture task.
- `src/presidential/longitudinal.py` fits every feature against time under four
  nested specifications and reports all of them.

## The four specifications

| Spec | Controls | What it tells you |
|---|---|---|
| `raw` | none | the trend as originally reported |
| `+length` | answer words | whether it was a counting artifact |
| `+reporter` | answer words, question words, question count | whether Beckmann's objection holds |
| `+topic` | adds lexical drift from the first conference | whether subject matter explains it |

A trend surviving all four is a claim about the speaker. One that dies at
`+length` was arithmetic. One that dies at `+reporter` is the critique
confirmed. Reporting only the specification that agrees with you is how this
dispute stayed open, so `trend_robustness.csv` always shows which specs survived.

`describe_confounds()` tests Beckmann's claim directly by asking whether the
reporter-side variables trend at all. If question length moves across a term,
every speaker-side measure correlated with it is suspect until controlled.

## Validation: the pipeline is tested against known ground truth

`src/presidential/make_demo_pages.py` generates two synthetic speakers:

- **Genuine Decline**: vocabulary really narrows, reporters stay constant.
- **Spurious Decline**: the speaker never changes; reporters' questions lengthen,
  answers shorten, and raw unique-word counts fall as a pure artifact.

`tests/test_presidential.py` asserts that the spurious trend is **not** reported
as robust and the genuine one **is**. That is the test worth keeping: it checks
the analysis reaches the right conclusion, not merely that it runs.

Observed on the synthetic set, which is the behaviour you want:

- Spurious `n_unique_words`: significant raw, gone under length control.
- Spurious `honore_r`: p < 0.0001 raw, p = 0.98 controlled.
- Spurious `mattr_50`: never significant, because it is length-robust by
  construction and the artifact was a length effect.
- Genuine `mattr_50` and `indefinite_rate`: significant under all four specs.

## Getting the data

Transcripts are at the American Presidency Project (presidency.ucsb.edu), which
holds every presidential news conference as a public record.

**Read this before running the fetcher.** That site's robots.txt blocks named AI
crawlers outright, including ClaudeBot, GPTBot and CCBot, while setting
`Crawl-delay: 10` for everything else and leaving `/documents/` allowed. The
fetcher is written for the second case and enforces it:

- It refuses to run with a placeholder user agent. Put your project name and a
  contact address in it.
- It refuses a browser user-agent string outright. Disguising an automated
  client to evade a stated block is the thing the operators asked people not to
  do, and the code will not do it.
- It refuses a delay below 10 seconds, caches every page, and never refetches.
- `--max-downloads` lets you gather a large collection across sessions instead
  of in one burst.

**The offline path needs no network.** Save pages from your browser into
`data/raw/app/` and the parser reads them directly. For discovery, run the
advanced search in your browser (filter by president and the news-conference
category, raise items-per-page), save the results page, then:

```bash
python scripts/run_presidential.py --from-saved-search search.html --print-urls
```

That keeps searching in your browser, where it is unambiguously fine, and leaves
the tool fetching only the documents you chose.

## Run it

```bash
python -m src.presidential.make_demo_pages data/demo_app
python tests/test_presidential.py
python scripts/run_presidential.py --cache data/demo_app --out results/presidential_demo
```

Then on real pages:

```bash
python scripts/run_presidential.py --cache data/raw/app --out results/presidential
```

## Limitations, stated plainly

- **Two speakers is a case study.** No amount of method fixes n=2. This cannot
  support a diagnostic claim about anyone, and a significant slope in one person
  is not evidence of disease.
- **Press conferences are not a controlled task.** Topic, stakes, preparation,
  and hostility all vary, and `topic_drift` is a crude proxy that cannot
  separate new subjects from new words for old subjects.
- **Scripted versus unscripted matters.** Only spontaneous exchanges are
  comparable; prepared openings should ideally be excluded, and currently are
  not separated from the rest of the President's turns.
- **Transcription is not neutral.** APP transcripts are edited to varying
  degrees across decades, and disfluency measures in particular may track
  transcription convention rather than speech.
- **A negative result is the likely one, and is worth having.** If the trend
  does not survive reporter controls, that is a real contribution to an open
  dispute.

## References

- Berisha, V., Wang, S., LaCross, A., & Liss, J. (2015). Tracking discourse
  complexity preceding Alzheimer's disease diagnosis. *Journal of Alzheimer's
  Disease*, 45(3), 959-963. <https://pubmed.ncbi.nlm.nih.gov/25633673/>
- Beckmann, M. N. (2024). Did Reagan Decline? *Journal of Alzheimer's Disease*.
  <https://pubmed.ncbi.nlm.nih.gov/39302363/>
