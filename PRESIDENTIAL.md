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
| `+topic` | adds lexical drift and prepared-statement length | whether subject matter or format explains it |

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

### Finding them

The advanced search takes a president id and a category id, both read from the
search form's own `select` elements rather than guessed:

    /advanced-search?person2=200296&category2[]=73&items_per_page=100&page=0

Category 73 is "News Conferences". Reagan is 200296 and George H.W. Bush is
200297. The Reagan query returns exactly 46 conferences, matching the count the
published analyses use, which is a useful check that the filter is right.

```bash
python scripts/run_presidential.py --discover reagan bush \
    --user-agent "yourproject/0.1 (you@example.org)"
```

That writes `data/manifests/news_conferences.csv` with every conference
classified, because not all of them are comparable:

| kind | what it is | used |
|---|---|---|
| `solo` | the President alone before the usual press corps | yes |
| `joint_leader` | held with a foreign head of state or government | no |
| `special_audience` | regional reporters, foreign journalists, editors | no |

Pooling these would be a mistake. A joint conference has two principals, often
interpreters, and questions split between delegations. A special-audience
conference has the President alone but facing an unusual question pool, and the
question side is exactly what the analysis controls for. Only `solo` is used by
default, and `--kinds` overrides that, so the choice stays visible rather than
buried in a download script.

For Reagan and Bush this yields 46 and 90 comparable conferences respectively,
out of 46 and 142 total.

### Fetching them politely

**Read this before running the fetcher.** That site's robots.txt blocks named AI
crawlers outright, including ClaudeBot, GPTBot and CCBot, while setting
`Crawl-delay: 10` for everything else and leaving `/documents/` allowed. The
fetcher is written for the second case and enforces it:

- It refuses to run with a placeholder user agent. Put your project name and a
  contact address or repository URL in it.
- It refuses a browser user-agent string outright. Disguising an automated
  client to evade a stated block is the thing the operators asked people not to
  do, and the code will not do it.
- It refuses a delay below 10 seconds, caches every page, and never refetches.
- `--max-downloads` lets you gather a large collection across sessions instead
  of in one burst.

At the required delay, 136 conferences take about 23 minutes.

**The offline path needs no network.** Save pages from your browser into
`data/raw/app/` and the parser reads them directly. For discovery without any
automated search, save a results page from your browser and run
`--from-saved-search search.html --print-urls`.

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

## Prepared statements

Most press conferences open with the President reading a prepared statement.
That is written text delivered aloud, frequently drafted by staff, so its
vocabulary and fluency say nothing about the speaker's spontaneous language.
Leaving it in does not just add noise: the length and frequency of prepared
openings changed over Reagan's terms, which would build a confound directly into
the outcome variable, where no covariate can reach it.

So the parser labels every presidential turn `opening` or `qa`:

- **Structural rule, used first:** everything before the first reporter question
  is prepared remarks. This is the reliable cue and it needs no wording match.
- **Spoken handoff, as a fallback:** phrases such as "I will take your
  questions" or "we will start the questions" close the opening for whatever
  follows. The sentence containing the handoff stays in the prepared remarks,
  where it was spoken.

`to_transcript()` returns spontaneous answers only by default, so the feature
layer never sees the statement. Reporter turns are always kept, because the
covariates need the question side. Pass `segment=None` for the whole conference
or `segment=OPENING` to study the statements themselves.

The excluded material is not thrown away. `opening_words`, `opening_share` and
`total_president_words` go into the table as covariates, so a change in how much
was read aloud shows up as a measured context variable rather than hiding inside
the outcome.

On the cached Eisenhower conference used in the tests, this splits 2,547
presidential words into 409 prepared and 2,138 spontaneous. Sixteen percent of
that conference was prepared text that would otherwise have been scored as the
speaker's own language.

The minimum-length filter counts spontaneous words too. A conference that is a
long statement followed by three questions would otherwise pass on statement
length and then produce unstable rate features from very little real speech.

## Results on the real transcripts

Run on 134 conferences (Reagan 46, Bush 88). Full write-up in
[docs/PRESIDENTIAL_RESULTS.md](docs/PRESIDENTIAL_RESULTS.md).

In short: Reagan's distinct-word count declines and survives every control,
Bush's does not, and the published contrast replicates. Beckmann's confound is
real (Reagan faced more questions and said less each year) but does not account
for the effect. The decisive methodological point is that vocabulary counts grow
sublinearly with length, so controlling length linearly is mis-specified: under
a linear control Bush appears to decline at Reagan's rate and the contrast
vanishes, while under a log control Bush is flat. The length-robust diversity
measure (MATTR) is flat for both men, so the finding is narrower than
"his vocabulary shrank".

## Limitations, stated plainly

- **Two speakers is a case study.** No amount of method fixes n=2. This cannot
  support a diagnostic claim about anyone, and a significant slope in one person
  is not evidence of disease.
- **Press conferences are not a controlled task.** Topic, stakes, preparation,
  and hostility all vary, and `topic_drift` is a crude proxy that cannot
  separate new subjects from new words for old subjects.
- **Scripted versus unscripted matters**, and is now handled: prepared opening
  statements are separated from spontaneous answers and excluded from the
  features by default. See "Prepared statements" below. What remains is that a
  president may still read quoted material mid-answer, which is not detected.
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
