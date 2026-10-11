# Getting the real data

The code runs on synthetic data out of the box so you can develop against it
immediately, but every actual result needs DementiaBank. Start the access
request now: the transcripts sit behind controlled access, and nothing here is
publishable without them.

## Access levels

DementiaBank uses the three-tier scheme defined by NIH's Office of Data Science
Strategy (ODSS). Knowing which tier you need matters, because only the third
one gets you transcripts.

**1. Open access.** The documentation pages at <https://dementia.talkbank.org>
and the analysis tools at <https://talkbank.org> (CLAN, Chatter, Batchalign).
No account needed. Worth browsing early: the corpus documentation tells you the
participant counts, task protocol and transcription conventions before you have
any data, and Batchalign is useful if you later add the audio layer.

**2. Registration required.** Email plus a password, then confirm by email.

**3. Controlled access.** This is the tier the transcripts live behind, and the
requirements are stricter than "academic user":

- Access is granted to **established researchers**, not to individuals
  generally. You email <talkbank@andrew.cmu.edu> with a request in which you
  verify your institutional status and agree to the TalkBank Ground Rules at
  <https://talkbank.org/0share/index.html>.
- **Students do not request access for themselves.** An established researcher
  requests it on their behalf, and that access is granted for a specified period
  of **less than one year**.
- Access is administered through TalkBank AdminView
  (<https://sla2.talkbank.org/AdminView>).

### What this means practically

If you are a student or unaffiliated, the request has to come from a supervisor,
PI or faculty sponsor who can verify institutional status. That is the real
gate on this project, and it is a people problem rather than a technical one, so
start it before writing more code. Read the Ground Rules yourself regardless of
who files the request, since they bind whoever touches the data.

Drafts for both emails (the request itself, and the note asking a supervisor to
send it) are in [ACCESS_REQUEST.md](ACCESS_REQUEST.md).

The time-limited grant also has a planning consequence: the clock starts when
access is granted, not when you are ready. Have the pipeline working on demo
data first (it already does) so that the window is spent on analysis rather than
on debugging a parser.

## The Pitt corpus (the main target)

The Pitt corpus is the standard benchmark: roughly 550 Cookie Theft narratives
from about 100 probable-AD participants and 100 controls, many followed across
multiple annual visits. Transcripts are CHAT `.cha` files, and audio is
available for most of them.

Once you have access, download the English Pitt corpus and unpack transcripts
into `data/raw/Pitt/`, keeping the `Control/` and `Dementia/` subdirectories.
The parser globs recursively so the exact nesting does not matter, but note that
group labels are read from the `@ID` line inside each file, not from the folder
name.

Then:

```bash
python scripts/run_pipeline.py --corpus data/raw/Pitt --out results/pitt
```

### What to expect

Published transcript-only results on Pitt land around 0.80 to 0.88 AUC for
AD versus control. If you see 0.95+, you have a leak. Check participant
grouping first: the same speaker appears in multiple visit files, and splitting
by file instead of by person is the single most common way this benchmark gets
accidentally inflated.

`participant_id()` in `src/models/evaluate.py` parses the leading numeric block
of the filename, which matches the Pitt `NNN-V.cha` convention. **Verify this
against the filenames you actually receive** before trusting any score, since
the whole evaluation depends on it.

## ADReSS / ADReSSo challenge sets (the fair comparison)

The ADReSS (2020) and ADReSSo (2021) challenge sets are drawn from the same
source material but **matched on age and sex**, and balanced by class. That
matters: on raw Pitt, the AD group is older, so a model can partly ride
demographic confounds. The matched sets remove that, which makes them the
honest benchmark and the one to report.

They also come with published baselines and leaderboard results, so you learn
immediately whether your numbers are good or merely fine. ADReSSo additionally
includes a disease-progression regression task.

Available through DementiaBank once you have access. Same download and the same
pipeline invocation.

## Things worth checking before you model anything

- **Age and education balance.** Compute the group difference. If it exists,
  either use the matched ADReSS set or include age and education as covariates
  and report both the adjusted and unadjusted results.
- **Interviewer effect.** The investigator's prompting differs between
  sessions, and more prompting means shorter participant turns. The parser
  keeps `INV` utterances separate; count them per file and check whether prompt
  count differs by group. If it does, it is a confound, not a feature.
- **Transcription conventions.** Annotation density varies between
  transcribers. If disfluency features carry the entire model, verify they are
  not tracking who transcribed the file.
- **Audio.** `librosa` and `soundfile` are installed for the acoustic layer
  (pause duration from the signal, voice quality, MFCCs). Signal-derived pause
  timing is more reliable than transcript pause markers, which depend on
  transcriber judgement.

## Ethics and handling

The TalkBank Ground Rules are a real obligation, not a formality, and they
bind you personally even when a supervisor filed the access request. Do not
redistribute transcripts or audio, do not commit them to git, and do not post
excerpts in papers or repos beyond what the Ground Rules permit. `.gitignore`
already excludes `data/raw/`; keep it that way.

These are recordings of people with dementia, collected for research. A model
trained here is a research instrument, not a diagnostic. Any framing that
suggests otherwise is both wrong and harmful.
