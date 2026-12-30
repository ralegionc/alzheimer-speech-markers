# Results: Reagan's press conferences, 1981-1988

First run on real transcripts. Everything below comes from public American
Presidency Project records; nothing here uses clinical data.

**This is a case study of two public figures. It cannot support a diagnostic
claim about anyone, and a language trend is not a diagnosis.**

## What was analysed

136 solo news conferences downloaded, 134 usable after dropping two with no
date or under 500 spontaneous words.

| | conferences | span | mean prepared | mean spontaneous | mean questions |
|---|---|---|---|---|---|
| Reagan | 46 | Jan 1981 - Dec 1988 | 490 words | 3,235 words | 32.3 |
| Bush | 88 | Jan 1989 - Aug 1992 | - | - | - |

Joint conferences with foreign leaders (46 for Bush) and special-audience
conferences (6) were excluded as not comparable. Prepared opening statements
were separated out and excluded from the language features.

## 1. The reporters' behaviour did change

This is Beckmann's (2024) objection, and on Reagan's conferences it is real:

| variable | slope/year | p |
|---|---|---|
| questions per conference | **+1.10** | 0.029 |
| spontaneous words per conference | **-75.6** | 0.005 |
| prepared statement share | **+0.008** | 0.016 |
| topic drift | **+0.017** | 0.043 |
| total question words | +25.0 | 0.172 |
| mean question length | -0.85 | 0.118 |

Reagan faced more questions each year and said measurably less, roughly 600
fewer spontaneous words across two terms. So any uncontrolled trend in a
vocabulary count over this period is confounded, exactly as the critique says.

Note the mechanism differs from the one proposed. Mean question *length* did not
change; question *count* rose, compressing each answer. The covariates that
matter are therefore question count and answer length, not question length.

## 2. The length control decides the answer

The central measure in dispute is distinct words per conference. Vocabulary
counts grow **sublinearly** with sample size (Heaps' law), and the two are
almost collinear here: r = 0.92 for Reagan, r = 0.98 for Bush. A linear control
is mis-specified and leaves part of the length effect uncorrected.

Distinct words per conference, slope per year:

| control | Reagan | Bush |
|---|---|---|
| none (raw) | **-23.0** (p<0.0001) | -20.9 (p=0.27) |
| linear answer length | **-9.89** (p=0.0001) | **-9.56** (p=0.020) |
| **log answer length** | **-9.44** (p=0.0001) | +2.48 (p=0.60) |
| full model (log + reporter + topic) | **-10.26** (p=0.0001) | +3.27 (p=0.47) |

Reagan's decline is unmoved by the choice. Bush's **reverses sign and
disappears**: his apparent decline was an artifact of controlling length
linearly.

The between-speaker test follows the same pattern:

| control | Bush slope | Reagan - Bush | p | p after FDR |
|---|---|---|---|---|
| linear answer length | -9.38 | +0.007 | 0.9988 | - |
| **log answer length** | +1.34 | **-14.20** | **0.0067** | 0.0875 |

Under the linear specification the two presidents look identical and the
published contrast evaporates. Under the correct one, Bush is flat and Reagan
declines about 14 words per year faster.

**How significant depends on how you count the test.** Distinct-word count is
the measure the 2015 paper reported, so as a pre-specified replication the
unadjusted p = 0.0067 is the relevant number and it passes. As one of thirteen
features swept at once, it does not survive Benjamini-Hochberg correction
(p = 0.0875), and the pipeline reports 0/13 significant at FDR 0.05.

Both are stated because both are true. Treating it as a replication of a named
prior measure is defensible; quietly picking the unadjusted p after looking at
all thirteen would not be. Nothing else in the sweep comes close
(idea density p = 0.027 unadjusted, 0.175 corrected).

Both specifications are now reported side by side in `trend_robustness.csv`
(`+length_linear` and `+length`) so this is visible rather than a choice buried
in code.

## 3. Headline

**Berisha et al. (2015) replicates, and survives the confound objection.**
Reagan's distinct-word count fell across his presidency (-10.3 words/year fully
controlled, p = 0.0001), the fall holds under every specification including
answer length, question count, question volume, topic drift and
prepared-statement length, and Bush shows no comparable trend (+3.3/year,
p = 0.47). The between-speaker difference is significant as a pre-specified test
and marginal as part of a thirteen-feature sweep, as set out above.

Five of Reagan's features are robust across all five specifications:
distinct-word count, Brunét's W, idea density, light-verb rate and
pronoun-to-noun ratio. Bush has none.

**Beckmann (2024) is right about the confound and wrong about the conclusion.**
Reporter behaviour genuinely shifted, so the objection was well founded. It just
does not account for the effect once modelled.

## 4. The caveat that matters

**Length-robust diversity shows nothing.** MATTR, which measures diversity
within a moving 50-word window, is flat for both men under every control
(Reagan -0.0009, p=0.17; Bush -0.0017, p=0.14). Honoré's R is marginal for
Reagan at best (p=0.054 raw).

So the finding is narrower than "his vocabulary shrank". At a given amount of
speech, Reagan used fewer *distinct* words per conference, while his *local*
diversity stayed intact. That is consistent with a narrower global repertoire
reused across a conference rather than reduced moment-to-moment variety. Any
claim beyond that is not supported by these measures.

**One feature runs the wrong way.** Reagan's propositional idea density *rose*
(+0.0023/year, robust across specifications). Declining idea density is the
better-established marker in this literature, so this is a counter-signal and is
reported rather than dropped.

Consistent with the hypothesis: light-verb rate and pronoun-to-noun ratio both
rose robustly. Against it: idea density rose, MATTR flat.

## 5. Other limitations

- **n = 2.** No method fixes that. Two men, different terms, different eras.
- **Unequal windows.** Reagan is observed over 8 years, Bush over 3.6. Slopes
  are per year, but Bush's is estimated over half the span.
- **Press conferences are not a controlled task**, and `topic_drift` cannot
  separate new subjects from new words for old subjects.
- **Transcription is not neutral.** APP transcripts are edited, and disfluency
  measures may track convention rather than speech.
- **Frequency fell.** Reagan held 6-8 conferences a year early and 3-4 late. A
  changing event rate is itself a context change the covariates only partly
  capture.

## Reproducing

```bash
python scripts/run_presidential.py --discover reagan bush \
    --user-agent "yourproject/0.1 (you@example.org)"
python scripts/run_presidential.py --cache data/raw/app --out results/presidential
```

## References

- Berisha, V., Wang, S., LaCross, A., & Liss, J. (2015). Tracking discourse
  complexity preceding Alzheimer's disease diagnosis. *Journal of Alzheimer's
  Disease*, 45(3), 959-963. <https://pubmed.ncbi.nlm.nih.gov/25633673/>
- Beckmann, M. N. (2024). Did Reagan Decline? *Journal of Alzheimer's Disease*.
  <https://pubmed.ncbi.nlm.nih.gov/39302363/>
