# Can you hear Alzheimer's in the way someone talks?

Alzheimer's disease affects language early on. People still speak fluently, but they say less. Instead of "the boy is taking a cookie from the jar" you might hear "he's getting that thing there". They pause more, repeat themselves and use fewer different words.

This project turns a written record of someone speaking into measurements of exactly those things, and then trains a simple model on them.

**One thing first: I don't have results on real patients yet.** The recordings of real patients are protected, and a student needs a supervisor to request them. So what you'll find here is the complete, tested tool and a set of made-up transcripts to run it on.

This is a research tool. It can't diagnose anyone.

## The test behind it

Doctors have used the same task for decades. They show you a drawing called the *Cookie Theft picture*: a boy on a wobbly stool steals cookies while the sink overflows behind his mother. Then they ask you to describe it.

It's a clever test, because everybody describes the same scene. You know what *should* be mentioned.

## How it works

**1. Read the transcript.** These come in a format called CHAT, full of little codes. `&uh` is a filler word, `(..)` is a pause, and `[/]` means the person repeated themselves. Other programs often throw the codes away. I count them first, since they're part of the evidence, and only then strip them out to get clean text.

**2. Measure.** I calculate seven groups of features:

| Group | For example |
|---|---|
| Length | how many words |
| Vocabulary | how many *different* words |
| Grammar | pronouns compared with nouns |
| Emptiness | words like "thing" and "stuff" |
| Stumbles | fillers, repeats, pauses |
| Content | how many of the picture's details were mentioned |
| Timing | words per minute |

**3. Train a model** to tell the two groups apart. Then I take groups of features away one at a time to see which ones matter.

## Three traps, and how I avoid them

**Talking less isn't the same as talking differently.** If patients say fewer words, a model could just count words and look clever. So I always train a second model that knows *only* the length. The real one has to beat it.

**Vocabulary shrinks as you talk.** The share of different words drops the longer you speak, because you repeat "the" and "and". So I use measures designed not to depend on length. One of them slides a window of fixed size over the text and averages the result.

**The same person on both sides.** Many people were recorded several times over the years. If one recording is used for training and another for testing, the model can recognise the *person* instead of the disease. I keep all recordings of a person on the same side.

## A second study, on public data

While real patient data is out of reach, there's a question I can work on with public records. One study claimed that US president Ronald Reagan's language declined during his years in office, long before his diagnosis. Another said this could be an illusion, because reporters had changed the way they asked questions.

The code separates the president's words from the reporters' and tests each measure with and without taking the questions into account. The plan is in [PRESIDENTIAL.md](PRESIDENTIAL.md).

## Try it yourself

```bash
git clone https://github.com/ralegionc/alzheimer-speech-markers
cd alzheimer-speech-markers
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m src.data.make_demo_corpus data/demo
python scripts/run_pipeline.py --corpus data/demo --out results/demo
```

This makes the fake transcripts and runs every step. You'll see a nearly perfect score. **Don't be impressed.** I wrote the differences into the fake data myself. It only shows that the parts work together.

On real data, other studies usually get a score of 0.80 to 0.88, where 0.5 is guessing and 1 is perfect. If I ever see more than 0.95, I'll look for a mistake first.

## What it can't do

- **It only knows this one picture.** The list of details to look for is written for the Cookie Theft drawing.
- **It looks for words, not meaning.** If someone describes a detail in an unusual way, it may miss it.
- **It works from text.** Listening to the sound itself would measure pauses better. I haven't built that.

## Finding your way around the code

| File | What it does |
|---|---|
| `src/data/chat_parser.py` | Reads the transcripts and their codes |
| `src/features/information_units.py` | Checks which picture details were mentioned |
| `src/features/linguistic.py` | All the other measurements |
| `src/models/evaluate.py` | Trains and tests fairly |
| `src/presidential/` | The study of presidents |
| `tests/` | Almost 100 checks |

Start with `chat_parser.py`. If the reading goes wrong, every number after it is wrong too.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) explains each choice, and [DATA_ACCESS.md](DATA_ACCESS.md) says how to request the real data.
