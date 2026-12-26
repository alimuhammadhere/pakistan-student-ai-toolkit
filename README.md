# Pakistan Student AI Toolkit

[![tests](https://github.com/alimuhammadhere/pakistan-student-ai-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/alimuhammadhere/pakistan-student-ai-toolkit/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)

Offline, zero-dependency AI tools for students who have a basic laptop, low
bandwidth, and no money for paid AI subscriptions. Built by Ali Muhammad, a
BSc Computer Science student at SZABIST University, Islamabad.

Everything here runs locally with the Python standard library. No API keys,
no model downloads, no uploading your notes anywhere.

## The problem

Students in Pakistan, and in many other countries, are told to use AI tools
that need fast internet, a foreign payment card, or both. Hostel Wi-Fi drops,
load shedding cuts power, and a semester of lecture notes still has to be
revised the night before an exam. This toolkit builds the useful parts of AI
(text summarization first, more tools in the backlog) in a form that works
offline on modest hardware and that students can read, test and improve
themselves.

## Who it helps

- Students revising long lecture notes before exams
- Students who write notes in English, Roman Urdu, or a mix of both
- Anyone learning how AI methods like TF-IDF actually work, from readable code

## Tool 1: study-notes summarizer (v0.1)

An extractive summarizer: it picks the most informative sentences from your
own notes and returns them in their original order, with keywords and a
reading-time estimate. It never invents text.

### Run it without installing

```bash
git clone https://github.com/alimuhammadhere/pakistan-student-ai-toolkit.git
cd pakistan-student-ai-toolkit
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit examples/study-notes-example.md --sentences 3
```

Verified output on the included example notes:

```text
Summary:
- Photosynthesis is the process by which green plants make glucose from carbon dioxide and water using sunlight.
- Chlorophyll in the leaves absorbs sunlight, mainly blue and red light, and this energy drives the photosynthesis reaction.
- Scientists measure photosynthesis by tracking oxygen production or carbon dioxide uptake over time.

Keywords: photosynthesis, carbon, dioxide, sunlight, water, stomata, energy, glucose
Original notes: 177 words, 10 sentences, about 1 min to read.
```

### Summarize your own notes

```bash
# From a .txt or .md file
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit my-notes.md --sentences 5

# From stdin
cat my-notes.txt | PYTHONPATH=src python3 -m pakistan_student_ai_toolkit --sentences 5

# JSON output for scripts
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit my-notes.md --format json
```

Roman Urdu notes work too. Verified output on
`examples/roman-urdu-notes-example.txt` with `--sentences 2`:

```text
Summary:
- Barish ka pani store karne se ghar aur hostel dono ka pani ka kharcha kam ho sakta hai.
- Agar har student roz thora pani bachaye to poori building ka pani zyada dair chal sakta hai.

Keywords: pani, hostel, bachana, bachane, bachaye, balti, band, bara
Original notes: 104 words, 7 sentences, about 1 min to read.
```

### Install as a command (optional)

```bash
pip install .
pakistan-student-ai my-notes.md --sentences 5
```

Requires Python 3.10 or newer. There are no third-party dependencies.


## Tool 2: deadline risk predictor (v0.2)

Students miss assignments because they start too late, and a plain to-do
list does not warn which deadline is actually at risk. This tool estimates
the probability that an assignment will be late from four things you enter
locally: days left, estimated hours, percent done, and past late
submissions. Nothing leaves your machine.

With at least 8 past assignments covering both late and on-time outcomes,
it trains a logistic regression (implemented from scratch: standardised
features, batch gradient descent, L2 regularisation) on your own history.
With less history it refuses to pretend and uses a transparent rule based
on hours of work remaining per day, and says so in the output.

Verified output, trained on `examples/deadline-history-example.csv`
(synthetic example data, labelled as such; replace it with your own log):

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit deadline \
  --days-left 1 --estimated-hours 8 --percent-done 10 --past-late 2 \
  --history examples/deadline-history-example.csv
```

```text
Late risk: 97% (high)
Model: logistic-regression (16 past assignments)
Trained on your 16 past assignments. The biggest factor here is days left before the deadline, which pushes the risk up most for this assignment.
```

Verified output with no history (rule fallback):

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit deadline \
  --days-left 7 --estimated-hours 3 --percent-done 60
```

```text
Late risk: 12% (low)
Model: rule-fallback (0 past assignments)
Not enough history to train a model yet (0 past assignments, need at least 8 with both late and on-time outcomes), so a transparent rule was used: about 1.2 hours of work remain over 7 days left. The biggest factor is percent already done.
```

Your own history CSV needs this header:
`days_left,estimated_hours,percent_done,past_late_submissions,late`
with `late` as 1/0, true/false or yes/no. `--format json` is supported.

### Deadline predictor limitations

- It learns only from the history you give it. A small or biased log
  (for example only recording assignments you remember) gives a biased
  estimate. The 8-row minimum is a floor, not a guarantee of quality.
- The example history is synthetic and must not be treated as real
  student data. No accuracy percentage is claimed; the tests check that
  the model separates clearly-labelled synthetic high-risk and low-risk
  fixtures, that probabilities stay in [0, 1], and that the fallback and
  explanation behave as documented.
- It is a planning aid: a high score means start now or shrink the scope.
  It does not predict grades and must not be used to judge students.

## How the AI works

The summarizer is TF-IDF, implemented from scratch in
`src/pakistan_student_ai_toolkit/summarizer.py`:

1. Notes are cleaned (Markdown headings, bullets and links are handled) and
   split into sentences. Duplicate sentences are removed.
2. Each sentence becomes a TF-IDF vector over its content words. English and
   Roman Urdu stopwords (the, and, hai, ki, mein, aur, ...) are removed first.
3. A document centroid is built from topic terms that recur across sentences.
   Each sentence is scored by cosine similarity to that centroid, so
   sentences closest to the overall topic win and an off-topic sentence full
   of rare words does not.
4. The top sentences are returned in their original order. Keywords are the
   terms with the highest document-frequency-weighted IDF score.

## Limitations, stated plainly

- This is extractive, not generative. It selects your sentences; it cannot
  rewrite, explain or answer questions.
- Summary quality depends on your notes. Vague or copied notes produce a
  vague summary. Short notes (under about 5 sentences) are returned almost
  as-is because there is little to compress.
- There is no stemming yet, so word variants such as bachana, bachane and
  bachaye count as separate keywords.
- Sentence splitting is punctuation-based, so abbreviations like `Dr.` can
  split a sentence early. This is a known good-first-issue.
- No accuracy percentage is claimed. The tests check behaviour on labelled
  fixtures, not real-world summary quality.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

31 tests cover tokenization, deadline-risk training, rule fallback, explanations,, English and Roman Urdu stopwords, TF-IDF
ranking, original-order output, empty and short input, Markdown handling and
both CLIs in text and JSON modes.

## Roadmap

`BACKLOG.md` lists 14 flagship builds, one shippable slice per day, mixing
Pakistan, USA and global problems: deadline-risk prediction, grade
early-warning, student-debt planning, misinformation claim-checking, air
quality alerts, load-shedding forecasting, disaster preparedness, food waste
reduction, an accessibility reader, small-business document triage, Roman
Urdu classification, exam topic clustering, heat risk alerts and a study
schedule optimizer. Each item states its region, AI method, limitations and
acceptance tests before any code is written.

## Contributing

See `CONTRIBUTING.md`. Short version: tests required, zero dependencies,
honest data, no invented metrics, no private data, no medical diagnosis.

## License

MIT. See `LICENSE`.

## Author

Ali Muhammad, BSc Computer Science, SZABIST University, Islamabad.
GitHub: https://github.com/alimuhammadhere
