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

## Tool 3: grade early-warning forecaster (v0.3)

Students find out they are failing a course when it is too late to recover,
which wastes tuition money and whole semesters. This tool takes the scores
you already have, in the order they happened, and answers two questions
locally: are my scores rising or falling, and what average do I need on the
remaining work to reach my target final grade? It works for students in
Pakistan, the USA and anywhere else a course is graded in percentages.

The trend is ordinary least-squares linear regression implemented from
scratch, with a rough uncertainty range from the fit residuals. The
recovery number is exact arithmetic: a required average above 100% is
reported as impossible (with the highest final still reachable), and at or
below 0% as already secured. With fewer than 3 scores it refuses to
forecast a trend and says so, while still showing the exact arithmetic.

Verified output on `examples/grade-scores-example.csv` (synthetic example
data, labelled as such; replace it with your own scores):

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit grade \
  --csv examples/grade-scores-example.csv --target 75
```

```text
Warning level: watch
So far: 70.8% average over 60% of the course (42.4 points banked).
Trend: -5.9 points per assessment (R² 1.00); next assessment forecast 58% (rough range 58-59%).
Projected final if the trend continues: 65.8%
To reach 75%: average 81.4% on the remaining 40% (reachable).
Your weighted average so far is 70.8%. Your scores are falling by about 5.9 points per assessment; if that continues, the next assessment lands near 58%. To reach 75%, you need to average 81.4% on the remaining 40% of the course.
```

Or pass scores directly. Weights are each assessment's share of the final
grade in percent; without `--weights` the scores are assumed to split the
whole course equally, so pass real weights when work is still to come:

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit grade \
  --scores 82,76,71,64 --weights 10,10,15,25 --target 75
```

`--format json` is supported. Your own CSV needs the header
`assessment,score,weight`, rows in chronological order.

### Grade forecaster limitations

- A straight-line trend is a simplification. Scores jump around for real
  reasons (a harder midterm, illness, a topic you already knew), and the
  uncertainty range is a rough residual-based band, not a guarantee.
- The projected final assumes the remaining work, as one block, scores at
  the next-assessment trend level. It does not model each remaining
  assessment separately, dropped lowest scores, curves or extra credit.
- Weights must be the real shares from your course outline. Wrong weights
  give an exactly computed answer to the wrong question.
- It is an early-warning planning aid, not a judgement and not a promise.
  An "at-risk" result means talk to your teacher early, while options
  still exist. No accuracy percentage is claimed; the tests check the
  regression against known fixtures, the required-average math against
  hand-checked cases, and that fewer than 3 scores returns an explicit
  not-enough-data result.


## Tool 4: student debt and study-cost planner (v0.4)

Student debt is a flagship burden in the USA, and instalment plans for
laptops, courses and tuition are common everywhere, yet students often
sign without seeing the total repayment cost. This tool shows it plainly,
locally, from numbers you enter: how long repayment takes, how much is
interest, and what paying a little extra each month actually saves.

The engine is exact amortization with cent-level rounding (Python
`Decimal`), the way a lender statement rounds, plus a deterministic
scenario search that ranks extra-payment strategies by total interest.
If your payment does not cover the first month's interest, it says so
explicitly instead of pretending the loan clears. It is an educational
calculator, **not personalised financial advice**.

Verified output:

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit debt \
  --principal 20000 --annual-rate 6.5 --monthly-payment 250 \
  --compare-extra 0,50,100,200
```

```text
Paying 250.00 a month clears 20000.00 at 6.5% a year in 106 payments (8 years 10 months). You repay 26285.73 in total, of which 6285.73 is interest.
Strategies, ranked by total interest (lowest first):
- +200.00 a month: 51 months, interest 2942.31 (saves 3343.42 and 55 months vs base)
- +100.00 a month: 69 months, interest 3996.81 (saves 2288.92 and 37 months vs base)
- +50.00 a month: 83 months, interest 4880.92 (saves 1404.81 and 23 months vs base)
- base payment: 106 months, interest 6285.73 (saves 0.00 and 0 months vs base)
Educational estimate only, not financial advice. It assumes a fixed rate compounded monthly, end-of-month payments, and no fees, taxes, grace periods or forgiveness programmes. Check your official loan terms before deciding.
```

Other modes: `--term-months 120` instead of a payment works out the
required monthly payment; `--extra-monthly` and `--lump-sums 6:500,18:1000`
model extra and one-off payments; `--format json` is supported. Amounts
are in whatever currency you enter; the math is currency-neutral.

### Debt planner limitations

- Fixed rate, monthly compounding, end-of-month payments only. No fees,
  taxes, grace periods, variable rates, income-driven repayment or
  forgiveness programmes, all of which real loans (especially US federal
  loans) may have. Check your official loan terms before deciding.
- It compares strategies you specify; it does not know your income,
  other debts or goals, and must not be treated as financial advice.
- Tests check the amortization against hand-computed fixtures to the
  cent, the payment-below-interest flag, and deterministic strategy
  ranking. No lender data is bundled and nothing leaves your machine.


## Tool 5: misinformation claim-check helper (v0.5)

Viral claims spread faster than corrections, in Pakistan, the USA and
everywhere else, and students share posts before checking the evidence.
This tool is a pause button, not a judge: it **never decides whether a
claim is correct**. It scores the *writing style* of a post for signals
that commonly travel with unverified forwards (sensational wording,
absolute claims, emotional loading, urgency pressure, anonymous
authority, a missing source, unsourced numbers, shouting punctuation or
capitals, no date), shows which signals fired with the exact evidence,
and turns each into a concrete verification step.

The scorer is Bernoulli Naive Bayes implemented from scratch (Laplace
smoothing, log-space scoring) over those ten signals, trained on a small
synthetic example set bundled in the code and labelled as such. You can
retrain it on your own labelled examples with `--train-csv` (header
`text,label`, labels `higher_risk_style` / `lower_risk_style`); the file
never leaves your machine. The reported score is capped at 1-99% because
a small training set cannot support certainty.

Verified output:

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit claim \
  --text "SHOCKING secret they don't want you to know!! Share before they delete this, 100% guaranteed, forward to everyone!!!"
```

```text
Style risk: 99% (high)
Signals found:
- sensational_wording: shocking, secret
- absolute_claims: everyone, 100%, guaranteed
- urgency_pressure: share before, forward to everyone, before they delete
- anonymous_authority: they don't want you to know
- missing_source: no link or named source in the text
- numbers_without_source: 100%
- excessive_punctuation: repeated ! or ? punctuation
- no_date_given: no date or year in the text
Before sharing, verify:
- Sensational wording is doing persuasion work. Find the original report and read what it actually says, without the headline spin.
- Absolute claims (always/never/everyone) rarely survive checking. Look for exceptions and for how the claim was measured.
- Urgency to forward is a pressure tactic. Nothing needs sharing before it is checked; verify first, share later if it holds up.
- Authority is claimed without a name. Ask: which person, study or institution, exactly, and where can it be read?
- No source is named. Search the exact claim wording and see whether any identifiable outlet or institution reports it.
- Numbers are quoted with no source. Find where the figure came from, what it counted, and over what period.
- Heavy punctuation is a style marker of forwarded posts. Treat the post as unverified until a source is found.
- No date is given. Old photos and posts recirculate as new; check when this first appeared.
- Search the claim's exact wording in quotes, check the date and the original author, and look for the same report from an identifiable source before sharing.
Style check only: this score does not decide whether the claim is correct. It flags wording patterns that often travel with unverified posts so you can pause and check the evidence before sharing.
```

A sourced, dated, neutrally worded statement scores 1% (low) with no
signals found, and still gets the search-the-exact-wording prompt.
`--file` and stdin input and `--format json` are supported.

### Claim-check limitations

- Style is not evidence. A calmly written post with a link can still be
  wrong, and a sensational post can still turn out to be right. Only
  checking the underlying evidence settles a claim; this tool only tells
  you where to look first.
- The bundled training examples are synthetic and hand-written for this
  project. No detection accuracy is claimed; the tests check that a
  sensational unsourced fixture scores higher than a sourced neutral
  fixture, that every flag lists its triggering evidence, and that the
  output contains no verdict wording.
- Signal word lists are English with a few Roman Urdu phrases. Sarcasm,
  images, video and claims in other languages are not assessed.

## Tool 6: air quality alert classifier (v0.6)

Smog and PM2.5 episodes hit Lahore, Islamabad, Karachi and many other
cities, and students and outdoor workers often do not know whether today
is a normal day, a mask day or an indoor-study day. This tool classifies a
reading you enter locally, or a CSV you exported from a free public
source, into the public US EPA AQI-style bands (PM2.5 breakpoints as
revised in 2024, PM10 breakpoints as published), with plain guidance for
each band. It is general information, **not medical advice and not an
official alert**.

The classifier is a decision tree implemented from scratch over the
published concentration thresholds; when both pollutants are given, the
worse sub-band wins, as in the official AQI. Humidity and wind never
change the band (the published bands are defined on concentration
alone); they only add context notes. A missing PM10 or PM2.5 field still
classifies from the other pollutant, with a stated caveat.

Verified output:

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit air \
  --pm25 82 --pm10 140 --humidity 78 --wind-kmh 4
```

```text
Unhealthy (AQI 151-200, dominant pollutant PM2.5)
Reduce long or heavy outdoor exertion. Wear a well-fitting mask outdoors, keep windows closed, and study indoors where you can.
Note: Wind is very light, so pollution is likely to linger rather than disperse.
General information only, not medical advice and not an official alert. Bands use US EPA AQI breakpoints for 24-hour average PM2.5 and PM10; your local authority may use different thresholds. Follow official local guidance, and seek medical help if you feel unwell.
```

Batch mode reads a CSV with header `date,pm25,pm10,humidity,wind_kmh`
(empty cells are allowed and reported as caveats); see
`examples/air-quality-example.csv`, which is synthetic example data,
labelled as such. `--format json` is supported. Concentrations are
24-hour averages in ug/m3, the basis the EPA breakpoints assume.

### Air quality classifier limitations

- It classifies the reading you give it; it does not fetch live data and
  cannot tell you today's air in your city. A single short reading is not
  a 24-hour average, and low-cost sensors can read high in humid air.
- Only PM2.5 and PM10 are covered. Ozone, NO2, SO2 and CO also feed the
  official AQI and are not assessed here.
- US EPA bands are used because they are published and widely reused;
  Pakistan's local authorities may apply different thresholds. Follow
  official local guidance first.
- Tests check boundary values land in the correct band, missing fields
  degrade with a caveat, humidity/wind never change the band, and no
  diagnosis language appears in any output.


## Tool 7: load-shedding and energy-cost forecaster (v0.7)

Load shedding disrupts study and work across Pakistan, and rising energy
bills surprise households and hostels at month end. This tool learns the
pattern from a log **you** keep (one CSV row per hour: outage minutes,
and optionally kWh used) and forecasts tomorrow's riskiest hours plus
expected energy use and cost at a flat tariff you enter, so you can plan
charging and offline study. It does **not** know any utility's official
schedule and never claims to; it only extrapolates your own log.

The method is per-hour exponential smoothing implemented from scratch
(recent days weigh more), with an uncertainty range from the spread in
your log and a confidence label from how many days you logged: under a
week is labelled low confidence, with deliberately widened ranges.

Verified output on `examples/energy-log-example.csv` (synthetic example
data, labelled as such; replace it with your own log):

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit energy \
  --csv examples/energy-log-example.csv --tariff 35
```

```text
Based on 10 day(s) of your own log (medium confidence), expect about 125 minutes of outage on 2026-12-30 (rough range 112-138 minutes), concentrated around 14:00, 20:00, 08:00. With fewer than 14 days logged, all days share one outage pattern. Plan charging and offline study around the riskiest hours.
Hourly outage forecast (minutes, rough range):
- 08:00 about 20 min (15-24)
- 14:00 about 54 min (50-58)
- 20:00 about 51 min (47-56)
Energy use forecast: about 6.9 kWh (6.4-7.4), about 242 at 35 per kWh (225-260).
Forecast from your own log only, not an official utility schedule. Load shedding changes with demand, faults and policy, so treat this as a planning aid for study and charging, and check your distribution company for official timings. Energy cost uses the flat tariff you entered; real bills include slabs, taxes and fixed charges.
```

Your own CSV needs the header `date,hour,outage_minutes,kwh` (kwh
optional, empty cells allowed). `--format json` is supported.

### Energy forecaster limitations

- It extrapolates your log; a schedule change, fault, heatwave or
  holiday breaks the pattern and the tool cannot know. Check your
  distribution company for official timings.
- Cost uses one flat tariff you enter. Real bills have slabs, taxes,
  fuel adjustments and fixed charges, so the cost is a planning
  estimate, not a bill prediction.
- A short or sloppy log gives a rough forecast, which is why confidence
  and ranges are always shown. No accuracy percentage is claimed; the
  tests check that a repeating pattern is recovered, ranges are ordered
  and bounded, recent days weigh more, and a 3-day log is labelled low
  confidence.


## Tool 8: disaster preparedness prioritizer (v0.8)

Families prepare generically, then miss the specific risks of their area
and household: Pakistan floods and heat, USA hurricanes and wildfire
smoke, earthquakes and cold snaps anywhere. This tool turns a hazard
you choose, your household (elderly members, children, medical needs,
limited mobility, ground floor, power-dependent medical devices, pets)
and the supplies you already have into a prioritized checklist where
every item carries the reason it ranked there. It works fully offline,
which matters during outages. It is **not** a live alert system, it
does not predict any disaster, and it says so in every output; follow
your local authorities first.

The method is a transparent risk-scoring model implemented from
scratch: a hazard-relevance table (0-10 per item per hazard, written
down in `disaster_preparedness.py`) plus household modifiers. A boost
can raise a relevant item but never invent relevance for a hazard an
item does not address, and household-specific items (baby supplies,
pet supplies, a mobility plan) only appear when they apply. Supplies
you already have move to a covered list, and the preparedness
percentage is the share of total relevance weight already covered.
Water and food quantities state their planning assumptions (about
4 litres per person per day, 5 in heat) so you can adjust them.

Verified output:

```bash
PYTHONPATH=src python3 -m pakistan_student_ai_toolkit disaster \
  --hazard flood --people 4 --elderly 1 --children 1 --ground-floor \
  --supplies torch,power-bank
```

```text
For flood preparation for 4 people over 3 day(s), you already cover about 9% of the weighted checklist. Highest priorities still missing: clean drinking water, documents in a waterproof pouch (id, copies, cash), evacuation route and meeting point agreed.
Priorities still missing (highest first):
- [14.5] Clean drinking water: tap water can become unsafe or unavailable, and people need water every day; boosted because 1 elderly member(s) in the household, 1 child(ren) in the household. (about 48 litres for 4 people over 3 day(s), at 4 litres per person per day (planning assumption; check local guidance))
- [13] Documents in a waterproof pouch (ID, copies, cash): replacing lost ID and records is slow, and aid or shelter registration usually asks for them; boosted because ground-floor home, first to take in water.
- [12] Evacuation route and meeting point agreed: deciding the route and meeting point in advance avoids splitting up or waiting too long to leave; boosted because ground-floor home, first to take in water.
...
Already covered: Charged power bank and charging cables, Torch or lantern with spare batteries.
Preparedness planning aid only, not a live alert system and not official guidance. It does not predict any disaster. Follow your local authorities and emergency services first; in an emergency, call your local emergency number.
```

Hazards: `flood`, `heat`, `earthquake`, `wildfire-smoke`, `hurricane`,
`cold-snap`. `--format json` is supported, and an unknown `--supplies`
id prints the full list of known ids.

### Disaster prioritizer limitations

- The relevance weights are planning heuristics written down in the
  code, not measured probabilities and not official guidance. Local
  authorities know your area; this tool only helps you order a
  checklist for your household.
- Quantities use stated assumptions (water per person per day, three
  simple meals a day). Adjust them for your climate, health needs and
  local guidance; the tool gives no medical advice.
- Tests check that flood prioritizes documents and clean water, heat
  prioritizes shade, water and checking on elderly members, every
  item carries a reason, covered supplies raise the percentage, and
  no prediction or diagnosis wording appears.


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

141 tests cover tokenization, deadline-risk training, rule fallback,
explanations, grade trend regression, required-average math, the
not-enough-data refusal, cent-exact amortization, payment-below-interest
flagging, strategy ranking, claim-style signals, Naive Bayes scoring,
the no-verdict wording guarantee, custom training CSVs, AQI boundary values, missing-sensor caveats,
no-diagnosis wording, outage-pattern recovery, uncertainty ranges, low-confidence labelling, energy-cost math, disaster checklist priorities and reasons, preparedness percentages, English and
Roman Urdu stopwords, TF-IDF ranking, original-order output, empty and
short input, Markdown handling and all eight CLIs in text and JSON modes.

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
