# Changelog

## 0.8.1 — 2027-01-02
- Energy forecaster now learns separate weekday and weekend outage
  patterns once at least 14 days are logged, falling back to all days
  for hours without matching observations, and says which it did.
  Contributed by Ankitkumar1141 in pull request #7 (fixes issue #6),
  reviewed and merged; 3 new tests (141 total, all passing).

## 0.8.0 — 2027-01-02
- Disaster Preparedness Prioritizer: transparent risk-scoring model
  from scratch (hazard relevance table plus household modifiers for
  elderly members, children, medical needs, limited mobility,
  ground-floor homes, power-dependent medical devices and pets) over
  six hazards (flood, heat, earthquake, wildfire smoke, hurricane,
  cold snap). Every checklist item carries its reason, supplies on
  hand move to a covered list with a weighted preparedness percentage,
  and water/food quantities state their planning assumptions. It is a
  planning aid only, explicitly not a live alert system and not a
  prediction; the disclaimer ships in every output.
- New `disaster` CLI subcommand (text and JSON) and 19 new tests
  (138 total, all passing).

## 0.7.0 — 2027-01-01
- Load-Shedding and Energy-Cost Forecaster: per-hour exponential
  smoothing from scratch over a log the user keeps themselves
  (date,hour,outage_minutes[,kwh]), forecasting tomorrow's riskiest
  outage hours with uncertainty ranges and a confidence label based on
  days logged (under a week is low confidence with widened ranges),
  plus daily energy-use and flat-tariff cost forecasts. Explicitly not
  an official utility schedule; the disclaimer ships in every output.
- New `energy` CLI subcommand (text and JSON), synthetic example log
  CSV labelled as such, and 16 new tests (119 total, all passing).

## 0.6.0 — 2026-12-31
- Air Quality Alert Classifier: decision tree from scratch over the
  published US EPA AQI breakpoints (PM2.5 as revised in 2024, PM10 as
  published), worse sub-band wins, humidity/wind as context notes only,
  missing pollutant fields degrade with a stated caveat, and no
  diagnosis language anywhere in the output. General information only,
  not medical advice and not an official alert.
- New `air` CLI subcommand (text and JSON, single reading or `--csv`),
  synthetic example CSV labelled as such, and 13 new tests (103 total,
  all passing).

## 0.5.0 — 2026-12-30
- Misinformation Claim-Check Helper: Bernoulli Naive Bayes from scratch
  (Laplace smoothing, log-space scoring) over ten writing-style signals
  (sensational wording, absolute claims, emotional loading, urgency
  pressure, anonymous authority, missing source, unsourced numbers,
  excessive punctuation/caps, no date), trained on a small clearly
  labelled synthetic example set, or on a labelled CSV the user supplies
  locally. Every fired signal lists its evidence and a verification
  prompt; the score is capped away from 0/1 certainty and the output
  never gives a correctness verdict.
- New `claim` CLI subcommand (text and JSON, `--text`/`--file`/stdin,
  optional `--train-csv`) and 21 new tests (90 total, all passing).

## 0.4.0 — 2026-12-29
- Student Debt and Study-Cost Planner: exact amortization engine using
  `Decimal` cent-level rounding, required-payment solver for a target
  term, extra-monthly and lump-sum payments, explicit
  payment-below-interest flagging instead of looping, and a deterministic
  scenario search ranking extra-payment strategies by total interest.
  Educational estimate only, never personalised financial advice; the
  disclaimer ships in every output.
- New `debt` CLI subcommand (text and JSON) and 18 new tests (69 total,
  all passing).

## 0.3.0 — 2026-12-28
- Grade Early-Warning Forecaster: ordinary least-squares linear regression
  from scratch over a student's own scores, with a rough residual-based
  uncertainty range, an exact required-average solver for a target final
  grade (including secured and impossible states with the highest final
  still reachable), and an explicit not-enough-data refusal below 3 scores.
- New `grade` CLI subcommand (text and JSON, `--scores`/`--weights` or
  `--csv`), synthetic example scores CSV labelled as such, and 20 new
  tests (51 total, all passing).

## 0.2.0 — 2026-12-26
- Deadline Risk Predictor: logistic regression from scratch (standardised
  features, batch gradient descent, L2 regularisation) trained on the
  student's own local history CSV, with a stated rule fallback when there
  are fewer than 8 past assignments or only one outcome class.
- New `deadline` CLI subcommand (text and JSON), synthetic example history
  CSV labelled as such, and 11 new tests (31 total, all passing).

## 0.1.0 — 2026-12-25
- Study-notes summarizer: extractive TF-IDF for English and Roman Urdu
  notes, keywords, reading-time estimate, text and JSON CLI, 20 tests.
