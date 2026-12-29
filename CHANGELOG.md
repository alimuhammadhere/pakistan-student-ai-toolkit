# Changelog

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
