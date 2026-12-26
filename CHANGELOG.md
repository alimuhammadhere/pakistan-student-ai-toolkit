# Changelog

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
