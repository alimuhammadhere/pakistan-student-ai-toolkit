# Backlog: 14 flagship builds, one shippable slice per day

Scope: real problems facing Pakistan, the USA and the world right now, with
flagship-level solutions. Every item must be buildable offline or with free
public data, with no paid APIs, no private data, no medical diagnosis, honest
limitations and acceptance tests.

How sequencing works: daily work mostly adds a tested module or release to
this flagship toolkit. A standalone repo is created only when a tool clearly
deserves its own audience, documentation and release cycle (noted per item).
One day means one shippable, tested slice, not a rushed toy: if a slice fails
its acceptance tests, it does not ship that day.

Quality gate for every item: unit tests pass, README example output is real
and verified, limitations are stated, sample/test data is labelled as such,
and no users, downloads or accuracy are claimed without measurement.

---

## Day 1: Deadline Risk Predictor — SHIPPED 2026-12-26 (v0.2.0)
- **Region:** Pakistan + global students
- **Real problem:** Students miss assignments because they start too late, and
  a simple to-do list does not warn them which deadline is actually at risk.
- **Target user:** University students juggling several courses and part-time work.
- **AI method:** Logistic regression implemented from scratch (gradient
  descent) over features the student enters locally: days left, estimated
  hours, percent done, past late submissions.
- **Why flagship, not a toy:** It trains a real model, explains which feature
  drives the risk, and must handle imbalanced, tiny personal datasets honestly.
- **Acceptance tests:** Model separates clearly-labelled synthetic high-risk
  and low-risk fixtures; probability stays in [0, 1]; empty history falls back
  to a stated rule; explanation names the top feature.
- **Ship as:** Toolkit module + release.

## Day 2: Grade Early-Warning Forecaster — SHIPPED 2026-12-28 (v0.3.0)
- **Region:** USA + Pakistan + global
- **Real problem:** Students find out they are failing a course when it is too
  late to recover, which wastes tuition money and semesters.
- **Target user:** Students tracking quiz and assignment scores during a term.
- **AI method:** Linear regression from scratch on score trend, plus a
  required-average solver: what score is needed on remaining work to reach a
  target grade.
- **Why flagship, not a toy:** It combines forecasting with an actionable
  recovery number and must refuse to forecast from too little data.
- **Acceptance tests:** Known linear fixture recovers the correct trend;
  required-average math matches hand-checked cases; fewer than 3 scores
  returns an explicit not-enough-data result.
- **Ship as:** Toolkit module.

## Day 3: Student Debt and Study-Cost Planner — SHIPPED 2026-12-29 (v0.4.0)
- **Region:** USA primarily, adaptable globally
- **Real problem:** Student debt and rising study costs are a flagship burden
  in the USA; students sign loans without seeing total repayment cost.
- **Target user:** Students and families comparing loan or instalment options.
- **AI method:** Amortization engine plus scenario search from scratch:
  compares repayment strategies (extra monthly amount, lump sums) and ranks
  them by total interest and months saved. All inputs are entered locally.
- **Why flagship, not a toy:** Financial math must be exact, edge cases
  (zero interest, payment below interest) must be caught, and output must be
  educational, never personalised financial advice.
- **Acceptance tests:** Hand-checked amortization schedule matches to the cent
  on fixtures; payment-below-interest case is flagged, not looped forever;
  strategy ranking is deterministic.
- **Ship as:** Toolkit module first; standalone only if a US student audience
  actually adopts it.

## Day 4: Misinformation Claim-Check Helper — SHIPPED 2026-12-30 (v0.5.0)
- **Region:** Global, including Pakistan and the USA
- **Real problem:** Viral false claims spread faster than corrections, and
  students share posts without checking evidence.
- **Target user:** Students and social-media users who want a pause-and-check tool.
- **AI method:** Naive Bayes from scratch over claim style signals (sensational
  words, missing source, absolute claims, emotional loading) trained on a
  small, clearly-labelled example set, outputting verification prompts.
- **Why flagship, not a toy:** It must never claim to decide truth. It flags
  risk signals, shows which signals fired, and tells the user what to verify.
- **Acceptance tests:** Sensational unsourced fixture scores higher risk than
  a sourced neutral fixture; every flag lists its triggering signals; output
  contains no true/false verdict wording.
- **Ship as:** Toolkit module first; standalone candidate because the audience
  is wider than students.

## Day 5: Air Quality Alert Classifier — SHIPPED 2026-12-31 (v0.6.0)
- **Region:** Pakistan (Lahore, Islamabad, Karachi) + global cities
- **Real problem:** Smog and PM2.5 episodes hit students and outdoor workers
  who do not know whether today is a mask, indoor-study or normal day.
- **Target user:** Students, commuters and families in polluted cities.
- **AI method:** Decision tree implemented from scratch over PM2.5, PM10,
  humidity and wind from a user-provided CSV or free public data export,
  classifying the day into public AQI-style bands with plain guidance.
- **Why flagship, not a toy:** Thresholds must follow published bands, missing
  sensor fields must degrade gracefully, and guidance must not become
  medical diagnosis.
- **Acceptance tests:** Boundary values land in the correct band; missing
  PM10 still classifies from PM2.5 with a stated caveat; no diagnosis language
  in output.
- **Ship as:** Toolkit module.

## Day 6: Load-Shedding and Energy-Cost Forecaster — SHIPPED 2027-01-01 (v0.7.0)
- **Region:** Pakistan primarily, global energy-cost relevance
- **Real problem:** Load shedding disrupts study and work, and rising energy
  bills surprise households and hostels at month end.
- **Target user:** Students, hostel residents and small households.
- **AI method:** Exponential smoothing and hour-of-day seasonal patterns from
  scratch over the user's own outage or meter-reading log (CSV they keep).
- **Why flagship, not a toy:** It learns from sparse personal logs, reports
  uncertainty, and must not pretend to know the utility's official schedule.
- **Acceptance tests:** Repeating daily pattern fixture is recovered; forecast
  includes an uncertainty range; a 3-day log returns low-confidence labelling.
- **Ship as:** Toolkit module.

## Day 7: Disaster Preparedness Prioritizer — SHIPPED 2027-01-02 (v0.8.0)
- **Region:** Global: Pakistan floods and heat, USA hurricanes and wildfire smoke
- **Real problem:** Families prepare generically, then miss the specific risks
  of their area and household (elderly members, medicines, documents, water).
- **Target user:** Households, hostel students and community volunteers.
- **AI method:** Transparent risk-scoring model from scratch: hazard type,
  household factors and supplies on hand produce a prioritized checklist with
  reasons for each item.
- **Why flagship, not a toy:** Scoring must be explainable item by item, work
  fully offline during outages, and never claim to be a live alert system.
- **Acceptance tests:** Flood fixture prioritizes documents and clean water;
  heat fixture prioritizes shade, water and checking on elderly members;
  every checklist item carries a reason.
- **Ship as:** Toolkit module; standalone candidate for community groups.

## Day 8: Food Waste Reducer for Hostels and Cafeterias
- **Region:** Global, including Pakistan and the USA
- **Real problem:** Hostels, cafeterias and homes throw away food while food
  costs rise; overbuying and forgotten expiry dates are the main causes.
- **Target user:** Hostel mess managers, cafeteria staff and households.
- **AI method:** Demand forecasting (moving average with day-of-week pattern)
  from scratch over past servings, plus expiry-priority ranking of stock.
- **Why flagship, not a toy:** It must balance waste against running out,
  handle exam-week and holiday demand drops, and show its reasoning.
- **Acceptance tests:** Weekly-pattern fixture forecast beats a flat-average
  baseline on held-out fixture days; soonest-expiry items rank first;
  zero-history case asks for data instead of guessing.
- **Ship as:** Toolkit module.

## Day 9: Accessibility Reader for Low-Vision and Low-Literacy Users
- **Region:** Global
- **Real problem:** Dense English documents exclude low-vision readers and
  people with low literacy, including many first-generation students.
- **Target user:** Low-vision users, low-literacy readers, and students
  reading in a second language.
- **AI method:** Extractive simplification using this toolkit's TF-IDF
  summarizer, Flesch reading-ease scoring from scratch, large-print HTML
  output, and a user-editable Roman Urdu glossary for hard words.
- **Why flagship, not a toy:** Accessibility output must be genuinely usable
  (contrast, font size, line spacing), and simplification must not distort
  meaning, so original sentences are kept and labelled.
- **Acceptance tests:** Reading-ease score matches hand-checked fixture;
  generated HTML contains large-print styles and no external resources;
  summary sentences are exact sentences from the source.
- **Ship as:** Standalone candidate from the start, because the audience and
  documentation differ from the student toolkit.

## Day 10: Small-Business Document Triage
- **Region:** USA + Pakistan small businesses
- **Real problem:** Small shops and freelancers drown in invoices, receipts,
  contracts and messages, and miss payments or deadlines buried in text.
- **Target user:** Small-business owners, freelancers and shop managers.
- **AI method:** TF-IDF plus Naive Bayes text classifier from scratch,
  trained on examples the owner labels locally, sorting pasted document text
  into invoice, receipt, contract, complaint or other, with due-date and
  amount extraction by pattern matching.
- **Why flagship, not a toy:** It learns each business's own wording, keeps
  documents on the owner's machine, and reports confidence so low-confidence
  items go to a human review pile.
- **Acceptance tests:** Labelled fixture documents classify correctly;
  low-confidence fixture lands in review pile; extracted amounts and dates
  match fixtures; no network calls in code.
- **Ship as:** Toolkit module first; standalone if business users adopt it.

## Day 11: Roman Urdu and Urdu Text Topic Classifier
- **Region:** Pakistan
- **Real problem:** Most text tools assume English; Roman Urdu messages,
  reviews and feedback from Pakistani users get ignored or misread.
- **Target user:** Students, community-page admins and local businesses
  sorting Roman Urdu feedback.
- **AI method:** Naive Bayes from scratch with word and character n-grams, so
  spelling variation (acha, accha, achaa) still classifies sensibly.
- **Why flagship, not a toy:** Roman Urdu has no standard spelling, so the
  model must prove robustness to variants instead of memorizing exact words.
- **Acceptance tests:** Spelling-variant fixtures classify to the same topic
  as their canonical forms; mixed English and Roman Urdu fixture is handled;
  unknown-topic text returns low confidence rather than a forced label.
- **Ship as:** Toolkit module.

## Day 12: Exam Topic Clusterer and Flashcard Generator
- **Region:** Global students
- **Real problem:** Before exams, students face hundreds of pages and do not
  know which topics repeat or what to revise first.
- **Target user:** Students revising from lecture notes and past-paper questions.
- **AI method:** K-means clustering from scratch over TF-IDF vectors to group
  notes and questions by topic, plus definition-pattern extraction
  (X is Y) to draft flashcards the student then edits.
- **Why flagship, not a toy:** Clustering must be deterministic and labelled
  by top terms, and flashcards must be drafts for review, not presented as
  verified facts.
- **Acceptance tests:** Two-topic fixture separates into two clusters with
  sensible labels; same input and seed give identical clusters; definition
  fixtures produce matching question-answer drafts.
- **Ship as:** Toolkit module.

## Day 13: Heat Risk Alert for Students and Outdoor Workers
- **Region:** Pakistan + USA + global heatwave regions
- **Real problem:** Extreme heat now disrupts classes, exams and outdoor work
  across Pakistan, the southern USA and many other regions.
- **Target user:** Students, outdoor workers, schools and hostel managers.
- **AI method:** Heat-index computation from temperature and humidity, plus a
  small decision-tree classifier from scratch mapping conditions and exposure
  hours to public guidance bands (normal, caution, reschedule outdoor work).
- **Why flagship, not a toy:** It must use published heat-index formulas, state
  that it is guidance not medical advice, and work from manually entered
  readings when no sensor or internet exists.
- **Acceptance tests:** Heat-index values match published table fixtures
  within tolerance; guidance band boundaries are exact; output contains
  seek-medical-help wording for symptoms instead of diagnosing.
- **Ship as:** Toolkit module.

## Day 14: Study Overload and Schedule Optimizer
- **Region:** Global students
- **Real problem:** Study overload and poor revision timing cause burnout and
  forgotten material, even when students put in long hours.
- **Target user:** Students with several subjects and fixed class timetables.
- **AI method:** Spaced-repetition scheduling (SM-2 style) from scratch,
  combined with a constraint-aware priority scorer that fits revision blocks
  around classes, deadlines and a daily hour cap the student sets.
- **Why flagship, not a toy:** It must respect real constraints (sleep, class
  hours, caps), explain why each block is scheduled, and adapt when a day is
  missed instead of piling everything onto tomorrow.
- **Acceptance tests:** SM-2 intervals match hand-checked fixtures; schedule
  never exceeds the daily cap or overlaps fixed classes; missed-day fixture
  redistributes work without exceeding caps.
- **Ship as:** Toolkit module + v1.0 release review of the whole toolkit.
