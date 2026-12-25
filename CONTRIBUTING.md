# Contributing

Thanks for helping build offline AI tools that students can actually run on a
basic laptop, with low bandwidth and no paid accounts.

## Good first issues

- Add English or Roman Urdu stopwords that are clearly function words, with a test.
- Improve sentence splitting for abbreviations (for example `Dr.` or `e.g.`), with tests.
- Add an example notes file in `examples/`, clearly labelled as an example.
- Improve README examples, but only with output you actually ran and verified.
- Add tests for an edge case you found: empty input, one sentence, repeated
  sentences, mixed English and Roman Urdu, or Markdown lists.

## Quality rules

1. **Tests required.** Every behaviour change needs a `unittest` test. Run
   `python3 -m unittest discover -s tests -v` before opening a pull request.
2. **Zero dependencies.** Python 3.10+ standard library only. No paid APIs, no
   API keys, no model downloads, no network calls in the core tools.
3. **Honest data.** Never present sample or illustrative data as real findings.
   Label examples as examples and name the real data source a user would swap in.
4. **No invented metrics.** Do not claim users, downloads, accuracy or impact
   that were not measured. If you report a number, show how it was measured.
5. **No private data.** Tools must work on data the user provides locally.
   Do not add features that upload notes, grades or personal records anywhere.
6. **No medical diagnosis.** Health-adjacent tools may summarise public
   guidance or flag risk categories; they must not diagnose or treat anyone.
7. **Explain the AI.** New modules should document the method in plain English:
   what goes in, what the algorithm computes, and where it fails.

## Pull request checklist

- [ ] Tests added or updated, and the full test suite passes
- [ ] README or module docs updated with verified example output
- [ ] Limitations stated plainly
- [ ] No new dependencies, network calls or placeholders
