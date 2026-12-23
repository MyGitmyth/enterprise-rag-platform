# Contributing

Contributions with reproducible retrieval cases, parsing fixes and evaluation improvements are welcome. Use synthetic or openly licensed documents only; never attach employer files or private documents.

1. Open an issue describing the problem and desired behavior.
2. Fork, branch and install `python -m pip install -e '.[api,pdf,vector]' httpx`.
3. Run `python -m unittest discover -s tests -v` and `python evaluation/run.py`.
4. Run `python evaluation/stress.py` to inspect documented failure modes. Do not tune on the diagnostic holdout or remove hard cases to improve scores.
5. For sample corpus changes, keep the bundled sample and data/policies identical; add a regression test.
6. Open a PR with testing evidence and limitations.

Report private security issues as described in SECURITY.md.
