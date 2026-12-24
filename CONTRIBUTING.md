# Contributing

Use an issue to describe a reproducible numerical discrepancy, a documentation problem or an interface proposal. Identify the software version, Python version, operating system, input bundle and expected behavior. A small deterministic example is preferable to a full simulation archive.

## Testing a change

~~~bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_release.py tests/test_feedback.py
python scripts/check_publication.py
python examples/compare_predictions.py
python scripts/wind_tracking/verify_statistics.py
~~~

Keep changes focused. Add a regression test for altered numerical behavior. Explain units, tolerances, sampling units and any effects on previously reported estimates. Cite the sources and licensing of contributed code and data. Keep downloaded assets, credentials, environment directories and generated output outside the contribution.

Discuss modifications to published numerical records before submitting them. Corrections should preserve versioned evidence and identify exactly which measurements, analyses or interpretations change.
