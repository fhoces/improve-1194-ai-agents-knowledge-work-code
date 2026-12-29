# Code of the improvement

The report is at [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md). Commands: section 8 of the report, run from this folder.

- `code/`: the chain (`run_all.py`, `pipeline.py`, `similarity.py`) and every open choice as a switch (`settings.py`).
- `test/`: the generator of made-up records with its answer key (`make_fake.py`) and the tests (`run_tests.py`).
- `out/`: the checks (`checks.txt`), the choices with their place in the paper (`choices.tsv`) and the outputs on the made-up records (`fake/`).
- `log/frozen.txt`: the choices fixed before any run.
- `inputs/SOURCES.tsv`: what the inputs are. The made-up records are not stored; the generator remakes them.
