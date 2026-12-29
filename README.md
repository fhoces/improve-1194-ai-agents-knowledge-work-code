# Improvement of "How AI agents reshape knowledge work: Autonomy, efficiency, and scope" (Yang, Zyskowski, Yonack and Ma)

arXiv 2606.07489, version 2 (June 2026).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for every step from the records of use to the matched comparison of machine time per session (Computer against Search,
Section 6.2), with tests on made-up records. Everything is in `improved/`. It holds none of the authors' materials and no data. The code has
never run on the authors' data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2606.07489 (version 2: https://arxiv.org/pdf/2606.07489v2). The authors published no code and no data.
  Section 2 of the report lists the places searched.
- **The records of use** (turns and model responses of Perplexity's Search and Computer products): private to the company. No access route is
  described in the paper.
- **The embedding model** that scores the similarity of queries: not named in the paper. The code takes any function through `--embedder`.

## Running

Python 3 with numpy and pandas. From `improved/`:

    python3 test/make_fake.py inputs/fake test/key             # made-up records and their answer key
    python3 code/run_all.py inputs/fake --out out/fake         # the chain on them
    python3 test/run_tests.py inputs/fake test/key out/checks.txt   # tests and planted errors, about three minutes

With the real records, give their folder instead: `python3 code/run_all.py <folder with turns.csv and responses.csv>`.
