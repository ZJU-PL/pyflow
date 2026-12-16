# Python analysis references

This is a reading list. See the [suite index](README.md) for runnable
evaluations in this repository.

## Analysis tools

- Frameworks: [PythonStAn](https://github.com/lkgv/PythonStAn) (dataflow,
  pointer analysis, control flow and abstract interpretation) and
  [Scalpel](https://github.com/SMAT-Lab/Scalpel) (IR construction).
- Type checking: [Pyrefly](https://github.com/facebook/pyrefly),
  [mypy](https://github.com/python/mypy),
  [Pyre](https://github.com/facebook/pyre-check) and Pyright.
- Security and bug finding: Bandit, Semgrep, Snyk Code and SonarQube.
- Linting: [Ruff](https://github.com/astral-sh/ruff), Pylint and Flake8.
- Call graph construction: PyCG.

## Benchmarks

- [PySASTBench](https://github.com/Victor725/PySASTBench) — see the
  [local suite](pysastbench/README.md) for provenance and scoring rules.
- [BugsInPy](https://github.com/soarsmu/BugsInPy) and
  [related paper](https://arxiv.org/pdf/2401.15481).
- [OWASP BenchmarkPython](https://github.com/OWASP-Benchmark/BenchmarkPython),
  [PyResBugs](https://github.com/dessertlab/PyResBugs) and
  [PyVul](https://github.com/billquan/PyVul).
- Type checking and inference: [TypyBench](https://github.com/typybench/typybench)
  ([paper](https://arxiv.org/pdf/2507.22086)) and TypeBugs.
