# Evaluation suites

Run from the repository root with PyFlow installed in `.venv`. Each suite
keeps its runners and README together and its bundled inputs under `data/`.

| Suite | Unit of analysis | Inputs | Entry point |
| --- | --- | --- | --- |
| [Call graph](callgraph/README.md) | Language feature | [Shared test snippets](../tests/analysis/callgraph/snippets/) | `callgraph/run.py snippets` |
| [Call graph](callgraph/README.md) | Multi-file project | [Five bundled projects](callgraph/data/manifest.json) | `callgraph/run.py repositories` |
| [PySASTBench](pysastbench/README.md) | Synthetic file | [120 labeled pairs](pysastbench/data/SyntheticDataset.csv) | `pysastbench/synthetic.py` |
| [PySASTBench](pysastbench/README.md) | Real-world project | External PySASTBench archives and CSV | `pysastbench/extract_realworld.py`, then `pysastbench/realworld.py` |

## Quick start

```sh
.venv/bin/python evaluation/callgraph/run.py repositories --engine constraint
.venv/bin/python evaluation/pysastbench/synthetic.py --help
```

Use the suite READMEs for engine selection, input overrides and output
formats. Keep downloaded archives and generated reports outside the input
directories. The [reference catalog](references.md) lists related tools and
datasets, including ones without a local runner.
