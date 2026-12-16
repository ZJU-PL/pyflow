
# PyFlow: Static Analysis for Python

PyFlow is a program analysis framework for Python. It combines
program analysis infrastructure, experimental optimization passes, and security
checking in a single research-oriented toolkit.

Current status: **alpha**. The project already contains substantial analysis
and testing infrastructure, but APIs, pass behavior, and CLI details are still
evolving.

If you use pyflow in your research or work, please cite the following:
~~~~
@misc{pyflow2026,
  title         = {PyFlow: An Inter-procedural Static Analysis Framework for Python},
  author        = {Yao, Peisen and Gu, Zinan and Yan, Haoxiang},
  year          = {2026},
  eprint        = {2608.07026},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2608.07026},
  url           = {https://arxiv.org/abs/2608.07026}
}
~~~~

## Users of PyFlow

A partial list:

- https://github.com/chen-map/Pypi-Malicious-Code-detect-Static

## What PyFlow includes

- **Intermediate representations**: Two complementary IR stacks (see
  [docs/source/ir/index.rst](docs/source/ir/index.rst)) — the canonical AST-free
  SSA IR (`ir.canonical`), and the classic compiler AST/CFG/CDG/DDG/PDG/CPG/GIR
  stack with `IRCatalog` and shared `StoreGraph`
- **Program analysis**: call graph, IFDS, alias, IPA, CPA, shape, lifetime,
  and type-analysis infrastructure
- **Optimization pipeline**: modular passes such as simplify, method-call
  optimization, cloning, argument normalization, and load/store elimination
- **Security checking**: ast pattern, legacy-dataflow, cpg, and ifds security analysis
- **Supply-chain analysis**: local SBOM generation, distribution integrity
  auditing, and dependency metadata extraction
- **CLI tooling**: commands for optimization, call graph generation, IR dumps,
  security, supply-chain, alias analysis, and concolic test-input generation

### Architecture Note: Two IR Stacks

PyFlow shares a common parsing, caching, and project/stub-resolution base
(`pyflow.language.modules`, `pyflow.frontend.resolution`,
`pyflow.frontend.source`), but lowers analyzed code onto **two separate IR
stacks** with no direct IR-to-IR converter:

- **Canonical SSA stack** (`pyflow.frontend.canonical` → `pyflow.ir.canonical`):
  immutable, AST-free lazy three-address basic-block SSA graphs (`IRScopeGraph`)
  used by `kcfa`, `callgraph.constraint_based` / `ast_based`, `taint_policy`,
  `checker.capability`, and `checker.legacy_dataflow`. *Limitation*: read-only
  (no optimization or AST/CFG rewriting passes, and no CDG/DDG/PDG/CPG or
  `StoreGraph`).
- **Classic compiler stack** (`pyflow.frontend.extractor` / `conversion` →
  `pyflow.language.python.ast` + `pyflow.ir.core.IRCatalog` →
  `ir.{cfg,cdg,ddg,pdg,cpg,storegraph,gir}`): mutable compiler IR used by
  `optimization`, `ipa`, `cpa`, `shape`, `lifetimeanalysis`,
  `alias.flow_sensitive`, `ifds`, `cpg` taint, `api`, and `pyflow ir` /
  `pyflow optimize`. *Limitation*: heavier whole-program extraction coupling and
  expression-nested operations inside `ir.cfg`.
- **Bridges**: hybrid pipelines (such as `ifds` with constraint call graphs, or
  `typeinfo` hints) publish facts into `IRCatalog` matched by `SourceSpan` and
  symbol names; this keeps both stacks interoperable at query boundaries, at
  the cost of lowering modules twice and maintaining lowering rules in both
  frontends.

See [docs/source/ir/index.rst](docs/source/ir/index.rst),
[docs/source/ir/canonical.rst](docs/source/ir/canonical.rst), and
[docs/source/explanation/design-decisions.rst](docs/source/explanation/design-decisions.rst)
for details.

## Examples and test inputs

- [`examples/`](examples/README.md): runnable examples of using PyFlow's Python
  APIs and extending analyses.
- [`tests/fixtures/`](tests/fixtures/README.md): Python inputs for analysis and
  module-discovery tests. Small test-specific snippets also live alongside
  their suites.

## Evaluation results

See [evaluation/](evaluation/README.md) for the call-graph and PySASTBench
suites, their inputs, and commands for running them.

Security engines evaluated on the 240-file PySASTBench microbenchmark (960 runs):

```bash
.venv/bin/python evaluation/pysastbench/synthetic.py --timeout 45 --workers 8
```

| Engine | Precision | Recall | F1 | Accuracy | Partial / 240 |
|---|---:|---:|---:|---:|---:|
| ast-scanner | 0.636 | 0.350 | 0.452 | 0.575 | 0 |
| legacy-dataflow | 0.857 | 0.450 | 0.590 | 0.688 | 238 |
| cpg | 0.828 | 0.683 | 0.749 | 0.771 | 240 |
| ifds | 0.837 | 0.858 | 0.848 | 0.846 | 0 |


## Installation and Usage

### Prerequisites
- Python 3.10 or newer
- Graphviz (for visualization features)

### Install from source
```bash
git clone https://github.com/ZJU-PL/pyflow.git
cd pyflow
pip install -e .
```

For development, install the dev extras:
```bash
pip install -e ".[dev]"
```

If you want the optional upstream PyCG-backed call-graph algorithm, install:
```bash
pip install -e ".[dev,callgraph]"
```


### Usage


```bash
# Dump IR for a specific function
pyflow ir input.py --dump-ast function_name

# Generate a call graph
pyflow callgraph input.py

# Generate a call graph with the optional upstream PyCG package
pyflow callgraph input.py --algorithm pycg

# Run security analysis (fast AST scan)
pyflow security input.py

# Run interprocedural taint dataflow over canonical IR
pyflow security input.py --engine legacy-dataflow

# Run IFDS-backed interprocedural security analysis
pyflow security input.py --engine ifds --sources input --sinks eval

# Run CPG-based security analysis
pyflow security input.py --engine cpg --framework flask

# Run alias analysis (flow-sensitive heap or k-CFA pointer)
pyflow alias input.py --verbose

# Generate branch-covering integer inputs for a pure function named main
pyflow concolic input.py --inputs '[0]' --json

# Start the LSP server (Content-Length framed JSON-RPC)
pyflow lsp --root . --mode full

# Start the MCP server (newline-delimited JSON-RPC over stdio)
pyflow mcp --root . --mode full

# Run a one-shot semantic query
pyflow query . --get-callers package.module.function --pretty

# Query type information directly
pyflow typeinfo app.py --symbol Client.fetch --json --pretty

# Generate a CycloneDX SBOM from local package metadata
pyflow supply-chain sbom package/
```

See [CLI.md](CLI.md) for the command reference,
[docs/source/lsp.rst](docs/source/lsp.rst) for LSP, MCP, and semantic-query
integration, and `docs/` for broader project
documentation.

### Running Tests

```bash
# Run the default unit-focused test suite
pytest

# Run integration tests explicitly
pytest -m integration tests/integration

# Run focused areas
pytest tests/ir
pytest tests/frontend
pytest tests/api
pytest tests/checker
```

### Publishing

See [RELEASING.md](RELEASING.md) for versioning, validation, and publishing to
PyPI through GitHub Actions Trusted Publishing.
