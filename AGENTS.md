# AGENTS.md

Execution guide for coding agents working on PyFlow, a Python static analysis
framework. Python >=3.10; install development dependencies with
`python -m pip install -e ".[dev]"` in the project virtual environment.

## Layout

Code lives in `src/pyflow`; tests live in `tests`.

- `ir`, `language`: intermediate representations (`ir.canonical` SSA scope graphs, `ir.cfg`/`ddg`/`pdg`/`cpg`, `ir.core`, `ir.storegraph`) and Python language/module resolution support.
- `analysis`: CFG, call graph, IFDS, IPA, CPA, k-CFA, shape, and lifetime analysis.
- `application`: program context, pass manager, and pipelines.
- `api`: entrypoint declarations and semantic queries.
- `frontend`: `frontend.canonical` lazy SSA lowering, classic source extraction/conversion, dependency resolution, and object loading.
- `checker`: pattern-based, capability, `legacy_dataflow`, `cpg`, and `ifds` security analysis.
- `cli`: command-line entrypoints.

Note on the two IR stacks (see [docs/source/ir/index.rst](docs/source/ir/index.rst)):
`frontend.canonical` -> `ir.canonical` (immutable AST-free SSA for `kcfa`,
constraint/AST call graphs, `taint_policy`, `capability`, `legacy_dataflow`) and
`frontend.extractor`/`conversion` -> `language.python.ast` + `ir.core.IRCatalog` ->
`ir.{cfg,cdg,ddg,pdg,cpg,storegraph,gir}` (`optimization`, `ipa`/`cpa`/`shape`/`lifetimeanalysis`,
`flow_sensitive`, `ifds`, `cpg`) share parsing/resolution but have no direct IR-to-IR converter;
cross-stack consumers communicate via `IRCatalog` span/name publication (`callgraph/publication.py`,
`typeinfo/publication.py`).

## Validation

Start with the smallest relevant suite; broaden coverage for changes spanning
subsystems. Add regression tests for bug fixes and document user-visible changes.

| Change | Focused tests |
| --- | --- |
| API queries | `pytest -q tests/api/test_query_api_regressions.py`, then `pytest tests/api` |
| CLI | `pytest tests/cli` |
| IFDS/dataflow | `pytest tests/analysis/ifds tests/checker/ifds tests/cli/test_dataflow.py` |
| Frontend/modules | `pytest tests/frontend tests/modules tests/language` |
| Optimization | `pytest tests/optimization` |
| Security checkers | `pytest tests/checker` |

`pytest` runs the default non-integration suite. Run integration tests explicitly
with `pytest -m integration tests/integration`.

Use the Black version pinned in `pyproject.toml`: `make format` formats `src` and
`tests`; `black --check src tests` checks formatting. Other Makefile targets:
`install`, `install-dev`, `test`, `test-integration`, `test-cov`, `lint`,
`type-check`, and `docs`.

For CLI changes, update focused tests, keep help text and defaults consistent,
and preserve machine-consumable output compatibility.

## Releases

Follow [RELEASING.md](RELEASING.md). Publish through the existing GitHub Actions
Trusted Publishing workflow by pushing a version tag. Prefer this workflow over
local Twine uploads; never republish an existing PyPI version.
