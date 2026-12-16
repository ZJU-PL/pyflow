# Call graph evaluation

Run either suite from the repository root:

```sh
.venv/bin/python evaluation/callgraph/run.py snippets --engine constraint
.venv/bin/python evaluation/callgraph/run.py repositories --engine constraint \
  --output-json /tmp/pyflow-callgraph.json
```

`snippets` reads paired `main.py` and `callgraph.json` fixtures from the
[call graph tests](../../tests/analysis/callgraph/snippets/). Use
`--snippets-root` to select another fixture tree.

`repositories` resolves project paths from [data/manifest.json](data/manifest.json)
and reads the expected edges in each [project](data/corpus/). Use `--corpus`
to select another manifest directory or `--project repo_sample` to run a
single project. Use `--dump-outputs DIR` or `--dump-missing DIR` to inspect
the resulting graphs or missed edges.

Both commands report precision, recall and runtime. The JSON output
includes edge counts and any errors per case. By default all available
engines run; repeat `--engine` to select specific ones. PyCG is optional.

## Bundled projects

| Project | Description |
|---------|-------------|
| `repo_sample` | Original sample with asyncio, dataclasses, star imports |
| `ml_utils` | ML utilities with generics, protocols, ABCs, decorators |
| `web_framework` | Web framework with metaclasses, middleware, context managers |
| `data_pipeline` | Data pipeline with generators, itertools, mixins |
| `cli_tool` | CLI tool with argparse, logging, config management |
