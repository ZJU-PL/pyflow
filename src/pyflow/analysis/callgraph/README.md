# Call Graph Analysis Module

This module provides call graph analysis for Python code with multiple algorithm options:

## Available Algorithms

- **constraint_based**: Interprocedural abstract-value propagation (default when available)
- **ast_based**: Fast, lightweight lexical call graph lowered from canonical `IRScopeGraph`
- **pycg**: More sophisticated analysis using the PyCG library (if available)

> Architecture note: Both `constraint_based` and `ast_based` lower code via
> `pyflow.frontend.canonical` onto immutable `pyflow.ir.canonical` scope graphs.
> When downstream consumers on the classic IR stack (such as `ifds` and
> `api.queries`) need constraint call targets, `publication.py` bridges results
> back into `IRCatalog` by matching file paths, `SourceSpan`s, scope names, and
> call ordinals (falling back to scope/line matches when exact spans differ).

## Module Structure

```
callgraph/
├── __init__.py          # Main module exports
├── callgraph.py         # CallGraph data structure and query helpers
├── constraint_based/    # Constraint-style value-flow implementation
│   ├── __init__.py      # Public API
│   ├── api.py           # Wrapper helpers and file/directory entry points
│   ├── engine.py        # ConstraintCallGraphBuilder (9-mixin composition)
│   ├── model.py         # Abstract values, options, stats, and call-site index
│   ├── _modules.py      # Module loading, monorepo layout, and import resolution
│   ├── _symbols.py      # Symbol collection and scope initialization
│   ├── _solver.py       # Worklist fixpoint loop, priority scheduling, and budgets
│   ├── _semi_naive.py   # Semi-naive delta tracking and dependency invalidation
│   ├── _statements.py   # Statement/block analysis (match, try/except*, async)
│   ├── _expressions.py  # Expression evaluation (calls, attrs, containers, slices)
│   ├── _types.py        # Annotations, guards, protocols, and TypeInfo fallback
│   ├── _call_binding.py # Argument binding, defaults, and descriptors
│   ├── _state.py        # Scope/context joins, widening, and field/container state
│   ├── _call_targets.py # Target invocation, MRO, dynamic summaries, builtins
│   └── DESIGN_NOTE.md   # Algorithm design and tradeoffs
├── ast_based.py         # Lightweight lexical call graph on canonical IR
├── pycg_based.py        # Optional upstream PyCG adapter
├── publication.py       # Shared IRCatalog call-target fact publisher
├── formats.py           # Text, DOT, legacy JSON, and unified JSON renderers
└── README.md            # This file
```

## Usage

### Basic Usage
```python
from pyflow.analysis.callgraph import extract_call_graph, analyze_file

# Default analysis (constraint-based when available)
graph = extract_call_graph(source_code)
output = analyze_file("example.py")
```

### Using the Optional Upstream PyCG Algorithm
```python
from pyflow.analysis.callgraph import extract_call_graph_pycg, analyze_file_pycg

# PyCG-based analysis
graph = extract_call_graph_pycg(source_code)
output = analyze_file_pycg("example.py")
```

### Constraint-Based Modes
```python
from pyflow.analysis.callgraph import extract_call_graph_constraint

# Context-insensitive (default)
cg0 = extract_call_graph_constraint(source_code)

# Call-site context-sensitive
cg1 = extract_call_graph_constraint(
    source_code,
    context_sensitive=True,
    context_depth=1,
    fixpoint_max_iterations=5000,
    warn_on_fixpoint_truncation=True,
    use_type_hints=True,
    refine_type_guards=True,
)
```

### Output Formats
```python
from pyflow.analysis.callgraph import generate_text_output, generate_dot_output, generate_json_output

# Generate different output formats
text_output = generate_text_output(graph, None)
dot_output = generate_dot_output(graph, None)
json_output = generate_json_output(graph, None)
```

## CLI Usage

```bash
# CLI default (constraint; the Python API also defaults to constraint_based)
pyflow callgraph example.py

# Lightweight AST-based algorithm
pyflow callgraph --algorithm simple example.py

# Optional upstream PyCG algorithm
pyflow callgraph --algorithm pycg example.py

# Save to file
pyflow callgraph --output graph.txt example.py
```

## Current Limitations

- No IPA/CPA integration
- Python language and library modeling coverage depends on the selected backend;
  no backend is a proof of whole-Python soundness.
