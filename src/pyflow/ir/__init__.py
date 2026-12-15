"""Intermediate representations and program graph infrastructure.

PyFlow maintains two intentional IR tiers suited to different analyses:

1. **Classic compiler & dependence stack** (lowered via
   :mod:`pyflow.frontend.extractor` and :mod:`pyflow.frontend.conversion`):
   :mod:`pyflow.language.python.ast` -> :mod:`pyflow.ir.cfg` ->
   :mod:`pyflow.ir.cdg`, :mod:`pyflow.ir.ddg`, :mod:`pyflow.ir.pdg`,
   :mod:`pyflow.ir.cpg`, indexed via :mod:`pyflow.ir.core` and
   :mod:`pyflow.ir.storegraph` (plus :mod:`pyflow.ir.gir` for external export).
   Used by IFDS, CPG, CPA/IPA, and optimization passes.
2. **Canonical SSA scope-graph stack** (lowered via
   :mod:`pyflow.frontend.canonical`): :mod:`pyflow.ir.canonical`. Used by
   k-CFA pointer analysis, constraint callgraph, capability analysis, and
   AST dataflow taint analysis.
"""
