# k-CFA evaluation

Run these commands from the repository root with the project environment active.

## Measure a project

```sh
python evaluation/kcfa/run.py app.py --project-path . --policy 0-cfa --policy 1-cfa --stats full --modref --functions
```

The runner analyzes the entry point without executing it. Each policy gets
one solve and one shared, lazy `DerivedFacts` instance. The JSON separates:

- `statistics`: `none`, `basic` (default: solver, calls, casts, alias and escape)
  or `full` (also counts function effect facts). Counts of contexts and
  distinct functions are separate. A context that only writes fresh locals
  can be side-effect free without being write-free.
- `facts`: optional direct object reads and writes (`--modref`) and
  transitive, context-qualified function summaries (`--functions`).
- `clients`: only the requested application checks. Repeat `--client` to
  combine checks. `--protected-root` selects the protected object check.

```sh
python evaluation/kcfa/run.py app.py --stats none --client iteration_invalidation --client shared_state_writes
python evaluation/kcfa/run.py app.py --client effect_contracts --client protected_object_writes --protected-root DEFAULT_POLICY
```

The effect contract check interprets decorators named `pure` or `readonly`.
Review `complete`, `incomplete_reasons` and each check's unknowns. An
incomplete run cannot establish the absence of writes.

## Check invariants and compare heap policies

```sh
python evaluation/kcfa/run.py app.py --policy 2-cfa \
    --heap-depth 0 --heap-depth 1 --heap-depth 2 \
    --validate --relations-dir out/kcfa --stats full
python evaluation/kcfa/run.py app.py --policy 2-obj --heap-depth 1 \
    --heap-abstraction '{"instances":"allocation-site","strings":"selective-constant","integers":"type"}'
```

Each policy/depth combination gets a separate run. The depth must fit
the calling history. Omitting it preserves the original allocation policy.
The first command writes nine TSV tables in each of `out/kcfa/2-cfa-h0`,
`out/kcfa/2-cfa-h1` and `out/kcfa/2-cfa-h2`. Use separate output roots
when varying inputs or object abstractions. The JSON includes row counts
and diagnostics. A failed invariant makes the command exit with status 1;
check `validation.skipped` and `complete` separately. A local check can
still be conclusive when an unrelated call is unresolved.

## Compare labeled examples

```sh
python evaluation/kcfa/bench_object_writes.py
```

This script executes only its fixed examples to verify the expected labels.
The JSON contains aggregate and per-client (`by_client`) results for
iteration invalidation, shared state writes and protected object writes.
It compares a syntax baseline, context policies, disabled SSA, and merged
subscript reads. The last option lets all elements reach non-slice indexed
reads while preserving specialized containers.

Unknown predictions are counted separately and never credited as correct
negatives. Recall uses all labeled positives. Timings include Python
allocation tracing and are intended for comparisons on the same machine.
