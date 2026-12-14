"""Smoke tests for tools/kcfa_soundness_fuzzer.py."""

from __future__ import annotations

from tools import kcfa_soundness_fuzzer as fuzzer


def test_kcfa_fuzzer_matrix_sample_and_oracle_smoke() -> None:
    """Matrix generator produces valid CPython cases and passes k-CFA checks in-process."""
    cases = list(fuzzer.iter_matrix_cases(tiers=("corners",)))
    assert len(cases) == 1860

    sample = [cases[0], cases[len(cases) // 3], cases[-1]]
    dry = fuzzer.run_suite(sample, workers=1, dry_run=True, quiet=True)
    assert dry["statuses"] == {"ok": 3}

    res = fuzzer.run_suite(sample, workers=1, k=1, quiet=True)
    assert res["statuses"] == {"ok": 3}
    assert res["issue_benches"] == {}


def test_kcfa_fuzzer_random_chains_reproducible_and_clean() -> None:
    """Random multi-step --fuzz generator is deterministic per seed and k-CFA clean."""
    cases_a = list(fuzzer.iter_fuzz_cases(12, seed=123, min_steps=2, max_steps=4, lifo_rate=0.5))
    cases_b = list(fuzzer.iter_fuzz_cases(12, seed=123, min_steps=2, max_steps=4, lifo_rate=0.5))
    assert cases_a == cases_b
    assert len(cases_a) == 12

    dry = fuzzer.run_suite(cases_a, workers=1, dry_run=True, quiet=True)
    assert dry["statuses"] == {"ok": 12}

    res = fuzzer.run_suite(cases_a, workers=1, k=1, quiet=True)
    assert res["statuses"] == {"ok": 12}
    assert res["issue_benches"] == {}


def test_kcfa_fuzzer_cli_entrypoint_smoke() -> None:
    """CLI entrypoint supports --tiers, --sample, --fuzz, --workers 1, and --fail-on-issues."""
    rc = fuzzer.main(
        [
            "--tiers",
            "corners",
            "--sample",
            "4",
            "--fuzz",
            "4",
            "--seed",
            "7",
            "--workers",
            "1",
            "--fail-on-issues",
        ]
    )
    assert rc == 0


def test_kcfa_fuzzer_extract_pts_tags_recognizes_indirect_instances() -> None:
    tags = fuzzer._extract_pts_tags(
        [
            "$tmp_1 = $tmp_0()@AllocKind.INSTANCE <__main__.TagA>@Ctx[]",
            "TagB@AllocKind.CLASS <__main__.TagB>@Ctx[]",
        ]
    )
    assert tags == {"TagA"}
