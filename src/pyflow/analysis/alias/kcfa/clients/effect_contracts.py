"""Check declared effect contracts against policy-independent function facts."""

from dataclasses import asdict, dataclass

from ..derived import DerivedFacts, FunctionEffectSummary


@dataclass(frozen=True)
class ContractCheck:
    function: str
    context: str
    contract: str
    status: str
    evidence: tuple[str, ...]
    unknown: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def checks_for(summary: FunctionEffectSummary) -> tuple[ContractCheck, ...]:
    labels = {label.split("(")[0].split(".")[-1] for label in summary.decorators}
    checks = []
    for name in sorted(labels & {"pure", "readonly"}):
        satisfied = summary.readonly if name == "readonly" else summary.side_effect_free
        status = {True: "no_match", False: "may_violate", None: "unknown"}[satisfied]
        evidence = tuple(
            sorted(
                {
                    effect.location
                    for effect in summary.effects
                    if effect.write
                    and effect.kind not in {"unknown", "local"}
                    and (name == "pure" or effect.kind != "external")
                }
            )
        )
        checks.append(
            ContractCheck(
                summary.function, summary.context, name, status, evidence, summary.unknown
            )
        )
    return tuple(checks)


def check_effect_contracts(facts: DerivedFacts) -> tuple[ContractCheck, ...]:
    """Only decorated functions produce checks; absent evidence can be unknown."""
    return tuple(c for s in facts.functions.summaries for c in checks_for(s))
