from pyflow.analysis.alias.kcfa.analysis import AnalysisConfig
from pyflow.analysis.alias.kcfa.analysis.dataflow.liveness import (
    LivenessAnalysis,
)
from pyflow.analysis.alias.kcfa.analysis.dataflow.solver import (
    WorklistSolver,
)
from pyflow.ir.canonical import (
    BasicBlock,
    Exit,
    IRScopeGraph,
    Jump,
    Reg,
    ScopeLexicalInfo,
    StorageKind,
    TruthCheck,
)


class CountingLiveness(LivenessAnalysis):
    def __init__(self, scope, cfg, config):
        super().__init__(scope, cfg, config)
        self.transfer_count = 0

    def transfer_node(self, node, fact):
        self.transfer_count += 1
        return super().transfer_node(node, fact)


def test_backward_solver_uses_cfg_postorder_for_linear_graph():
    block_count = 100
    blocks = [BasicBlock(block_id=0, instrs=(), terminator=Jump(target=1), label="entry")]
    for index in range(1, block_count + 1):
        term = Exit() if index == block_count else Jump(target=index + 1)
        blocks.append(
            BasicBlock(
                block_id=index,
                instrs=(
                    TruthCheck(
                        value=Reg(name=f"value_{index}", storage=StorageKind.LOCAL_SSA, version=0)
                    ),
                ),
                terminator=term,
                label=f"b{index}",
            )
        )
    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="mod.fn", name="fn", kind="function"),
        blocks=tuple(blocks),
        entry_block=0,
    )

    analysis = CountingLiveness(
        graph,
        graph,
        AnalysisConfig(
            name="liveness",
            id="LivenessAnalysis",
            options={"type": "dataflow analysis"},
        ),
    )

    WorklistSolver.solve(analysis)

    assert analysis.transfer_count == block_count + 1
