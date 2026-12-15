"""Tests for analysis/callgraph/ast_based.py canonical lexical call graph extraction."""

import unittest

from pyflow.analysis.callgraph.ast_based import analyze_file, extract_call_graph
from pyflow.analysis.callgraph.callgraph import CallGraph


class TestExtractCallGraph(unittest.TestCase):
    """Test cases for extract_call_graph function."""

    def test_empty_source(self):
        """Test with empty source code."""
        graph = extract_call_graph("")

        data = graph.get()
        self.assertIn("main", data)

    def test_single_function(self):
        """Test with a single function definition."""
        source = """
def foo():
    pass
"""
        graph = extract_call_graph(source)

        data = graph.get()
        # Should have main and main.foo (qualified names)
        self.assertIn("main", data)
        self.assertIn("main.foo", data)

    def test_function_with_call(self):
        """Test function that calls another function."""
        source = """
def foo():
    pass

def bar():
    foo()
"""
        graph = extract_call_graph(source)

        data = graph.get()
        # Both functions should be in the graph
        self.assertIn("main.foo", data)
        self.assertIn("main.bar", data)
        # main.bar calls main.foo (call happens inside bar, not at module level)
        self.assertIn("main.foo", data.get("main.bar", set()))

    def test_syntax_error(self):
        """Test that syntax errors are handled gracefully."""
        source = "def foo(:"

        # Should not raise
        graph = extract_call_graph(source)

        # Should return a valid graph (possibly empty)
        self.assertIsNotNone(graph.get())


class TestCallGraph(unittest.TestCase):
    """Test cases for CallGraph class."""

    def test_add_node(self):
        """Test adding nodes to the graph."""
        graph = CallGraph()
        graph.add_node("test")

        self.assertIn("test", graph.get())

    def test_add_edge(self):
        """Test adding edges to the graph."""
        graph = CallGraph()
        graph.add_node("caller")
        graph.add_node("callee")
        graph.add_edge("caller", "callee")

        callees = graph.get().get("caller", set())
        self.assertIn("callee", callees)

    def test_add_edge_creates_nodes(self):
        """Test that adding edge creates nodes if they don't exist."""
        graph = CallGraph()
        graph.add_edge("caller", "callee")

        self.assertIn("caller", graph.get())
        self.assertIn("callee", graph.get())

    def test_self_loop_is_retained(self):
        """Test that recursion is represented as a self-edge."""
        graph = CallGraph()
        graph.add_edge("func", "func")

        callees = graph.get().get("func", set())
        self.assertIn("func", callees)


class TestCanonicalLexicalCallGraphDetails(unittest.TestCase):
    """Behavioral coverage replacing legacy AST-node helper tests."""

    def test_module_and_unknown_calls(self):
        graph = extract_call_graph("""
def foo():
    pass

foo()
unknown_func()
""").get()
        self.assertEqual(graph.get("main", set()), {"main.foo"})

    def test_constructor_with_init_and_closure_alias(self):
        graph = extract_call_graph("""
class Widget:
    def __init__(self):
        pass

def outer():
    def target():
        pass
    alias = target
    def inner():
        alias()
    inner()
    Widget()
""").get()
        self.assertIn("main.outer.inner", graph.get("main.outer", set()))
        self.assertIn("main.Widget.__init__", graph.get("main.outer", set()))
        self.assertIn("main.outer.target", graph.get("main.outer.inner", set()))

    def test_analyze_file_json_output(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "demo.py"
            src.write_text("def a(): pass\ndef b(): a()\n", encoding="utf-8")
            payload = json.loads(analyze_file(str(src), format="json"))
        self.assertIn("demo.a", payload.get("demo.b", []))


if __name__ == "__main__":
    unittest.main()


def test_simple_graph_separates_scopes_and_includes_virtual_method_calls():
    source = """
class Base:
    def handle(self): return self.process()
    def process(self): pass
class Child(Base):
    def process(self): pass
def helper(): pass
def main():
    obj = Child()
    obj.handle()
    helper()
    def nested():
        helper()
if __name__ == '__main__':
    main()
"""
    graph = extract_call_graph(source, module_name="sample").get()
    assert graph["sample"] == {"sample.main"}
    assert graph["sample.main"] == {"sample.Base.handle", "sample.helper"}
    assert graph["sample.Base.handle"] == {"sample.Base.process", "sample.Child.process"}
    assert graph["sample.main.nested"] == {"sample.helper"}


def test_function_assignment_is_only_an_edge_when_called():
    graph = extract_call_graph("def f(): pass\nalias = f\n").get()
    assert not graph["main"]
    graph = extract_call_graph("def f(): pass\nalias = f\nalias()\n").get()
    assert graph["main"] == {"main.f"}
