"""Bundled stub for ``ast``."""


class AST:
    _fields = ()
    _attributes = ("lineno", "col_offset")


class Module(AST):
    body = []


class NodeVisitor:
    def visit(self, node):
        return self.generic_visit(node)

    def generic_visit(self, node):
        return None


class NodeTransformer(NodeVisitor):
    def generic_visit(self, node):
        return node


def parse(source, filename="<unknown>", mode="exec", *, type_comments=False, feature_version=None):
    return Module()


def literal_eval(node_or_string):
    return None


def dump(node, annotate_fields=True, include_attributes=False, *, indent=None):
    return ""


def walk(node):
    return iter([node])


def iter_child_nodes(node):
    return iter([])


def unparse(ast_obj):
    return ""
