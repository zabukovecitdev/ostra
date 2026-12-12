import ast
import io
import re
import tokenize
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
"""Root of the repository, whose source folders the style rules cover."""

CHECKED_FOLDERS = ("src", "evals", "tests")
"""Folders whose Python modules follow the layout and style rules."""

SKIPPED_PARTS = frozenset({"runs", "data", "__pycache__"})
"""Folder names under the checked folders that hold eval output or test data, not code."""

DICT_ANNOTATION = re.compile(r"\b(dict|Dict|Mapping|MutableMapping)\b")
"""Annotation names that mark a dict parameter."""

FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
"""AST nodes of a function or method definition."""

DEFINITION_NODES = (*FUNCTION_NODES, ast.ClassDef)
"""AST nodes of a module-level function or class definition."""

ATTRIBUTE_ENTRY = re.compile(r"^\s+(\w+)(?: \(.*?\))?:", re.MULTILINE)
"""An entry of an Attributes: section: an indented name, an optional type in parentheses, and a colon."""

type Rule = Callable[[Module], Iterator[str]]
"""A style check that yields one message per violation in a module."""


@dataclass(frozen=True)
class Module:
    """A parsed Python module of the repository.

    Attributes:
        path: Location of the module, relative to the repository root.
        source: Text of the module.
        tree: Parsed syntax tree of the source.
    """

    path: Path
    source: str
    tree: ast.Module

    @property
    def is_test(self) -> bool:
        """Tell whether the module belongs to the test suite."""
        return self.path.parts[0] == "tests"


def test_no_comments_besides_docstrings() -> None:
    """Allow no # comment, which also rules out # noqa, # type: ignore and # complexipy: ignore."""
    assert _violations(_comments) == []


def test_module_constants_have_attribute_docstrings() -> None:
    """Explain each module-level constant and type alias in a string literal on the line below it."""
    assert _violations(_undocumented_constants) == []


def test_public_definitions_come_before_private_ones() -> None:
    """Place every public module-level function and class above the private ones."""
    assert _violations(_public_after_private) == []


def test_assignments_after_definitions_are_built_from_them() -> None:
    """Keep a constant below the definitions only when it uses a function or class of the same module."""
    assert _violations(_misplaced_assignments) == []


def test_main_guard_is_last() -> None:
    """Make if __name__ == "__main__": the last statement of a module."""
    assert _violations(_main_guard_not_last) == []


def test_class_members_are_ordered() -> None:
    """Order a class body as fields, __init__, other dunder methods, public methods, then private methods."""
    assert _violations(_misordered_class_members) == []


def test_no_dict_parameters() -> None:
    """Pass a dataclass or explicit keyword arguments instead of a dict, Mapping or **kwargs parameter.

    A test fake may take **kwargs: object to accept the keyword arguments of the function it replaces.
    """
    assert _violations(_dict_parameters) == []


def test_class_fields_are_documented() -> None:
    """Explain each annotated class field, such as a dataclass or settings field, under Attributes: in the docstring."""
    assert _violations(_undocumented_fields) == []


@pytest.mark.parametrize(
    ("rule", "source"),
    [
        ("_comments", "x = 1  # noqa: E501\n"),
        ("_undocumented_constants", "LIMIT = 5\n"),
        ("_public_after_private", "def _helper() -> None: ...\ndef run() -> None: ...\n"),
        ("_misplaced_assignments", "def run() -> None: ...\nLIMIT = 5\n"),
        ("_main_guard_not_last", "if __name__ == '__main__':\n    pass\nx = 1\n"),
        (
            "_misordered_class_members",
            "class A:\n    def run(self) -> None: ...\n    def __init__(self) -> None: ...\n",
        ),
        ("_dict_parameters", "def run(values: dict[str, int]) -> None: ...\n"),
        ("_dict_parameters", "def run(**options: int) -> None: ...\n"),
        ("_undocumented_fields", 'class A:\n    """Hold a value."""\n\n    value: int\n'),
        (
            "_undocumented_fields",
            'class A:\n    """Hold a value.\n\n    Attributes:\n        other: Text.\n    """\n\n    value: int\n',
        ),
    ],
)
def test_rule__violating_source__reports_it(rule: str, source: str) -> None:
    """Report a violation for a source that breaks the rule, so that each check is known to bite."""
    module = Module(Path("src/example.py"), source, ast.parse(source))

    assert list(globals()[rule](module)) != []


def test_dict_parameters__test_fake_with_object_kwargs__is_allowed() -> None:
    """Allow **kwargs: object in a test module."""
    source = "def fake(**kwargs: object) -> None: ...\n"
    module = Module(Path("tests/test_example.py"), source, ast.parse(source))

    assert list(_dict_parameters(module)) == []


def test_undocumented_fields__field_under_attributes__is_allowed() -> None:
    """Accept a class whose docstring lists the field under Attributes:."""
    source = 'class A:\n    """Hold a value.\n\n    Attributes:\n        value: The value.\n    """\n\n    value: int\n'
    module = Module(Path("src/example.py"), source, ast.parse(source))

    assert list(_undocumented_fields(module)) == []


def _violations(rule: Rule) -> list[str]:
    """Run the rule over every checked module and return its messages, each prefixed with the module path."""
    return [f"{module.path}:{message}" for module in _modules() for message in rule(module)]


def _modules() -> Iterator[Module]:
    """Yield every Python module of the checked folders."""
    for folder in CHECKED_FOLDERS:
        for path in sorted((REPOSITORY / folder).rglob("*.py")):
            relative = path.relative_to(REPOSITORY)
            if SKIPPED_PARTS.isdisjoint(relative.parts):
                source = path.read_text(encoding="utf-8")
                yield Module(relative, source, ast.parse(source))


def _comments(module: Module) -> Iterator[str]:
    """Yield each # comment of the module."""
    for token in tokenize.generate_tokens(io.StringIO(module.source).readline):
        if token.type == tokenize.COMMENT:
            yield f"{token.start[0]}: move {token.string!r} into a docstring or delete it"


def _undocumented_constants(module: Module) -> Iterator[str]:
    """Yield each module-level constant or type alias that has no string literal on the statement below it."""
    body = module.tree.body
    for node, following in zip(body, [*body[1:], None], strict=False):
        name = _constant_name(node)
        if name is not None and not _is_docstring(following):
            yield f"{node.lineno}: add an attribute docstring below {name}"


def _public_after_private(module: Module) -> Iterator[str]:
    """Yield each public module-level definition that follows a private one."""
    seen_private = False
    for node in module.tree.body:
        if not isinstance(node, DEFINITION_NODES):
            continue
        if _is_private(node.name):
            seen_private = True
        elif seen_private:
            yield f"{node.lineno}: move {node.name} above the private definitions"


def _misplaced_assignments(module: Module) -> Iterator[str]:
    """Yield each module-level assignment below a definition that uses none of the module's definitions."""
    defined: set[str] = set()
    for node in module.tree.body:
        if isinstance(node, DEFINITION_NODES):
            defined.add(node.name)
        elif defined and _constant_name(node) is not None and not _names(node) & defined:
            yield f"{node.lineno}: move {_constant_name(node)} up to the constants below the imports"


def _main_guard_not_last(module: Module) -> Iterator[str]:
    """Yield the if __name__ == "__main__": block when a statement follows it."""
    for node in module.tree.body[:-1]:
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            yield f"{node.lineno}: make the __main__ block the last statement"


def _misordered_class_members(module: Module) -> Iterator[str]:
    """Yield each class member that belongs to an earlier group than the member above it."""
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ClassDef):
            yield from _misordered_members(node)


def _dict_parameters(module: Module) -> Iterator[str]:
    """Yield each parameter annotated as a dict or Mapping and each **kwargs, except **kwargs: object in tests."""
    for node in ast.walk(module.tree):
        if isinstance(node, FUNCTION_NODES):
            yield from _dict_arguments(node, allow_object_kwargs=module.is_test)


def _undocumented_fields(module: Module) -> Iterator[str]:
    """Yield each annotated class field that the Attributes: section of its class docstring does not list."""
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ClassDef):
            documented = _attribute_names(ast.get_docstring(node) or "")
            for field_name in _field_names(node):
                if field_name not in documented:
                    yield f"{node.lineno}: list {field_name} under Attributes: in the docstring of {node.name}"


def _constant_name(node: ast.stmt) -> str | None:
    """Return the name of the constant or type alias that the statement defines, or None for other statements."""
    if isinstance(node, ast.TypeAlias):
        return ast.unparse(node.name)
    target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
    if isinstance(target, ast.Name) and target.id.lstrip("_").isupper():
        return target.id
    return None


def _is_docstring(node: ast.stmt | None) -> bool:
    """Tell whether the statement is a bare string literal."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _is_private(name: str) -> bool:
    """Tell whether the name has a single leading underscore."""
    return name.startswith("_") and not name.startswith("__")


def _names(node: ast.AST) -> set[str]:
    """Return every name that the node reads."""
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _misordered_members(node: ast.ClassDef) -> Iterator[str]:
    """Yield each member of the class body that comes after a member of a later group."""
    highest = 0
    for member in node.body:
        group = _member_group(member)
        if group is None:
            continue
        if group < highest:
            yield f"{member.lineno}: order {node.name} as fields, __init__, dunders, public, then private methods"
        highest = max(highest, group)


def _member_group(member: ast.stmt) -> int | None:
    """Return the group of a class member, in body order, or None for a statement that is not ordered."""
    if isinstance(member, ast.Assign | ast.AnnAssign):
        return 0
    if not isinstance(member, FUNCTION_NODES):
        return None
    if member.name == "__init__":
        return 1
    if member.name.startswith("__"):
        return 2
    return 4 if member.name.startswith("_") else 3


def _dict_arguments(node: ast.FunctionDef | ast.AsyncFunctionDef, allow_object_kwargs: bool) -> Iterator[str]:
    """Yield each dict-typed argument and each disallowed **kwargs of the function."""
    arguments = node.args
    for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
        if argument.annotation is not None and DICT_ANNOTATION.search(ast.unparse(argument.annotation)):
            yield f"{node.lineno}: pass a dataclass instead of the dict {argument.arg} of {node.name}"
    kwarg = arguments.kwarg
    if kwarg is None:
        return
    is_object = kwarg.annotation is not None and ast.unparse(kwarg.annotation) == "object"
    if not (allow_object_kwargs and is_object):
        yield f"{node.lineno}: replace **{kwarg.arg} of {node.name} with explicit keyword arguments"


def _attribute_names(docstring: str) -> set[str]:
    """Return the names listed in the Attributes: section of a docstring, each at the start of an indented line."""
    _, _, section = docstring.partition("Attributes:")
    return set(ATTRIBUTE_ENTRY.findall(section))


def _field_names(node: ast.ClassDef) -> list[str]:
    """Return the names of the annotated fields of the class body."""
    return [
        member.target.id
        for member in node.body
        if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name)
    ]
