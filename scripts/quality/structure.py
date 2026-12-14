"""Static checks for Python source files without importing the simulator."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    code: str
    message: str
    severity: str = "error"


def module_name(path: Path) -> str:
    return ".".join(path.with_suffix("").parts).removesuffix(".__init__")


def origin(path, node):
    if not node.level:
        return node.module or ""
    parts = path.parts[: -node.level]
    return ".".join((*parts, node.module)) if node.module else ".".join(parts)


def forwarded_names(path, tree):
    """Identify imported names that a module has not made part of its API."""
    bindings = {}
    public = set()
    for node in tree.body:
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if alias.asname == alias.name:
                    public.add(name)
                else:
                    bindings[name] = (
                        origin(path, node)
                        if isinstance(node, ast.ImportFrom)
                        else alias.name
                    )
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings.pop(node.name, None)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                bindings.pop(target.id, None)
                if target.id == "__all__" and isinstance(
                    node.value, (ast.List, ast.Tuple, ast.Set)
                ):
                    public.update(
                        item.value
                        for item in node.value.elts
                        if isinstance(item, ast.Constant)
                    )
    return {name: source for name, source in bindings.items() if name not in public}


def import_findings(trees):
    """Check named imports and the graph of unconditional module dependencies."""
    modules = {module_name(path): path for path in trees}
    forwarded = {path: forwarded_names(path, tree) for path, tree in trees.items()}
    edges = {name: {} for name in modules}
    for path, tree in trees.items():
        current = module_name(path)
        top = set(tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if node in top:
                    for alias in node.names:
                        if alias.name in modules:
                            edges[current][alias.name] = node.lineno
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            base = origin(path, node)
            for alias in node.names:
                target = f"{base}.{alias.name}"
                if target not in modules:
                    target = base
                    shared = forwarded.get(modules.get(base), {})
                    if alias.name in shared:
                        source = shared[alias.name]
                        yield Finding(
                            str(path),
                            alias.lineno,
                            "TS102",
                            f"{base}.{alias.name} is an implicit re-export from {source}. Use the definition or declare the public export.",
                        )
                if node in top and target in modules:
                    edges[current][target] = alias.lineno

    # Each reported cycle loses one edge so independent cycles remain visible.
    while True:
        try:
            TopologicalSorter(edges).prepare()
            break
        except CycleError as error:
            cycle = error.args[1][::-1]
            src, dst = cycle[:2]
            yield Finding(
                str(modules[src]),
                edges[src].pop(dst),
                "TS103",
                "Circular imports: " + " -> ".join(cycle),
            )


def deferred_reason(lines, row, optional):
    """A reason covers one contiguous group of explicitly marked imports."""
    i = row - 1
    marker = "# noqa: PLC0415"
    if not lines[i].rstrip().endswith(marker):
        return None
    statement = lines[i].strip().split()
    module = statement[1].split(".")[0]
    while i >= 0 and lines[i].rstrip().endswith(marker):
        i -= 1
    if i < 0:
        return None
    match = re.fullmatch(
        r"# deferred (optional|initialization|startup): (.+)", lines[i].strip()
    )
    if not match:
        return None
    kind, reason = match.groups()
    if kind == "optional" and module not in optional:
        return None
    if kind == "initialization" and module not in {"", "TokenSim"}:
        return None
    if kind == "startup" and not re.search(r"\d+(?:\.\d+)?\s*(ms|s)\b", reason):
        return None
    return match.group(0)


def type_imports(path, tree):
    """Keep type-only dependencies adjacent to the runtime import block."""
    seen_definitions = False
    seen_types = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            seen_definitions = True
        if isinstance(node, ast.If) and ast.unparse(node.test) in {
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        }:
            seen_types = True
            if seen_definitions:
                yield Finding(
                    str(path),
                    node.lineno,
                    "TS105",
                    "Put the type checking block before definitions.",
                )
        elif seen_types and isinstance(node, (ast.Import, ast.ImportFrom)):
            yield Finding(
                str(path),
                node.lineno,
                "TS105",
                "Put runtime imports before the type checking block.",
            )


def forwarding_target(node):
    """Find direct returns of a local import or a call with unchanged inputs."""
    if (node.name.startswith("__") and node.name.endswith("__")) or any(
        not isinstance(d, ast.Name) or d.id not in {"classmethod", "staticmethod"}
        for d in node.decorator_list
    ):
        return None
    body = (
        node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
    )
    if not body or not isinstance(body[-1], ast.Return):
        return None
    value = body[-1].value
    if len(body) == 2 and isinstance(body[0], (ast.Import, ast.ImportFrom)):
        if len(body[0].names) == 1 and isinstance(value, ast.Name):
            alias = body[0].names[0]
            if value.id == (alias.asname or alias.name.partition(".")[0]):
                return ast.unparse(body[0])
        return None

    if isinstance(value, ast.Await):
        value = value.value
    if len(body) != 1 or not isinstance(value, ast.Call):
        return None
    if isinstance(value.func, ast.Name) and value.func.id in {"self", "cls"}:
        return None
    receiver = value.func
    while isinstance(receiver, ast.Attribute):
        receiver = receiver.value
    if not isinstance(receiver, ast.Name):
        return None

    args = node.args
    if args.defaults or any(args.kw_defaults):
        return None
    expected = [a.arg for a in args.posonlyargs + args.args]
    if args.vararg:
        expected.append("*" + args.vararg.arg)
    expected.extend(f"{a.arg}={a.arg}" for a in args.kwonlyargs)
    if args.kwarg:
        expected.append("**" + args.kwarg.arg)
    actual = [ast.unparse(arg) for arg in (*value.args, *value.keywords)]
    if actual == expected or (
        expected and expected[0] in {"self", "cls"} and actual == expected[1:]
    ):
        return ast.unparse(value.func)
    return None


def source_findings(path, tree, review_lines):
    yield from type_imports(path, tree)
    loaders = {"__import__"}
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            loaders.update(
                a.asname or a.name for a in node.names if a.name == "import_module"
            )
        elif isinstance(node, ast.Import):
            modules.update(
                a.asname or a.name for a in node.names if a.name == "importlib"
            )
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count = node.end_lineno - node.lineno + 1
            if count > review_lines:
                yield Finding(
                    str(path),
                    node.lineno,
                    "TS201",
                    f"{node.name} spans {count} lines. Review its responsibilities.",
                    "review",
                )
            if target := forwarding_target(node):
                yield Finding(
                    str(path),
                    node.lineno,
                    "TS203",
                    f"Review whether {node.name} needs a separate interface for {target}.",
                    "review",
                )
        elif isinstance(node, ast.ClassDef) and node.name.endswith("Mixin"):
            yield Finding(
                str(path),
                node.lineno,
                "TS202",
                f"Review whether {node.name} needs inheritance.",
                "review",
            )
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            loader = (isinstance(func, ast.Name) and func.id in loaders) or (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id in modules
            )
            if loader and isinstance(node.args[0], ast.Constant):
                yield Finding(
                    str(path),
                    node.lineno,
                    "TS104",
                    "Use a static import for a fixed module name.",
                )


def scan(sources, policy):
    trees = {}
    for path, source in sources.items():
        limit = policy["max-file-lines"]
        length = len(source.splitlines())
        if length > limit:
            yield Finding(
                str(path),
                limit + 1,
                "TS101",
                f"{length} physical lines exceed the limit of {limit}.",
            )
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            yield Finding(str(path), exc.lineno or 1, "TS100", exc.msg)
            continue
        trees[path] = tree
        yield from source_findings(path, tree, policy["review-function-lines"])
    yield from import_findings(trees)
