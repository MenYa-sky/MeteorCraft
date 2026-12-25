"""Dev tool: wrap Chinese string literals in tr() and verify nothing else changed.

Run with the project's Python 3.10 so positions match the app's parser:
    python scripts/i18n_codemod.py [--write] [--keys keys.json] FILE_OR_DIR...
A literal is left alone (and reported) when its value is also used as program logic anywhere in the
scanned files (comparison, dict key, subscript, str-method/re argument) or when it is a docstring.
"""
import ast
import json
import re
import sys
from pathlib import Path

CJK = re.compile("[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
LOGIC_CALLS = {"startswith", "endswith", "split", "rsplit", "replace", "index", "find", "count", "get", "pop",
               "setdefault", "strip", "lstrip", "rstrip", "match", "search", "fullmatch", "sub", "compile",
               "findall", "finditer"}
IMPORT = "from meteor_align.i18n import tr\n"


FILENAME = re.compile(r"^[^\s（）()]*\.(tiff?|png|jpe?g|json|npz|mcproj)$")


def is_text(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and CJK.search(node.value)


def logic_nodes(tree):
    """Literal nodes sitting in a position where their value drives behaviour."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            for side in [n.left, *n.comparators]:
                out += list(side.elts) if isinstance(side, (ast.Tuple, ast.List, ast.Set)) else [side]
        elif isinstance(n, ast.Dict):
            out += [k for k in n.keys if k is not None]
        elif isinstance(n, ast.Subscript):
            out.append(n.slice)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in LOGIC_CALLS:
            out += n.args
        elif isinstance(n, ast.MatchValue):
            out.append(n.value)
    return [n for n in out if is_text(n)]


def docstrings(tree):
    return {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and is_text(n.body[0].value)}


def template(node):
    """Return (key, [(name, expression)]) for an f-string, or None if it has nested fields."""
    parts, fields, seen = [], [], {}
    for v in node.values:
        if isinstance(v, ast.Constant):
            parts.append(v.value.replace("{", "{{").replace("}", "}}"))
            continue
        spec = ""
        if v.format_spec is not None:
            if not all(isinstance(s, ast.Constant) for s in v.format_spec.values):
                return None
            spec = ":" + "".join(s.value for s in v.format_spec.values)
        expr = ast.unparse(v.value)
        if expr not in seen:
            name = v.value.id if isinstance(v.value, ast.Name) and v.value.id != "text" else f"v{len(seen)}"
            seen[expr] = name
            fields.append((name, expr))
        conv = {-1: "", 115: "!s", 114: "!r", 97: "!a"}[v.conversion]
        parts.append("{" + seen[expr] + conv + spec + "}")
    return "".join(parts), fields


def span(lines, node):
    return (node.lineno - 1, len(lines[node.lineno - 1][:node.col_offset].decode()),
            node.end_lineno - 1, len(lines[node.end_lineno - 1][:node.end_col_offset].decode()))


def convert(path, logic_values, relative):
    source = path.read_text("utf-8-sig")
    tree = ast.parse(source)
    has_import = any(is_tr_import(s) for s in tree.body)
    if not has_import and any(isinstance(n, ast.Name) and n.id == "tr" or isinstance(n, ast.arg) and n.arg == "tr"
                              or isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "tr"
                              for n in ast.walk(tree)):
        return source, [], [], "name 'tr' already used"
    skip = {id(n) for n in logic_nodes(tree)} | docstrings(tree)
    lines_src = source.split("\n")
    for stmt in ast.walk(tree):  # `# i18n: keep` on a statement's first line leaves its literals alone
        if isinstance(stmt, ast.stmt) and "# i18n: keep" in lines_src[stmt.lineno - 1]:
            skip |= {id(n) for n in ast.walk(stmt) if is_text(n) or isinstance(n, ast.JoinedStr)}
    skip |= {id(n) for n in ast.walk(tree) if is_text(n) and FILENAME.match(n.value)}
    parents = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    in_fstring = {id(d) for j in ast.walk(tree) if isinstance(j, ast.JoinedStr) for d in ast.walk(j) if d is not j}
    wrapped, left, keys = [], [], []
    for n in ast.walk(tree):
        if not (is_text(n) or isinstance(n, ast.JoinedStr)):
            continue
        if id(n) in in_fstring:
            if is_text(n) and id(n) not in skip and not isinstance(parents.get(id(n)), ast.JoinedStr):
                left.append((n.lineno, "literal inside an f-string field"))
            continue  # handled (or reported) through the enclosing f-string
        parent = parents.get(id(n))
        if isinstance(parent, (ast.JoinedStr, ast.FormattedValue)):
            continue  # pieces of an f-string are handled through the f-string itself
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "tr":
            continue  # already wrapped
        if isinstance(n, ast.JoinedStr):
            if not any(isinstance(v, ast.Constant) and CJK.search(v.value) for v in n.values):
                continue
            t = template(n)
            value = t[0] if t else None
        else:
            t, value = None, n.value
        if id(n) in skip or value is None or (not isinstance(n, ast.JoinedStr) and value in logic_values):
            left.append((n.lineno, "logic/docstring/nested" if value is not None else "nested f-string field"))
            continue
        wrapped.append((n, t))
        keys.append(value)
    lines = source.encode().split(b"\n")
    text = source.split("\n")
    for n, t in sorted(wrapped, key=lambda w: (w[0].lineno, w[0].col_offset), reverse=True):
        l1, c1, l2, c2 = span(lines, n)
        old = "\n".join([text[l1][c1:], *text[l1 + 1:l2], text[l2][:c2]]) if l2 > l1 else text[l1][c1:c2]
        if t:
            call = "tr(" + json.dumps(t[0], ensure_ascii=False) + "".join(f", {a}={b}" for a, b in t[1]) + ")"
        else:
            call = "tr(" + old + ")"
        text[l1:l2 + 1] = [text[l1][:c1] + call + text[l2][c2:]]
    new = "\n".join(text)
    if wrapped and not has_import:
        new_tree = ast.parse(new)
        imports = [s for s in new_tree.body if isinstance(s, (ast.Import, ast.ImportFrom))
                   and not (isinstance(s, ast.ImportFrom) and s.module == "__future__")]
        text = new.split("\n")
        if imports:
            at = imports[0].lineno - 1
        else:  # no imports: go after the module docstring and any __future__ import
            head = [s for s in new_tree.body if docstring_or_future(s)]
            at = head[-1].end_lineno if head else 0
        text[at:at] = [(("from .i18n import tr" if relative else IMPORT)).rstrip()]
        new = "\n".join(text)
    verify(source, new, {(n.lineno, n.col_offset, n.end_lineno, n.end_col_offset) for n, _ in wrapped})
    return new, keys, left, None


def docstring_or_future(s):
    return (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)) \
        or (isinstance(s, ast.ImportFrom) and s.module == "__future__")


def is_tr_import(s):
    return isinstance(s, ast.ImportFrom) and (s.module or "").endswith("i18n") \
        and any(a.name == "tr" for a in s.names)


def verify(old, new, wrapped):
    """Old and new must be identical once every wrapped literal / tr(...) call becomes a placeholder."""
    class Old(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr":
                return ast.Name("S")
            pos = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0),
                   getattr(node, "end_lineno", 0), getattr(node, "end_col_offset", 0))
            return ast.Name("S") if pos in wrapped and isinstance(node, (ast.Constant, ast.JoinedStr)) \
                else self.generic_visit(node)

    class New(ast.NodeTransformer):
        def visit(self, node):
            node = self.generic_visit(node)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr":
                return ast.Name("S")
            return node
    old_tree, new_tree = ast.parse(old), ast.parse(new)
    new_tree.body = [s for s in new_tree.body if not (is_tr_import(s) and not any(is_tr_import(o) for o in old_tree.body))]
    if ast.dump(Old().visit(old_tree)) != ast.dump(New().visit(new_tree)):
        raise SystemExit("VERIFY FAILED: codemod changed more than string literals")


def main(argv):
    write = "--write" in argv
    keys_out = argv[argv.index("--keys") + 1] if "--keys" in argv else None
    args = [a for a in argv if not a.startswith("--") and a != keys_out]
    files = sorted(p for a in args for p in ([Path(a)] if Path(a).is_file() else Path(a).rglob("*.py"))
                   if "vendor" not in p.parts and p.name != "i18n.py")
    root = Path(__file__).resolve().parents[1]
    everything = {*files, *(q for d in ("src", "meteor_align", "scripts") for q in (root / d).rglob("*.py")
                            if "vendor" not in q.parts)}  # logic anywhere in the app blocks a value
    logic_values = set()
    for p in everything:
        logic_values |= {n.value for n in logic_nodes(ast.parse(p.read_text("utf-8-sig")))}
    all_keys, total_left = set(), 0
    for p in files:
        relative = "meteor_align" in p.parts and "src" not in p.parts
        new, keys, left, why = convert(p, logic_values, relative)
        all_keys |= set(keys)
        total_left += len(left)
        print(f"{p}: wrapped {len(keys)}, left {len(left)}" + (f"  [SKIPPED FILE: {why}]" if why else ""))
        for line, reason in left:
            print(f"    line {line}: {reason}")
        if write and keys:
            p.write_text(new, "utf-8", newline="")
    print(f"TOTAL wrapped {sum(1 for _ in all_keys)} unique keys; left {total_left}")
    if keys_out:
        Path(keys_out).write_text(json.dumps(sorted(all_keys), ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
