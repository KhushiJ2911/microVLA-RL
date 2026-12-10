"""Require the shared failure guard at each paid Modal call site."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_METHODS = {"remote", "remote_gen", "map", "starmap", "spawn", "spawn_map"}


def guarded_calls(tree):
    imports_guard = any(
        isinstance(node, ast.ImportFrom) and node.module == "infra.spend"
        and any(alias.name == "assert_no_failure" and alias.asname is None for alias in node.names)
        for node in ast.walk(tree)
    )
    if not imports_guard:
        return set()
    guarded = set()
    for parent in ast.walk(tree):
        for _, block in ast.iter_fields(parent):
            if not isinstance(block, list):
                continue
            for guard, statement in zip(block, block[1:]):
                if not (isinstance(guard, ast.Expr) and isinstance(guard.value, ast.Call)
                        and isinstance(guard.value.func, ast.Name) and guard.value.func.id == "assert_no_failure"
                        and not guard.value.args and not guard.value.keywords):
                    continue
                if isinstance(statement, (ast.For, ast.AsyncFor)):
                    call = statement.iter
                elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
                    call = statement.value
                else:
                    continue
                if isinstance(call, ast.Await):
                    call = call.value
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    method = call.func.value if call.func.attr == "aio" else call.func
                    guarded.add(method)
    return guarded


def test_paid_modal_submissions_recheck_stage_failure_immediately_before_calling():
    sites, unguarded = [], []
    for directory in ("core", "infra", "methods", "scripts", "experiments"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            guarded = guarded_calls(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in SUBMISSION_METHODS:
                    site = f"{path.relative_to(ROOT)}:{node.lineno} .{node.attr}"
                    sites.append(site)
                    if node not in guarded:
                        unguarded.append(site)
    assert sites, "The sweep found no paid Modal submission sites"
    assert not unguarded, "Missing adjacent assert_no_failure() from infra.spend:\n" + "\n".join(unguarded)
