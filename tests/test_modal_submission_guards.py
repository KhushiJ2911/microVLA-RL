"""Require shared SDK loading and failure guards for Modal submissions."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_METHODS = {"remote", "remote_gen", "map", "starmap", "spawn", "spawn_map"}


def test_modal_sdk_imports_use_shared_loader():
    violations = []
    for directory in ("infra", "scripts", "core", "methods"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            relative = path.relative_to(ROOT)
            allowed = set()
            if relative == Path("infra/modal_app.py"):
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "import_modal":
                        allowed.update(ast.walk(node))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    modules = [node.module]
                else:
                    continue
                if node not in allowed and any(module.split(".", 1)[0] == "modal" for module in modules):
                    violations.append(f"{relative}:{node.lineno}")
    assert not violations, "Use the shared Modal SDK loader in infra.modal_app:\n" + "\n".join(violations)


def test_modal_calls_use_default_container_disk():
    paths = list(ROOT.glob("*.py"))
    for directory in ("core", "infra", "methods", "scripts", "experiments", "tests"):
        paths.extend((ROOT / directory).rglob("*.py"))
    violations = []
    for path in sorted(paths):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "ephemeral_disk":
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            if isinstance(node, ast.Dict):
                violations.extend(f"{path.relative_to(ROOT)}:{key.lineno}" for key in node.keys
                                  if isinstance(key, ast.Constant) and key.value == "ephemeral_disk")
    assert not violations, "Use the default Modal container disk:\n" + "\n".join(violations)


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
