"""Require shared SDK loading and failure guards for Modal submissions."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PHI_DIAGNOSTIC = Path("infra/modal_phi_diagnostic.py")
CACHE_CHECK = Path("infra/modal_cache_check.py")
DIAGNOSTICS = {PHI_DIAGNOSTIC, CACHE_CHECK, Path("infra/modal_demo_cache.py")}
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


def test_diagnostics_use_shared_loader_and_have_no_stage_failure_writer():
    for path in DIAGNOSTICS:
        tree = ast.parse((ROOT / path).read_bytes())
        nodes = list(ast.walk(tree))
        assert any(isinstance(node, ast.ImportFrom) and node.module == "infra.modal_app"
                   and any(alias.name == "modal" and alias.asname is None for alias in node.names)
                   for node in nodes), path
        names = {node.name for node in nodes if isinstance(node, ast.alias)}
        names.update(node.id for node in nodes if isinstance(node, ast.Name))
        names.update(node.attr for node in nodes if isinstance(node, ast.Attribute))
        assert names.isdisjoint({"stage_step", "record_failure", "stage_failure_path", "stage_failure_record",
                                 "DEFAULT_STAGE_FAILURE", "assert_no_failure"}), path
        assert not any(isinstance(node, ast.Constant) and isinstance(node.value, str) and "failure.json" in node.value
                       for node in nodes), path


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
            adjacent = list(zip(block, block[1:]))
            # try: guard() / except: archive and raise / else: SDK call.
            # The submission itself must stay outside the refusal handler.
            if isinstance(parent, ast.Try) and block is parent.body and block and parent.orelse:
                adjacent.append((block[-1], parent.orelse[0]))
            for guard, statement in adjacent:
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


def reserved_diagnostic_calls(tree):
    reserved = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            call = item.context_expr
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "reserve"):
                continue
            for statement in node.body:
                reserved.update(attr for attr in ast.walk(statement)
                                if isinstance(attr, ast.Attribute) and attr.attr == "remote"
                                and isinstance(attr.value, ast.Name) and attr.value.id == "worker")
    return reserved


def test_paid_modal_submissions_recheck_stage_failure_immediately_before_calling():
    sites, unguarded = [], []
    for directory in ("core", "infra", "methods", "scripts", "experiments"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            guarded = guarded_calls(tree)
            relative = path.relative_to(ROOT)
            if relative in DIAGNOSTICS:
                guarded.update(reserved_diagnostic_calls(tree))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in SUBMISSION_METHODS:
                    site = f"{relative}:{node.lineno} .{node.attr}"
                    sites.append(site)
                    if node not in guarded:
                        unguarded.append(site)
    assert sites, "The sweep found no paid Modal submission sites"
    assert not unguarded, "Missing Stage 1 guard or diagnostic reservation:\n" + "\n".join(unguarded)
