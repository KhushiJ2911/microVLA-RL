import ast
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(("name", "image_count"), [
    ("infra.modal_app", 1),
    ("infra.modal_sft", 1),
    ("infra.modal_posttrain", 2),
    ("infra.modal_wandb", 1),
    ("infra.modal_power", 1),
    ("infra.modal_progress", 1),
    ("infra.modal_tests", 1),
])
def test_modal_image_sources_are_importable(name, image_count):
    """Check the declared mount lists without constructing images or contacting Modal."""
    module = import_module(name)
    module_path = Path(module.__file__).resolve()
    repo = module_path.parents[1]
    source_lists = [
        node.args for node in ast.walk(ast.parse(module_path.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_local_python_source"
    ]
    assert len(source_lists) == image_count
    for source_list in source_lists:
        assert source_list
        for source in source_list:
            dotted_name = ast.literal_eval(source)
            path = Path(import_module(dotted_name).__file__).resolve()
            assert path == repo.joinpath(*dotted_name.split(".")).with_suffix(".py")


@pytest.mark.parametrize("drawer_result", ["PASSED", "SKIPPED", "MISSING", "AMBIGUOUS"])
def test_modal_pytest_reports_required_node_outcomes_and_source(monkeypatch, tmp_path, drawer_result):
    from core import common
    from core.stage_test_evidence import REQUIRED_TESTS, passed_preflight, source_tree_hash
    from infra import modal_tests

    reference = tmp_path / "mounted-reference"
    sources = [reference / name for name in ("train.py", "bench/__init__.py", "bench/eval_libero.py", "uv.lock")]
    for path in sources:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# original reference\n")
    monkeypatch.setattr(common, "MICROVLA_ROOT", reference)
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    drawer, *other_required = (test.split("::") for test in REQUIRED_TESTS)
    edit_during_pytest = None

    def case(test, result=""):
        path, name = test
        return f'<testcase file="{path}" name="{name}">{result}</testcase>'

    def run(command, **kwargs):
        assert "-q" in command and command[-2:] == ["-o", "junit_family=xunit1"]
        report = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--junitxml=")))
        drawer_xml = {"PASSED": case(drawer), "SKIPPED": case(drawer, '<skipped message="renderer missing"/>'),
                      "MISSING": "", "AMBIGUOUS": case(drawer) * 2}[drawer_result]
        report.write_text(f"""<testsuites><testsuite>
            {drawer_xml}
            {''.join(case(test) for test in other_required)}
            <testcase><skipped type="pytest.skip" message="v1 missing"/></testcase>
            <testcase><skipped type="pytest.skip" message="v1 missing"/></testcase>
            <testcase><skipped type="pytest.xfail" message="expected failure"/></testcase>
            <testcase><skipped message="demo cache missing"/></testcase>
            </testsuite></testsuites>""")
        if edit_during_pytest is not None:
            edit_during_pytest.write_text("# modified reference\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(modal_tests.subprocess, "run", run)
    result, _, skips = modal_tests.run_pytest(["-q"], root=tmp_path)
    assert result["exit_code"] == 0
    expected = dict.fromkeys(REQUIRED_TESTS, "PASSED")
    expected[REQUIRED_TESTS[0]] = drawer_result
    assert result["required_tests"] == expected
    expected_skips = {"v1 missing": 2, "demo cache missing": 1}
    if drawer_result == "SKIPPED":
        expected_skips["renderer missing"] = 1
    assert skips == expected_skips
    original_hash = source_tree_hash(tmp_path)
    assert passed_preflight(result, original_hash) == (drawer_result == "PASSED")
    if drawer_result == "PASSED":
        for path in sources:
            original = path.read_text()
            edit_during_pytest = path
            changed, _, _ = modal_tests.run_pytest(["-q"], root=tmp_path)
            assert changed["source_tree_sha256"] is None
            assert not passed_preflight(result, source_tree_hash(tmp_path))
            path.write_text(original)
            assert passed_preflight(result, source_tree_hash(tmp_path))
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "changed"\n')
    assert not passed_preflight(result, source_tree_hash(tmp_path))
