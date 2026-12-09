import ast
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(("name", "image_count"), [
    ("infra.modal_app", 1),
    ("infra.modal_sft", 1),
    ("infra.modal_posttrain", 2),
    ("infra.modal_tests", 0),  # Uses the rollout image and mounts the working tree as a directory.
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


def test_modal_pytest_returns_skip_counts_and_reasons(monkeypatch):
    from infra import modal_tests

    def run(command, **kwargs):
        assert command[-1] == "-q"
        report = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--junitxml=")))
        report.write_text("""<testsuites><testsuite>
            <testcase><skipped type="pytest.skip" message="v1 missing"/></testcase>
            <testcase><skipped type="pytest.skip" message="v1 missing"/></testcase>
            <testcase><skipped type="pytest.xfail" message="expected failure"/></testcase>
            <testcase><skipped message="demo cache missing"/></testcase>
            </testsuite></testsuites>""")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(modal_tests.subprocess, "run", run)
    exit_code, _, skips = modal_tests.run_pytest(["-q"])
    assert exit_code == 1
    assert skips == {"v1 missing": 2, "demo cache missing": 1}
