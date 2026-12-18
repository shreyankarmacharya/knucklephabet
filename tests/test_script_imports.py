"""Scripts that run something never import one another. What they share lives in scripts/lab/ or in the library modules,
so changing one experiment can never quietly change another."""

import ast
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def runnable() -> set[str]:
    return {p.stem for p in SCRIPTS.glob("*.py") if '__name__ == "__main__"' in p.read_text()}


def test_no_script_imports_a_script_that_runs_something() -> None:
    scripts = runnable()
    found = []
    for path in sorted([*SCRIPTS.glob("*.py"), *SCRIPTS.glob("lab/*.py")]):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module in scripts:
                found.append(f"{path.name} imports {node.module}")
            elif isinstance(node, ast.Import):
                found += [f"{path.name} imports {a.name}" for a in node.names if a.name in scripts]
    assert found == []


def test_lab_runs_nothing() -> None:
    assert not [p.name for p in (SCRIPTS / "lab").glob("*.py") if '__name__ == "__main__"' in p.read_text()]
