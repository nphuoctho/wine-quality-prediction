from pathlib import Path


def get_project_root() -> Path:
    project_root = Path(__file__).resolve()
    while not (project_root / "pyproject.toml").exists():
        project_root = project_root.parent

    return project_root
