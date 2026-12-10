"""Conserva el punto de entrada del Integrante 4 para la figura de reanálisis."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    run_path(str(repo_root / "chart_reales.py"), run_name="__main__")
