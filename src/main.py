import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def static_analysis() -> None:
    try:
        mypy_sa()
        ruff_sa()
    except FileNotFoundError:
        print("Dev dependencies not installed\n Install with:"
                " pip install -e deploy[extra]")

def mypy_sa() -> None:
    print(" Running mypy...")
    tempdir = tempfile.gettempdir()
    target = Path(__file__).parent.parent.parent
    subprocess.run([sys.executable, "-m", "mypy",
                    target, "--cache-dir", tempdir],
                    check=False)

def ruff_sa() -> None:
    print(" Running ruff...")
    subprocess.run([sys.executable, "-m", "ruff", "check"], check=False)
    if Path(".ruff_cache").exists():
        shutil.rmtree(".ruff_cache")
