from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[4]
DATA_PATH: Path = PROJECT_ROOT / "Lernnavi"
M7_ROOT: Path = Path(__file__).resolve().parents[3]
PLOTS_DIR: Path = M7_ROOT / "plots"
