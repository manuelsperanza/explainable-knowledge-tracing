from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[4]
DATA_PATH: Path = PROJECT_ROOT / "Lernnavi"
EKT_ROOT: Path = Path(__file__).resolve().parents[3]
PLOTS_DIR: Path = EKT_ROOT / "plots"
