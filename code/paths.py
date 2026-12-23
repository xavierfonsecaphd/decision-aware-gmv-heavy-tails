"""Repository paths. Every script writes its output to results/ and reads processed data from data/processed/."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def out(name):
    """Path of an output file in results/."""
    return RESULTS / name
