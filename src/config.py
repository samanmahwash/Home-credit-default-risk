from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, PROC = ROOT / "data", ROOT / "data" / "processed"
ART, FIG, REPORTS = ROOT / "artifacts", ROOT / "reports" / "figures", ROOT / "reports"
SEED = 42
TARGET, ID = "TARGET", "SK_ID_CURR"
for p in (PROC, ART, FIG):
    p.mkdir(parents=True, exist_ok=True)
