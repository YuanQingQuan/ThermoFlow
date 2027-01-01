"""Fit paired S23 controls against the fixed checkpoint."""
import json
from v25_finalize_and_benchmark import ROOT, replay_ablations

if __name__ == "__main__":
    target = ROOT / "outputs/replay/s23_refit.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    result = replay_ablations()
    target.write_text(json.dumps(result, indent=2), encoding="utf8")
