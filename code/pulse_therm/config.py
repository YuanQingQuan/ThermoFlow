"""Release-local configuration: paths, constants, and diagnostic thresholds.

All paths are resolved relative to the release root, so the package runs from
any checkout location and on any operating system.  Importing this module has
no filesystem side effects.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G_DIR = ROOT / "G"
DATASET = ROOT / "data" / "local"
REPORTS = ROOT / "outputs"
CACHE = ROOT / "cache"

CURVES_PARQUET = DATASET / "lfa467_raw_curves.parquet"
SHOT_META_PARQUET = CACHE / "shot_meta.parquet"
SHOT_QC_PARQUET = DATASET / "shot_qc.parquet"
SHOT_QC_CSV = DATASET / "shot_qc.csv"
PROBE_CSV = DATASET / "probe_pairs.csv"

# Proteus uses -3.4e38 as the missing-value sentinel.
SENTINEL = 3.0e38

# Time-unit candidates: (name, multiplier to seconds).
TIME_UNITS = (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9))

# Cape-Lehmann constant.
CL_CONST = 0.1388

# Diagnostic thresholds.
PULSE_TRUNC_RATIO = 0.85          # measured pulse plateau / nominal width below this -> truncated
PULSE_EDGE_POINTS = 2             # pulse endpoints within this many points of the window edge -> truncated
WINDOW_RATIO_MIN = 3.0            # acquisition window / t_half below this -> too short
SAT_FLAT_POINTS = 5               # consecutive flat points (relative tolerance 1e-4) -> saturated
SAT_FLAT_RTOL = 1e-4
SIGMA_K = 5.0                     # noise multiplier for event detection
