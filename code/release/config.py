"""Single source of truth for release paths and evaluation constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
PUBLIC = DATA / "public"
PROBES_V25 = DATA / "probes_v25"
LOCAL = DATA / "local"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
AUDIT = OUTPUTS / "audit"

MODEL_V25 = MODELS / "v25_locked.joblib"

# The paper's two-point protocol places probes at 50% and 80% of the
# already-measured temperature steps.  The one-point protocol uses 80%.
FRACS_TWO = (0.50, 0.80)
FRACS_ONE = (0.80,)

# Sampling temperature excludes the cold-support edge in the unseen cohort.
UNSEEN_MIN_QUERY_K = 323.15
UNSEEN_MIN_ANCHOR_K = 250.0

# Third-party sets whose database is also a training source.  Membership is
# declared at the database level, not inferred from DOI disjointness: the
# training corpus contains 166 teMatDb curves and 536 sysTEm curves.
SAME_DATABASE_AS_TRAINING = {
    "teMatDb_v1.1.6": "training corpus source 'teMatDb' (166 curves)",
    "sysTEm_This Work": "training corpus source 'sysTEm' (536 curves)",
    "sysTEm_ESTM": "training corpus source 'sysTEm' (536 curves)",
    "sysTEm_Extended MRL": "training corpus source 'sysTEm' (536 curves)",
}

# Sources whose provenance could not be resolved from the frozen metadata.
# They are reported separately and never counted as independent.
UNRESOLVED_PROVENANCE = {
    "KRICT_ESTM": "shares 6 normalized DOIs with sysTEm_ESTM; training membership unresolved",
    "UCSB_MRL": "shares 1 normalized DOI with Starrydata2_Unseen; training membership unresolved",
}
