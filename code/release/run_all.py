"""One-command reproduction of every table and figure in the release.

This does NOT retrain the model.  It uses the locked V25 checkpoint and the
frozen point predictions, which is the exact layer the paper's numbers live on.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from . import config


def _run(module: str | None, script=None, label=""):
    print(f"\n=== {label} ===", flush=True)
    if module:
        cmd = [sys.executable, "-m", module]
    else:
        cmd = [sys.executable, str(script)]
    subprocess.run(cmd, cwd=config.ROOT / "code", check=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-peerreview", action="store_true",
                        help="skip the six peer-review response experiments")
    parser.add_argument("--skip-ne", action="store_true",
                        help="skip the thermoelectric screening suite (Table S31, Fig. 4)")
    parser.add_argument("--replay-panels", action="store_true",
                        help="also replay the Fig. 2-7 panel analyses")
    parser.add_argument("--refresh-manifest", action="store_true",
                        help="rewrite MANIFEST.sha256 after a deliberate input edit")
    args = parser.parse_args(argv)

    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "v25").mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "peerreview_response").mkdir(parents=True, exist_ok=True)

    # Theory and prospective-blind artifacts are deterministic functions of the
    # shipped inputs; regenerate them before the figure scripts consume them.
    _run(None, config.ROOT / "code" / "v25" / "exp1_two_band_bte.py", "two-band BTE simulation")
    _run(None, config.ROOT / "code" / "v25" / "exp2_blind_validation.py", "prospective blind validation")

    _run(None, config.ROOT / "code/v25/strict_probes.py", "paired strict probes")
    # The figure scripts consume frozen JSON/CSV results from outputs/v25.
    for p in (config.DATA / "benchmarks").glob("*"):
        if p.is_file() and p.suffix in {".json", ".csv"}:
            shutil.copy2(p, config.OUTPUTS / "v25" / p.name)

    if not args.skip_audit:
        _run("release.v25_audit", label="split / provenance audit")
    _run(None, config.ROOT / "code/v25/paired_s6.py", "paired thermal and electrical residuals")
    _run("release.fig1_stats", label="Fig. 1 corpus statistics")
    _run("release.replay_corpus", label="S2, S3, S11 and S14 corpus replay")
    _run("release.replay_doi", label="publication resampling")
    _run("release.replay_transport", label="S14 fixed-temperature fits")
    _run(None, config.ROOT / "code/v25/replay_dimension.py", "recompute S4 and S12")
    if args.replay_panels:
        _run("release.replay_panels", label="Fig. 2-7 panel replay")
        _run("release.compare_replay", label="replay vs frozen numeric comparison")

    if not args.skip_ne:
        _run(None, config.ROOT / "code/v25/exp_nature_energy/run_ne_thermoelectric_suite.py",
             "thermoelectric screening (S31, Fig. 4)")
        _run(None, config.ROOT / "code/v25/exp_nature_energy/plot_ne_thermoelectric_fig.py",
             "thermoelectric draft figure")

    if not args.skip_peerreview:
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/exp_pr1_ablations_and_ood_boundary.py",
             "peer-review ablations and OOD boundary")
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/exp_pr2_active_dopt_walltime.py",
             "peer-review active design and wall time")
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/exp_pr3_conformal_sharpness_temporal.py",
             "peer-review conformal sharpness and drift")
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/exp_pr4_noise_cp_doa_cost.py",
             "peer-review anchor noise, Cp, DOA, and compute audit")
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/plot_peerreview_response_figs.py",
             "peer-review response figures")
        _run(None, config.ROOT / "code/v25/exp_peerreview_response/test_v25_stress_fuzz.py",
             "V25 stress / fuzz tests")

    _run("release.paper_tables", label="supplementary tables")
    _run("release.v25_tables", label="tables")

    _run(None, config.ROOT / "code/v25/check_strict.py", "cross-table probe checks")
    if not args.skip_figures:
        _run("release.figures_manuscript", label="manuscript figures")
        _run(None, config.ROOT / "code" / "v25" / "draw_fig7_data.py",
             "Fig. 7 data-panel diagnostic")

    have_manuscript = (config.ROOT / "manuscript").exists()
    if have_manuscript:
        _run("release.check_paper", label="check paired paper rows")
        _run("release.archive_cells", label="prototype JSON checks")
        _run("release.experiment_index", label="paper evidence index")
    else:
        print("\n=== paper-side checks skipped (manuscript/ not included) ===", flush=True)
    if args.refresh_manifest:
        _run("release.make_manifest", label="rewrite checksum baseline")
    _run("release.verify", label="verification")


if __name__ == "__main__":
    main()
