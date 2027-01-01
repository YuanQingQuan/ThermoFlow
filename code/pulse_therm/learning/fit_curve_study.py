"""Fit and freeze a public-only anchored thermal curve candidate."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .curve_model import CurveBasis
from .curve_training import calibrate, development_split, evaluate, fit_neural, fixed_prior, public_tasks, validation_score

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "data/public"
DEFAULT_OUT = ROOT / "outputs/legacy"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def put_json(path: Path, info: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def put_joblib(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    joblib.dump(value, tmp, compress=3)
    tmp.replace(path)


def train(out: Path, epochs: int, seed: int, device: str):
    out.mkdir(parents=True, exist_ok=True)
    train_path, val_path = PUBLIC / "train.parquet", PUBLIC / "val.parquet"
    source = pd.read_parquet(train_path)
    # The V21 table has no record-level evidence fields for a same-specimen,
    # same-state rho*Cp measurement. Retain transformed curves for evaluation
    # only, so estimated rho*Cp cannot silently become training supervision.
    _, all_train = public_tasks(source.loc[~source.synthetic].reset_index(drop=True))
    _, calibration = public_tasks(pd.read_parquet(val_path))
    selection, heldout = development_split(all_train, seed)
    for x, y in ((selection, heldout), (selection, calibration), (heldout, calibration)):
        if set(x.group) & set(y.group) or set(x.parent) & set(y.parent):
            raise ValueError("public development/calibration overlap")
    basis = CurveBasis.fit(selection.t, selection.support[:, 1], selection.delta, selection.valid)
    models, trials = {}, {}

    def train_trial(rank, loss):
        name = f"neural_{rank}_{loss}"
        decoder = replace(basis, rotation=basis.rotation[:, :rank])
        model, info = fit_neural(decoder, selection, heldout, loss, seed, epochs, device)
        models[name] = model
        trials[name] = dict(rank=rank, loss=loss, best_epoch=info["best_epoch"],
                            development_score=min(info["history"]), train_pairs=info["train_pairs"])
        print(name, trials[name], flush=True)

    for rank in (4, 6, 8):
        train_trial(rank, "balanced")
    best_base = min(trials, key=lambda name: trials[name]["development_score"])
    rank = trials[best_base]["rank"]
    for loss in ("tail", "turn", "pair", "direct"):
        train_trial(rank, loss)
    selected = min(trials, key=lambda name: trials[name]["development_score"])
    decoder = replace(basis, rotation=basis.rotation[:, :rank])
    for kind in ("ridge", "tree"):
        model = fixed_prior(decoder, selection, kind, seed)
        models[kind] = model
        mean, _ = evaluate(model, heldout)
        trials[kind] = dict(rank=rank, development_score=float(validation_score(heldout, mean)))
        print(kind, trials[kind], flush=True)
    # Compare candidate and ablations at the identical dev-fit budget. The selected
    # checkpoint itself is deployed, avoiding a different refit after selection.
    final = models[selected]
    interval = calibrate(final, calibration)
    criteria = dict(main_delta_floor=-0.01, weak_required=2, confidence=0.95)
    metadata = dict(
        version="v22_curve_direct", selected=selected, best_balanced=best_base, seed=seed,
        epochs=epochs, device=device, torch_version=str(torch.__version__),
        train_curves=len(selection.x), development_curves=len(heldout.x),
        train_doi_groups=len(set(selection.group)), development_doi_groups=len(set(heldout.group)),
        transformed_curves_excluded_from_fit=int(source.synthetic.sum()),
        fitted_direct_alpha_curves=int(np.sum(selection.x[:, 3] == 1)),
        development_direct_alpha_curves=int(np.sum(heldout.x[:, 3] == 1)),
        fit_group_digest=sha256("\n".join(sorted(set(selection.group))).encode()).hexdigest(),
        development_group_digest=sha256("\n".join(sorted(set(heldout.group))).encode()).hexdigest(),
        source_sha256={p.name: sha(p) for p in (train_path, val_path)},
        calibration=interval, noise_scale=final.noise_multiplier.tolist(),
        criteria=criteria, trials=trials,
    )
    put_joblib(out / "candidate.joblib", dict(model=final, metadata=metadata))
    put_joblib(out / "ablation_models.joblib", models)
    put_json(out / "training.json", metadata)
    print(f"Frozen {selected}, {sha(out / 'candidate.joblib')}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")
    torch.set_num_threads(5)
    train(args.out, args.epochs, args.seed, args.device)


if __name__ == "__main__":
    main()

