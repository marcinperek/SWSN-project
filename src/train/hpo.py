"""Tune hyperparameters with PyKEEN/Optuna for (dataset, model) pairs that have no config in train_configs/.

The best trial is written to train_configs/<dataset>-<model>.yaml, which train-pykeen picks up.
Studies are stored in training/hpo/<dataset>-<model>.db, so an interrupted run resumes where it stopped.
"""

import argparse
import json

import optuna
import yaml
from optuna.trial import TrialState
from pykeen.hpo import hpo_pipeline

from train.pykeen_models import (
    DATASET_FILE_NAMES,
    DATASETS,
    INVERSE_MODELS,
    MODEL_NAMES,
    ROOT,
    config_path,
)

HPO_DIR = ROOT / "training" / "hpo"
METRIC = "both.realistic.inverse_harmonic_mean_rank"


def tune(dataset, model, n_trials, epochs, timeout=None, loss="crossentropy"):
    name = f"{DATASET_FILE_NAMES[dataset]}-{model.lower()}"
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(HPO_DIR / f'{name}.db').as_posix()}"

    # resume: count finished trials from earlier runs, so --trials is the total per study
    try:
        study = optuna.load_study(study_name=name, storage=storage)
        done = sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in study.trials)
    except KeyError:
        done = 0
    if done:
        print(f"Resuming study {name}: {done}/{n_trials} trials done")

    result = hpo_pipeline(
        dataset=dataset,
        dataset_kwargs={"create_inverse_triples": model in INVERSE_MODELS},
        model=model,  # embedding_dim and model-specific ranges come from the model's hpo_default
        loss=loss,
        # AdamW, spelled as Adam: PyKEEN re-creates the optimizer from its param_groups, which for
        # torch.optim.AdamW contain `decoupled_weight_decay`, an argument AdamW.__init__ rejects
        optimizer="Adam",
        optimizer_kwargs={"decoupled_weight_decay": True, "weight_decay": 0.01},  # AdamW defaults
        optimizer_kwargs_ranges={"lr": {"type": float, "low": 1e-4, "high": 1e-1, "log": True}},
        training_loop="sLCWA",
        negative_sampler="basic",
        negative_sampler_kwargs_ranges={"num_negs_per_pos": {"type": int, "low": 1, "high": 512, "log": True}},
        training_kwargs={"num_epochs": epochs},
        training_kwargs_ranges={"batch_size": {"type": int, "low": 7, "high": 11, "scale": "power_two"}},
        stopper="early",
        stopper_kwargs={
            "frequency": 5,
            "patience": 2,
            "metric": "inverse_harmonic_mean_rank",
            "relative_delta": 0.002,
            "use_tqdm": True,  # show the validation runs, otherwise only the epoch bar is visible during them
        },
        metric=METRIC,
        direction="maximize",
        n_trials=max(n_trials - done, 1),
        timeout=timeout,
        study_name=name,
        storage=storage,
        load_if_exists=True,
    )
    result.save_to_directory(HPO_DIR / name)

    config = json.loads((HPO_DIR / name / "best_pipeline" / "pipeline_config.json").read_text())
    config["metadata"].update(title=f"{model} on {DATASET_FILE_NAMES[dataset]}", source="pykeen hpo", metric=METRIC)
    path = config_path(dataset, model)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Best {METRIC} = {result.study.best_value:.4f}, config written to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="repeatable; default: all")
    parser.add_argument("--model", action="append", help="repeatable; default: MODEL_NAMES")
    parser.add_argument("--trials", type=int, default=30, help="Optuna trials per pair (default: 30)")
    parser.add_argument("--epochs", type=int, default=100, help="max epochs per trial, early stopping applies (default: 100)")
    parser.add_argument("--timeout", type=int, help="seconds per pair")
    parser.add_argument("--loss", default="crossentropy", help="PyKEEN loss (default: crossentropy, as in LibKGE)")
    parser.add_argument("--overwrite", action="store_true", help="also tune pairs that already have a config")
    args = parser.parse_args()

    for dataset in args.dataset or DATASETS:
        for model in args.model or MODEL_NAMES:
            if model == "RDF2Vec":
                continue
            if config_path(dataset, model).exists() and not args.overwrite:
                print(f"Skipping {model} on {dataset}: {config_path(dataset, model).name} exists")
                continue
            print(f"Tuning {model} on {dataset}")
            tune(dataset, model, args.trials, args.epochs, args.timeout, args.loss)


if __name__ == "__main__":
    main()
