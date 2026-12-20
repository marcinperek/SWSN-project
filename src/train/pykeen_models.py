import argparse
from functools import partial
from pathlib import Path

import yaml
from pykeen.nn.init import initializer_resolver
from pykeen.pipeline import pipeline_from_config

from train.rdf2vec import train_rdf2vec

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "train_configs"

DATASETS = ("YAGO310", "FB15k237")
DATASET_FILE_NAMES = {"YAGO310": "yago3-10", "FB15k237": "fb15k-237"}

MODEL_NAMES = (
    # original paper baselines
    "TransE",
    "RESCAL",
    "ComplEx",
    "DistMult",
    "ConvE",
    "RDF2Vec",  # trained from external script
    # project comparison models
    "RotatE",
    "TuckER",
    "BoxE",
    "RGCN",
    "MuRE",
    "QuatE",
    "CompGCN",
    "CP",
    "PairRE",
    "NodePiece"
)

INVERSE_MODELS = ("ConvE", "CompGCN", "NodePiece")


def config_path(dataset, model):
    return CONFIG_DIR / f"{DATASET_FILE_NAMES[dataset]}-{model.lower()}.yaml"


def default_config(dataset, model):
    """PyKEEN defaults, used when no tuned config exists"""

    model_kwargs: dict = {}
    if model == "RESCAL":
        # default LpRegularizer weight=10 shrinks all embeddings to zero (collapse, hits@10=0).
        # regularizer must be named explicitly, otherwise PyKEEN ignores regularizer_kwargs
        model_kwargs["regularizer"] = "lp"
        model_kwargs["regularizer_kwargs"] = {"weight": 1e-4, "p": 2.0, "normalize": True}
        model_kwargs["embedding_dim"] = 100    # cost per dim in RESCAL grows quadratically, other are linear
    
    if model in ("TransE", "ComplEx", "DistMult"):
        model_kwargs["embedding_dim"] = 200
    
    return {
        "metadata": {"source": "pykeen defaults"},
        "pipeline": {
            "dataset": dataset,
            "dataset_kwargs": {"create_inverse_triples": model in INVERSE_MODELS},
            "model": model,
            "model_kwargs": model_kwargs,
            "training_kwargs": {"num_epochs": 200},
            "stopper": "early",
            "stopper_kwargs": {"use_tqdm": True},
            "evaluation_kwargs": {"use_tqdm": True},
        },
    }


def load_config(dataset, model):
    path = config_path(dataset, model)
    if not path.exists():
        print(f"No config at {path}, using PyKEEN defaults (run tune-pykeen to create one)")
        return default_config(dataset, model)
    config = yaml.safe_load(path.read_text())
    resolve_initializers(config["pipeline"].get("model_kwargs", {}))
    return config


def resolve_initializers(model_kwargs):
    """Models don't accept *_initializer_kwargs, so bind them into the initializer"""
    for prefix in ("entity", "relation"):
        kwargs = model_kwargs.pop(f"{prefix}_initializer_kwargs", None)
        if kwargs:
            initializer = initializer_resolver.lookup(model_kwargs[f"{prefix}_initializer"])
            model_kwargs[f"{prefix}_initializer"] = partial(initializer, **kwargs)


def train(dataset, model, epochs=None):
    config = load_config(dataset, model)
    pipeline_kwargs = config["pipeline"]
    if epochs is not None:
        pipeline_kwargs.setdefault("training_kwargs", {})["num_epochs"] = epochs

    print(f"Training {model} on {dataset} ({config['metadata'].get('source', config_path(dataset, model).name)})")
    result = pipeline_from_config(config, random_seed=37)
    result.save_to_directory(f"training/{dataset}/{model}")


def main():
    parser = argparse.ArgumentParser(description="Train PyKEEN models with configs from train_configs/")
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="repeatable; default: all")
    parser.add_argument("--model", action="append", help="repeatable; default: MODEL_NAMES")
    parser.add_argument("--epochs", type=int, help="override num_epochs from the config")
    args = parser.parse_args()

    for dataset in args.dataset or DATASETS:
        for model in args.model or MODEL_NAMES:
            try:
                if model == "RDF2Vec":
                    train_rdf2vec(dataset)
                else:
                    train(dataset, model, args.epochs)
            except Exception as e:
                print(f"Error training {model} on {dataset}: {e}")


if __name__ == "__main__":
    main()
