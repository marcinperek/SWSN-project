import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pykeen.triples import TriplesFactory

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT / "training"
EMBEDDINGS_DIR = ROOT / "embeddings"
PROCESSED_DIR = ROOT / "data" / "processed"

DATASET_NAMES = {"FB15k237": "fb15k-237", "YAGO310": "yago3-10"}


def get_entity_vectors(model):
    """Return a real (n_entities, dim) matrix for any PyKEEN model"""
    parts = []
    with torch.no_grad():
        for representation in model.entity_representations:
            x = representation(indices=None)
            if x.ndim == 1:  # ConvE and MuRE have more than one model.entity_representations
                continue
            if x.is_complex():  # ComplEx, RotatE
                x = torch.cat([x.real, x.imag], dim=-1)
            parts.append(x.reshape(len(x), -1))
    return torch.cat(parts, dim=1).detach().float().numpy()


def save_embeddings(path, entities, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"entity": entities, "vector": list(np.asarray(vectors, dtype=np.float32))})
    table.to_parquet(path, index=False)


def load_embeddings(dataset, model, embeddings_dir=EMBEDDINGS_DIR):
    table = pd.read_parquet(Path(embeddings_dir) / dataset / f"{model}.parquet")
    return list(table["entity"]), np.stack(table["vector"]).astype(np.float32)


def export_model(model_dir, out_path):
    model = torch.load(model_dir / "trained_model.pkl", map_location="cpu", weights_only=False)
    model.eval()
    triples = TriplesFactory.from_path_binary(model_dir / "training_triples")
    entities = [triples.entity_id_to_label[i] for i in range(triples.num_entities)]
    vectors = get_entity_vectors(model)
    save_embeddings(out_path, entities, vectors)
    return entities, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="export only this model, e.g. TransE")
    args = parser.parse_args()

    for model_file in sorted(TRAINING_DIR.glob("*/*/trained_model.pkl")):
        model_dir = model_file.parent
        model_name = model_dir.name
        if args.model and model_name != args.model:
            continue
        dataset = DATASET_NAMES.get(model_dir.parent.name, model_dir.parent.name)

        entities, vectors = export_model(model_dir, EMBEDDINGS_DIR / dataset / f"{model_name}.parquet")
        print(f"{dataset}/{model_name}: {vectors.shape[0]} entities, dim {vectors.shape[1]}")

        split_file = PROCESSED_DIR / dataset / "entity_split.tsv"
        if split_file.exists():
            needed = set(pd.read_csv(split_file, sep="\t", dtype=str, keep_default_na=False)["entity"])
            found = len(needed & set(entities))
            print(f"  {found}/{len(needed)} entities from entity_split.tsv have a vector")


if __name__ == "__main__":
    main()
