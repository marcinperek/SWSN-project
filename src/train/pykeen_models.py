from pykeen.pipeline import pipeline

from train.rdf2vec import train_rdf2vec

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


def main():
    for dataset in ["YAGO310", "FB15k237"]:
        for model in MODEL_NAMES:
            if model == "RDF2Vec":
                train_rdf2vec(dataset)
                continue

            print(f"Training {model} on {dataset}")
            res = pipeline(
                dataset=dataset,
                dataset_kwargs={"create_inverse_triples": model in INVERSE_MODELS},
                model=model,
                training_kwargs={"num_epochs": 200},
                stopper="early",
                random_seed=37,
            )
            res.save_to_directory(f"training/{dataset}/{model}")


if __name__ == "__main__":
    main()
