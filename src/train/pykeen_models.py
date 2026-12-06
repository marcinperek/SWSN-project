from pykeen.pipeline import pipeline

MODEL_NAMES = (
    # original paper baselines
    "TransE",
    "RESCAL",
    "ComplEx",
    "DistMult",
    "ConvE",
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

for dataset in ["YAGO310", "FB15k237"]:
    for model in MODEL_NAMES:
        print(f"Training {model} on {dataset}")
        res = pipeline(
            dataset=dataset,
            model=model
        )
        res.save_to_directory(f"training/{dataset}/{model}")