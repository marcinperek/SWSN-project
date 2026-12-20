import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from embeddings.export import EMBEDDINGS_DIR, PROCESSED_DIR, ROOT, load_embeddings
from experiments.plots import FIGURES_DIR, plot_for_paper
from models.sdtype import SDType

RESULTS_DIR = ROOT / "results" / "classification"


def get_classifiers():
    return {
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=37),
        "Random Forest": RandomForestClassifier(random_state=37, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_jobs=-1),
    }


def evaluate_model(dataset, model, split):
    entities, vectors = load_embeddings(dataset, model)
    row_of = {entity: i for i, entity in enumerate(entities)}
    results = []

    for experiment, data in split.groupby("experiment", sort=False):
        missing = (~data["entity"].isin(row_of)).sum()
        if missing:
            print(f"  {experiment}: {missing} entities have no embedding, skipping them")
        data = data[data["entity"].isin(row_of)]
        train = data[data["split"] == "train"]
        test = data[data["split"] == "test"]

        X_train = vectors[[row_of[e] for e in train["entity"]]]
        X_test = vectors[[row_of[e] for e in test["entity"]]]
        labels = MultiLabelBinarizer().fit(data["classes"])
        y_train = labels.transform(train["classes"])
        y_test = labels.transform(test["classes"])

        for name, classifier in get_classifiers().items():
            y_pred = classifier.fit(X_train, y_train).predict(X_test)
            row = {
                "Dataset": dataset,
                "Embedding": model,
                "Experiment": experiment,
                "Classifier": name,
                "Precision": 100 * precision_score(y_test, y_pred, average="weighted", zero_division=0),
                "Recall": 100 * recall_score(y_test, y_pred, average="weighted", zero_division=0),
                "F1-Measure": 100 * f1_score(y_test, y_pred, average="weighted", zero_division=0),
            }
            results.append(row)
            print(f"  {experiment:25} {name:15} F1 = {row['F1-Measure']:.1f}")

    return results


def evaluate_sdtype(dataset, split):
    triples = pd.read_csv(PROCESSED_DIR / dataset / "train.tsv", sep="\t", header=None,
                          names=["head", "relation", "tail"], dtype=str, keep_default_na=False)
    results = []

    for experiment, data in split.groupby("experiment", sort=False):
        train = data[data["split"] == "train"]
        test = data[data["split"] == "test"]
        entities = set(data["entity"])
        experiment_triples = triples[triples["head"].isin(entities) | triples["tail"].isin(entities)]

        labels = MultiLabelBinarizer().fit(data["classes"])
        sdtype = SDType().fit(experiment_triples, dict(zip(train["entity"], train["classes"])), labels.classes_)
        scores = sdtype.predict_proba(test["entity"])
        y_test = labels.transform(test["classes"])

        best = None
        for threshold in np.arange(0.01, 1.0, 0.01):
            y_pred = (scores >= threshold).astype(int)
            f1 = 100 * f1_score(y_test, y_pred, average="weighted", zero_division=0)
            if best is None or f1 > best["F1-Measure"]:
                best = {
                    "Dataset": dataset,
                    "Embedding": "SDType",
                    "Experiment": experiment,
                    "Classifier": "SDType",
                    "Precision": 100 * precision_score(y_test, y_pred, average="weighted", zero_division=0),
                    "Recall": 100 * recall_score(y_test, y_pred, average="weighted", zero_division=0),
                    "F1-Measure": f1,
                }
        results.append(best)
        print(f"  {experiment:25} {'SDType':15} F1 = {best['F1-Measure']:.1f}")

    return results


def run(dataset, models):
    split = pd.read_csv(PROCESSED_DIR / dataset / "entity_split.tsv", sep="\t", dtype=str, keep_default_na=False)
    split["classes"] = split["classes"].str.split(",")

    if not models:
        models = sorted(path.stem for path in (EMBEDDINGS_DIR / dataset).glob("*.parquet")) + ["SDType"]

    results_file = RESULTS_DIR / f"{dataset}.csv"
    for model in models:
        print(f"{dataset} / {model}")
        if model == "SDType":
            rows = evaluate_sdtype(dataset, split)
        else:
            rows = evaluate_model(dataset, model, split)
        new = pd.DataFrame(rows).round(1)
        if results_file.exists():
            new = pd.concat([pd.read_csv(results_file), new])
        new = new.drop_duplicates(["Dataset", "Embedding", "Experiment", "Classifier"], keep="last")
        results_file.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(results_file, index=False)

    print(f"Saved to {results_file}")


def plot(dataset):
    results = pd.read_csv(RESULTS_DIR / f"{dataset}.csv")
    experiments = list(results["Experiment"].unique())
    colors = dict(zip(sorted(results["Embedding"].unique()), plt.get_cmap("tab20").colors))
    markers = {"MLP": "s", "Random Forest": "D", "KNN": "o", "SDType": "P"}

    fig, ax = plt.subplots(figsize=(10, 2 + 0.6 * len(experiments)))
    for (embedding, classifier), group in results.groupby(["Embedding", "Classifier"]):
        y = [experiments.index(e) for e in group["Experiment"]]
        ax.scatter(group["F1-Measure"], y, color=colors[embedding], marker=markers.get(classifier, "x"),
                   label=f"{embedding} / {classifier}")

    ax.set_yticks(range(len(experiments)), experiments)
    ax.invert_yaxis()
    ax.set_xlabel("F1-Measure")
    ax.set_title(dataset)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_file = FIGURES_DIR / f"classification_{dataset}.png"
    fig.savefig(out_file, dpi=150)
    print(f"Saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fb15k-237", "yago3-10"])
    parser.add_argument("--model", action="append",
                        help="model to evaluate, or SDType for the baseline (default: all exported + SDType)")
    parser.add_argument("--plot", action="store_true", help="only plot the saved results")
    parser.add_argument("--plot-for-paper", action="store_true",
                        help="only plot the saved results, naming just the lowest and highest models")
    parser.add_argument("--top", type=int, default=2, help="models to name on each side of the paper plot (default: 2)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")

    if args.plot:
        plot(args.dataset)
    elif args.plot_for_paper:
        plot_for_paper(pd.read_csv(RESULTS_DIR / f"{args.dataset}.csv"), "F1-Measure", "Classifier",
                       FIGURES_DIR / f"classification_{args.dataset}_paper.pdf", args.top, baseline="SDType")
    else:
        run(args.dataset, args.model)


if __name__ == "__main__":
    main()
