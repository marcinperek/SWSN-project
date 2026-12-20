import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from embeddings.export import EMBEDDINGS_DIR, PROCESSED_DIR, ROOT, load_embeddings
from experiments.plots import FIGURES_DIR, plot_for_paper
from models.sdtype import SDType

RESULTS_DIR = ROOT / "results" / "classification"


THRESHOLDS = np.arange(0.01, 1.0, 0.01)
VALIDATION_SIZE = 0.2


def get_classifiers():
    return {
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=37)),
        "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(random_state=37, n_jobs=-1)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=-1)),
    }


def positive_proba(classifier, X):
    """(n_samples, n_labels) probability of each label being present, for any multi-label classifier"""
    proba = classifier.predict_proba(X)
    if not isinstance(proba, list):  # MLP returns one sigmoid column per label
        return proba
    # RF and KNN return one (n_samples, n_classes) array per label; a label that was
    # constant in the training data has a single column
    columns = []
    for p, classes in zip(proba, classifier.classes_):
        columns.append(p[:, list(classes).index(1)] if 1 in classes else np.zeros(len(p)))
    return np.column_stack(columns)


def best_threshold(y_true, scores):
    """Threshold on scores that maximizes weighted F1"""
    f1 = [f1_score(y_true, (scores >= t).astype(int), average="weighted", zero_division=0) for t in THRESHOLDS]
    return THRESHOLDS[int(np.argmax(f1))]


def scores_row(dataset, embedding, experiment, classifier, threshold, y_true, y_pred):
    return {
        "Dataset": dataset,
        "Embedding": embedding,
        "Experiment": experiment,
        "Classifier": classifier,
        "Threshold": threshold,
        "Precision": 100 * precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": 100 * recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-Measure": 100 * f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Macro-F1": 100 * f1_score(y_true, y_pred, average="macro", zero_division=0),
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

        X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=VALIDATION_SIZE, random_state=37)

        for name, classifier in get_classifiers().items():
            # pick the threshold on a validation part of the training set, then refit on all of it
            threshold = best_threshold(y_val, positive_proba(classifier.fit(X_fit, y_fit), X_val))
            scores = positive_proba(classifier.fit(X_train, y_train), X_test)
            y_pred = (scores >= threshold).astype(int)
            row = scores_row(dataset, model, experiment, name, threshold, y_test, y_pred)
            results.append(row)
            print(f"  {experiment:25} {name:15} F1 = {row['F1-Measure']:.1f}  macro-F1 = {row['Macro-F1']:.1f}"
                  f"  (threshold {threshold:.2f})")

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
        fit, val = train_test_split(train, test_size=VALIDATION_SIZE, random_state=37)

        # pick the threshold on a validation part of the training set, then refit on all of it
        sdtype = SDType().fit(experiment_triples, dict(zip(fit["entity"], fit["classes"])), labels.classes_)
        threshold = best_threshold(labels.transform(val["classes"]), sdtype.predict_proba(val["entity"]))

        sdtype = SDType().fit(experiment_triples, dict(zip(train["entity"], train["classes"])), labels.classes_)
        y_pred = (sdtype.predict_proba(test["entity"]) >= threshold).astype(int)
        row = scores_row(dataset, "SDType", experiment, "SDType", threshold, labels.transform(test["classes"]), y_pred)
        results.append(row)
        print(f"  {experiment:25} {'SDType':15} F1 = {row['F1-Measure']:.1f}  macro-F1 = {row['Macro-F1']:.1f}"
              f"  (threshold {threshold:.2f})")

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
        new = pd.DataFrame(rows).round({"Threshold": 2, "Precision": 1, "Recall": 1, "F1-Measure": 1, "Macro-F1": 1})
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
        ax.scatter(group["F1-Measure"], y, color=colors[embedding], marker=markers.get(classifier, "x"))

    ax.set_yticks(range(len(experiments)), experiments)
    ax.invert_yaxis()
    ax.set_xlabel("F1-Measure")
    ax.set_title(dataset)
    ax.grid(axis="x", alpha=0.3)

    # one legend for embedding colors, a second one below it for classifier markers
    embedding_handles = [Line2D([], [], color=color, marker="o", linestyle="", label=embedding)
                         for embedding, color in colors.items()]
    classifier_handles = [Line2D([], [], color="gray", marker=markers.get(classifier, "x"), linestyle="", label=classifier)
                          for classifier in results["Classifier"].unique()]
    embedding_legend = ax.legend(handles=embedding_handles, title="Embedding", fontsize=8, ncol=2,
                                 loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.add_artist(embedding_legend)
    ax.legend(handles=classifier_handles, title="Classifier", fontsize=8,
              loc="lower left", bbox_to_anchor=(1.01, 0))
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_file = FIGURES_DIR / f"classification_{dataset}.png"
    # grow the canvas to fit the legends outside the axes; the embedding legend was added with
    # add_artist, which the tight bbox ignores unless it is listed explicitly
    fig.savefig(out_file, dpi=150, bbox_inches="tight", bbox_extra_artists=[embedding_legend])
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
