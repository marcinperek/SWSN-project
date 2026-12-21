"""Compare classification results of embeddings trained with and without hyperparameter optimization.

Only the models that have HPO results (results_hpo/classification/<dataset>.csv) are compared, each
scored with its best classifier on a task, separately with and without HPO.

Significance, two-sided (HPO can also make things worse):
  - Within each task: paired bootstrap over the test entities, Holm-corrected over all
    (dataset, model, experiment) comparisons. Needs per-entity predictions, so the best classifiers
    are refitted from embeddings/ and embeddings_hpo/ with the same seeds as in classification.py.
  - Overall: Wilcoxon signed-rank test over all (dataset, model, experiment) pairs. A test per model
    is not reported: with 4 experiments on FB15k-237 the smallest possible two-sided p is 0.125.

The bootstrap only covers the variance of the test sample, not of embedding training.
"""
import argparse

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from embeddings.export import EMBEDDINGS_DIR, PROCESSED_DIR, ROOT, load_embeddings
from experiments.classification import (RESULTS_DIR, VALIDATION_SIZE, best_threshold, get_classifiers,
                                        positive_proba)
from experiments.comparison_methods import ALPHA, BASELINE, DATASETS, N_BOOTSTRAP, holm, paired_bootstrap, save, \
    task_score

HPO_RESULTS_DIR = ROOT / "results_hpo" / "classification"
HPO_EMBEDDINGS_DIR = ROOT / "embeddings_hpo"
VARIANTS = {"No HPO": (RESULTS_DIR, EMBEDDINGS_DIR), "HPO": (HPO_RESULTS_DIR, HPO_EMBEDDINGS_DIR)}


def load_best_scores(score):
    """Best classifier per (dataset, experiment, model) for each variant, only for models that have HPO results"""
    best = {}
    for variant, (results_dir, _) in VARIANTS.items():
        results = pd.concat([pd.read_csv(results_dir / f"{dataset}.csv") for dataset in DATASETS
                             if (HPO_RESULTS_DIR / f"{dataset}.csv").exists()])
        results = results[results["Embedding"] != BASELINE]
        best[variant] = (results.sort_values(score, ascending=False, kind="stable")
                         .drop_duplicates(["Dataset", "Experiment", "Embedding"])
                         .set_index(["Dataset", "Embedding", "Experiment"]))
    # keep only (dataset, model, experiment) present in both, in the order of the HPO results
    common = best["HPO"].index.intersection(best["No HPO"].index, sort=False)
    # group rows by dataset and model, keeping the experiments in their original order
    order = pd.DataFrame(index=common).reset_index()
    order = order.sort_values(["Dataset", "Embedding"], kind="stable")
    common = pd.MultiIndex.from_frame(order)
    return best["No HPO"].loc[common], best["HPO"].loc[common]


def predict_test(dataset, model, experiment, classifier_name, split, embeddings_dir):
    """Test labels and predictions of one classifier, reproducing classification.evaluate_model"""
    entities, vectors = load_embeddings(dataset, model, embeddings_dir)
    row_of = {entity: i for i, entity in enumerate(entities)}
    data = split[(split["experiment"] == experiment) & split["entity"].isin(row_of)]
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]

    X_train = vectors[[row_of[e] for e in train["entity"]]]
    X_test = vectors[[row_of[e] for e in test["entity"]]]
    labels = MultiLabelBinarizer().fit(data["classes"])
    y_train = labels.transform(train["classes"])
    y_test = labels.transform(test["classes"])

    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=VALIDATION_SIZE, random_state=37)
    classifier = get_classifiers()[classifier_name]
    threshold = best_threshold(y_val, positive_proba(classifier.fit(X_fit, y_fit), X_val))
    y_pred = (positive_proba(classifier.fit(X_train, y_train), X_test) >= threshold).astype(int)
    return pd.DataFrame(y_test, index=test["entity"]), pd.DataFrame(y_pred, index=test["entity"])


def bootstrap_task(dataset, model, experiment, classifiers, split, score, reported):
    """Paired bootstrap HPO vs no HPO on one task; returns test size, both scores, diff, CI and two-sided p"""
    predictions = {}
    for variant, (_, embeddings_dir) in VARIANTS.items():
        predictions[variant] = predict_test(dataset, model, experiment, classifiers[variant], split, embeddings_dir)
    # both variants must be scored on the same entities for a paired test
    common = predictions["No HPO"][0].index.intersection(predictions["HPO"][0].index)
    y_true = predictions["No HPO"][0].loc[common].to_numpy()
    pred = {variant: p.loc[common].to_numpy() for variant, (_, p) in predictions.items()}

    scores = {variant: task_score(y_true, pred[variant], score) for variant in VARIANTS}
    for variant in VARIANTS:
        if abs(scores[variant] - reported[variant]) > 0.1:
            print(f"    warning: refitted {variant} scores {scores[variant]:.1f}, "
                  f"the results file says {reported[variant]:.1f}")

    # same seed in both directions, so the resamples are identical and the two one-sided p-values
    # combine into a two-sided one
    difference, low, high, p_greater = paired_bootstrap(y_true, pred["No HPO"], pred["HPO"], score)
    p_less = paired_bootstrap(y_true, pred["HPO"], pred["No HPO"], score)[3]
    return len(common), scores, difference, low, high, min(1.0, 2 * min(p_greater, p_less))


def per_task(no_hpo, hpo, score, bootstrap):
    rows = []
    splits = {}
    for dataset, model, experiment in hpo.index:
        key = (dataset, model, experiment)
        row = {
            "Dataset": dataset,
            "Model": model,
            "Experiment": experiment,
            "No HPO": no_hpo.loc[key, score],
            "No HPO classifier": no_hpo.loc[key, "Classifier"],
            "HPO": hpo.loc[key, score],
            "HPO classifier": hpo.loc[key, "Classifier"],
            "Diff": hpo.loc[key, score] - no_hpo.loc[key, score],
        }
        if bootstrap:
            if dataset not in splits:
                split = pd.read_csv(PROCESSED_DIR / dataset / "entity_split.tsv", sep="\t", dtype=str,
                                    keep_default_na=False)
                split["classes"] = split["classes"].str.split(",")
                splits[dataset] = split
            print(f"  {dataset} / {model} / {experiment}")
            classifiers = {"No HPO": row["No HPO classifier"], "HPO": row["HPO classifier"]}
            reported = {"No HPO": row["No HPO"], "HPO": row["HPO"]}
            n, _, _, low, high, p_value = bootstrap_task(dataset, model, experiment, classifiers, splits[dataset],
                                                         score, reported)
            row.update({"Test entities": n, "95% CI": f"[{low:+.1f}, {high:+.1f}]", "p": p_value})
        rows.append(row)

    rows = pd.DataFrame(rows)
    if bootstrap:
        rows["p (Holm)"] = holm(rows["p"])
        rows["Significant"] = rows["p (Holm)"] < ALPHA
    return rows


def per_model(rows):
    summary = []
    for (dataset, model), group in rows.groupby(["Dataset", "Model"], sort=False):
        diff = group["Diff"]
        entry = {
            "Dataset": dataset,
            "Model": model,
            "Mean no HPO": group["No HPO"].mean(),
            "Mean HPO": group["HPO"].mean(),
            "Mean diff": diff.mean(),
            "Better/Same/Worse": f"{(diff > 0).sum()}/{(diff == 0).sum()}/{(diff < 0).sum()}",
        }
        if "Significant" in group:
            better = (group["Significant"] & (diff > 0)).sum()
            worse = (group["Significant"] & (diff < 0)).sum()
            entry["Significantly better/worse"] = f"{better}/{worse}"
        summary.append(entry)
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", default="F1-Measure", choices=["F1-Measure", "Macro-F1"])
    parser.add_argument("--skip-bootstrap", action="store_true", help="only the score table, no refitting")
    args = parser.parse_args()
    suffix = "macro" if args.score == "Macro-F1" else "weighted"

    no_hpo, hpo = load_best_scores(args.score)
    models = list(hpo.index.get_level_values("Embedding").unique())
    print(f"Models with HPO results: {', '.join(models)} ({len(hpo)} model x task pairs)")
    if not args.skip_bootstrap:
        print("Refitting the best classifiers for the paired bootstrap")
    rows = per_task(no_hpo, hpo, args.score, bootstrap=not args.skip_bootstrap)

    overall = wilcoxon(rows["HPO"], rows["No HPO"]).pvalue
    print(f"Overall: mean diff {rows['Diff'].mean():+.2f}, two-sided Wilcoxon over {len(rows)} pairs p = {overall:.4f}")

    save(per_model(rows), f"hpo_per_model_{suffix}",
         f"{args.score} of the best classifier with and without HPO, averaged over experiments. "
         f"Over all {len(rows)} model x experiment pairs: mean diff {rows['Diff'].mean():+.1f}, "
         f"two-sided Wilcoxon signed-rank p = {overall:.4f}.")
    caption = f"{args.score} of the best classifier per experiment with and without HPO"
    if not args.skip_bootstrap:
        caption += (f", two-sided paired bootstrap over test entities ({N_BOOTSTRAP} resamples), "
                    f"Holm-corrected over {len(rows)} comparisons")
    save(rows, f"hpo_per_task_{suffix}", caption + ".")


if __name__ == "__main__":
    main()
