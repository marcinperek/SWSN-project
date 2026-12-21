"""Compare the embedding models of the original paper with the ones added in this project.

The best model of each group is the one with the lowest mean rank over all classification tasks
(dataset x experiment), each model scored with its best classifier on a task, as in the paper plots.

Two significance analyses, both one-sided (H1: the newer model is better):
  1. Across tasks: every added model against the best paper model, Wilcoxon signed-rank test over
     the tasks, Holm-corrected for the number of added models.
  2. Within each task: the best added model against the best paper model, paired bootstrap over the
     test entities, Holm-corrected for the number of tasks. Needs per-entity predictions, so the two
     winning classifiers are refitted with the same seeds as in classification.py.

The bootstrap only covers the variance of the test sample, not of embedding training or the split:
every model was trained once, as in the paper.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from embeddings.export import PROCESSED_DIR, ROOT, load_embeddings
from experiments.classification import (RESULTS_DIR, VALIDATION_SIZE, best_threshold, get_classifiers,
                                        positive_proba)

OUT_DIR = ROOT / "results" / "comparison"
DATASETS = ["fb15k-237", "yago3-10"]
PAPER_MODELS = ["TransE", "RESCAL", "ComplEx", "DistMult", "ConvE", "RDF2Vec"]
BASELINE = "SDType"
ALPHA = 0.05
N_BOOTSTRAP = 10_000
BOOTSTRAP_CHUNK = 500


def load_best_scores(score):
    """Best classifier per (dataset, experiment, model): one row each, with the classifier's name"""
    results = pd.concat([pd.read_csv(RESULTS_DIR / f"{dataset}.csv") for dataset in DATASETS])
    results = results[results["Embedding"] != BASELINE]
    return (results.sort_values(score, ascending=False, kind="stable")
            .drop_duplicates(["Dataset", "Experiment", "Embedding"]))


def holm(p_values):
    """Holm-Bonferroni adjusted p-values"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1.0)
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def predict_test(dataset, model, experiment, classifier_name, split):
    """Test labels and predictions of one classifier, reproducing classification.evaluate_model"""
    entities, vectors = load_embeddings(dataset, model)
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


def f1_from_counts(tp, fp, fn, support, score):
    """Weighted or macro F1 (in %) from per-label counts of shape (..., n_labels), zero_division=0"""
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    if score == "Macro-F1":
        return 100 * f1.mean(axis=-1)
    return 100 * (f1 * support).sum(axis=-1) / support.sum(axis=-1)


def task_score(y_true, y_pred, score):
    tp, fp, fn = (y_pred & y_true).sum(0), (y_pred & (1 - y_true)).sum(0), ((1 - y_pred) & y_true).sum(0)
    return f1_from_counts(tp, fp, fn, y_true.sum(0), score)


def paired_bootstrap(y_true, pred_old, pred_new, score, seed=37):
    """Observed difference new - old, its 95% CI and the one-sided p-value of H1: new > old"""
    hits = {name: (pred & y_true, pred & (1 - y_true), (1 - pred) & y_true)
            for name, pred in (("old", pred_old), ("new", pred_new))}

    def scores(weights):
        support = weights @ y_true
        return {name: f1_from_counts(weights @ tp, weights @ fp, weights @ fn, support, score)
                for name, (tp, fp, fn) in hits.items()}

    observed = task_score(y_true, pred_new, score) - task_score(y_true, pred_old, score)

    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, N_BOOTSTRAP, BOOTSTRAP_CHUNK):
        size = min(BOOTSTRAP_CHUNK, N_BOOTSTRAP - start)
        # how often each test entity is drawn in each resample
        weights = rng.multinomial(len(y_true), np.full(len(y_true), 1 / len(y_true)), size=size).astype(float)
        resampled = scores(weights)
        differences.append(resampled["new"] - resampled["old"])
    differences = np.concatenate(differences)

    p_value = (np.sum(differences <= 0) + 1) / (len(differences) + 1)
    low, high = np.percentile(differences, [2.5, 97.5])
    return observed, low, high, p_value


def select_best(best, score):
    """Best paper model and best added model by mean rank over tasks"""
    table = best.pivot_table(index=["Dataset", "Experiment"], columns="Embedding", values=score)
    mean_rank = table.rank(axis=1, ascending=False).mean()
    paper = [m for m in PAPER_MODELS if m in table.columns]
    added = [m for m in table.columns if m not in PAPER_MODELS]
    return table, mean_rank, mean_rank[paper].idxmin(), mean_rank[added].idxmin(), added


def across_tasks(table, mean_rank, best_old, added):
    rows = []
    for model in added:
        differences = table[model] - table[best_old]
        p_value = wilcoxon(table[model], table[best_old], alternative="greater").pvalue
        rows.append({
            "Model": model,
            "Mean rank": mean_rank[model],
            "Mean score": table[model].mean(),
            f"Mean diff vs {best_old}": differences.mean(),
            "Wins/Ties/Losses": f"{(differences > 0).sum()}/{(differences == 0).sum()}/{(differences < 0).sum()}",
            "p": p_value,
        })
    rows = pd.DataFrame(rows)
    rows["p (Holm)"] = holm(rows["p"])
    rows["Significant"] = rows["p (Holm)"] < ALPHA
    return rows.sort_values("Mean rank").reset_index(drop=True)


def within_tasks(best, best_old, best_new, score):
    rows = []
    for dataset in DATASETS:
        split = pd.read_csv(PROCESSED_DIR / dataset / "entity_split.tsv", sep="\t", dtype=str, keep_default_na=False)
        split["classes"] = split["classes"].str.split(",")
        for experiment in best.loc[best["Dataset"] == dataset, "Experiment"].unique():
            task = best[(best["Dataset"] == dataset) & (best["Experiment"] == experiment)].set_index("Embedding")
            print(f"  {dataset} / {experiment}")
            y_old, pred_old = predict_test(dataset, best_old, experiment, task.loc[best_old, "Classifier"], split)
            y_new, pred_new = predict_test(dataset, best_new, experiment, task.loc[best_new, "Classifier"], split)
            # both models must be scored on the same entities and labels for a paired test
            common = y_old.index.intersection(y_new.index)
            if len(common) < len(y_old) or len(common) < len(y_new):
                print(f"    only {len(common)} test entities have both embeddings, comparing on those")
            y_true = y_old.loc[common].to_numpy()
            pred_old = pred_old.loc[common].to_numpy()
            pred_new = pred_new.loc[common].to_numpy()

            old_score, new_score = task_score(y_true, pred_old, score), task_score(y_true, pred_new, score)
            for model, refitted in ((best_old, old_score), (best_new, new_score)):
                if abs(refitted - task.loc[model, score]) > 0.1:
                    print(f"    warning: refitted {model} scores {refitted:.1f}, "
                          f"the results file says {task.loc[model, score]:.1f}")

            difference, low, high, p_value = paired_bootstrap(y_true, pred_old, pred_new, score)
            rows.append({
                "Dataset": dataset,
                "Experiment": experiment,
                "Test entities": len(common),
                f"{best_old}": old_score,
                f"{best_old} classifier": task.loc[best_old, "Classifier"],
                f"{best_new}": new_score,
                f"{best_new} classifier": task.loc[best_new, "Classifier"],
                "Diff": difference,
                "95% CI": f"[{low:+.1f}, {high:+.1f}]",
                "p": p_value,
            })
    rows = pd.DataFrame(rows)
    rows["p (Holm)"] = holm(rows["p"])
    rows["Significant"] = rows["p (Holm)"] < ALPHA
    return rows


def save(table, name, caption):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"{name}.csv", index=False)
    # format every cell here: tabulate would otherwise re-parse "0.0236" as a number and round it
    formatted = table.copy().astype(object)
    for column in formatted.columns:
        if column.startswith("p"):
            formatted[column] = table[column].map(lambda p: f"{p:.4f}" if p >= 1e-4 else "<0.0001")
        elif table[column].dtype == bool:
            formatted[column] = table[column].map({True: "yes", False: "no"})
        elif pd.api.types.is_float_dtype(table[column]):
            formatted[column] = table[column].map(lambda x: f"{x:.1f}")
    markdown = formatted.to_markdown(index=False, disable_numparse=True)
    (OUT_DIR / f"{name}.md").write_text(f"{caption}\n\n{markdown}\n", encoding="utf-8")
    formatted.to_latex(OUT_DIR / f"{name}.tex", index=False, caption=caption, label=f"tab:{name}", escape=True)
    print(f"\n{caption}\n\n{markdown}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", default="F1-Measure", choices=["F1-Measure", "Macro-F1"])
    parser.add_argument("--skip-bootstrap", action="store_true",
                        help="only the across-task test, which needs no refitting")
    args = parser.parse_args()
    suffix = "macro" if args.score == "Macro-F1" else "weighted"

    best = load_best_scores(args.score)
    table, mean_rank, best_old, best_new, added = select_best(best, args.score)
    print(f"Tasks: {len(table)}. Best paper model: {best_old} (mean rank {mean_rank[best_old]:.2f}), "
          f"best added model: {best_new} (mean rank {mean_rank[best_new]:.2f})")

    save(across_tasks(table, mean_rank, best_old, added), f"methods_across_tasks_{suffix}",
         f"Added models vs the best paper model ({best_old}), {args.score} of the best classifier per task, "
         f"one-sided Wilcoxon signed-rank over {len(table)} tasks, Holm-corrected over {len(added)} models.")

    if not args.skip_bootstrap:
        print("Refitting the two best models for the paired bootstrap")
        save(within_tasks(best, best_old, best_new, args.score), f"methods_per_task_{suffix}",
             f"{best_new} (best added) vs {best_old} (best paper model) per task, {args.score}, one-sided paired "
             f"bootstrap over test entities ({N_BOOTSTRAP} resamples), Holm-corrected over tasks.")


if __name__ == "__main__":
    main()
