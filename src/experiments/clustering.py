"""Run the Jain et al. (ESWC 2021) clustering protocol on exported embeddings."""

import argparse
import sys
from contextlib import nullcontext
from csv import DictReader
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import fastcluster
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import cut_tree, fcluster
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, KMeans, OPTICS, SpectralClustering, cluster_optics_xi
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    mutual_info_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors

from embeddings.export import EMBEDDINGS_DIR, ROOT, load_embeddings
from experiments.plots import FIGURES_DIR, plot_for_paper
from utils.levels import LEVELS


EXPERIMENTS = {"fb15k-237": LEVELS["Freebase"], "yago3-10": LEVELS["Yago"]}
TYPES_FILES = {
    "fb15k-237": ROOT / "data/external/fb15k-237/freebaseTypes.tsv",
    "yago3-10": ROOT / "data/external/yago3-10/yagoTransitiveType.tsv",
}
RESULTS_DIR = ROOT / "results/clustering"
SPECTRAL_NEIGHBORS = 10
VECTOR_WARD_MIN_ENTITIES = 20_000
GPU_WARD_BATCH_DISTANCES = 2**26  # 0.5 GB of float64 distances at a time
ITERATIVE_SPECTRAL_MIN_ENTITIES = 10_000
RESULT_KEY = ("Dataset", "Embedding", "Experiment", "Method")


def read_types(path, class_ids):
    """Keep the source file's order of first occurrence for each relevant class."""
    members = {}
    source = nullcontext(sys.stdin) if path == "-" else Path(path).open(encoding="utf-8")
    with source as stream:
        for line in stream:
            fields = line.split()
            if len(fields) == 2:
                entity, class_id = fields
            elif len(fields) >= 3 and fields[1].strip("<>") == "rdf:type":
                entity, class_id = fields[0], fields[2]
            elif len(fields) >= 4 and fields[2].strip("<>") == "rdf:type":
                entity, class_id = fields[1], fields[3]
            else:
                continue

            class_id = class_id.strip("<>")
            if class_id in class_ids:
                members.setdefault(class_id, set()).add(entity.strip("<>"))
    return members


def match_entities(members, experiment_classes, row_of):
    """Assign one class per entity, using the first eligible class in source order."""
    labels = {}
    for class_id, entities in members.items():
        if class_id in experiment_classes:
            for entity in sorted(entities):
                if entity in row_of:
                    labels.setdefault(row_of[entity], class_id)
    return list(labels), list(labels.values())


class VectorWard:
    """Apply Ward linkage directly to vectors without a quadratic distance matrix."""

    def __init__(self, class_count):
        self.class_count = class_count

    def fit_predict(self, vectors):
        tree = fastcluster.linkage_vector(vectors, method="ward")
        labels = fcluster(tree, self.class_count, criterion="maxclust")
        if len(np.unique(labels)) != self.class_count:
            # Cutting by cluster count preserves k if several merges have the same distance.
            labels = cut_tree(tree, n_clusters=self.class_count).ravel()
        return labels


class GpuWard:
    """Apply Ward linkage on the GPU by merging all pairs of mutual nearest clusters in each round.

    Ward distances never shrink below the merged ones, so this builds the same tree as merging
    the closest pair one at a time, unless distances are tied.
    """

    def __init__(self, class_count):
        self.class_count = class_count

    def fit_predict(self, vectors):
        count = len(vectors)
        centers = torch.as_tensor(vectors, dtype=torch.float64, device="cuda")
        centers = centers - centers.mean(0)  # smaller norms reduce rounding errors
        sizes = torch.ones(count, dtype=torch.float64, device="cuda")
        nearest = torch.full((count,), -1, device="cuda")
        heights = torch.full((count,), torch.inf, dtype=torch.float64, device="cuda")
        active = torch.arange(count, device="cuda")
        stale = active  # clusters whose nearest cluster has to be found again
        merges = []

        while len(active) > 1:
            self.update_nearest(centers, sizes, active, stale, nearest, heights)

            neighbor = nearest[active]
            left = active[(nearest[neighbor] == active) & (active < neighbor)]
            if not len(left):
                # Ties or rounding can leave no mutual pair. Merge the closest one to keep going.
                left = active[heights[active].argmin()].view(1)
            right = nearest[left]
            merges.append((left, right, heights[left]))

            left_sizes, right_sizes = sizes[left], sizes[right]
            merged_sizes = left_sizes + right_sizes
            merged = centers[left] * left_sizes[:, None] + centers[right] * right_sizes[:, None]
            centers[left] = merged / merged_sizes[:, None]
            sizes[left] = merged_sizes

            removed = torch.zeros(count, dtype=torch.bool, device="cuda")
            removed[right] = True
            changed = removed.clone()
            changed[left] = True
            active = active[~removed[active]]
            stale = active[changed[active] | changed[nearest[active]]]

        # Keep the lowest merges, so that exactly class_count clusters remain.
        left, right, height = (torch.cat(parts).cpu().numpy() for parts in zip(*merges))
        kept = np.argsort(height, kind="stable")[:count - self.class_count]
        graph = coo_array((np.ones(len(kept)), (left[kept], right[kept])), shape=(count, count))
        return connected_components(graph, directed=False)[1]

    @staticmethod
    def update_nearest(centers, sizes, active, stale, nearest, heights):
        active_centers, active_sizes = centers[active], sizes[active]
        active_norms = (active_centers ** 2).sum(1)
        for batch in stale.split(max(1, GPU_WARD_BATCH_DISTANCES // len(active))):
            batch_centers, batch_sizes = centers[batch], sizes[batch][:, None]
            # In-place steps of |a - b|^2 * size_a * size_b / (size_a + size_b)
            distances = (batch_centers @ active_centers.T).mul_(-2).add_(active_norms)
            distances.add_((batch_centers ** 2).sum(1)[:, None]).clamp_(min=0)
            distances.mul_(batch_sizes).mul_(active_sizes).div_(batch_sizes + active_sizes)
            rows = torch.arange(len(batch), device="cuda")
            distances[rows, torch.searchsorted(active, batch)] = torch.inf
            heights[batch], positions = distances.min(1)
            nearest[batch] = active[positions]


class GpuOPTICS:
    """Run scikit-learn's OPTICS (Euclidean, unlimited max_eps, xi extraction) with the main loop on the GPU."""

    def __init__(self, min_samples):
        self.min_samples = min_samples

    def fit_predict(self, vectors):
        decimals = np.finfo(np.float64).precision
        neighbors = NearestNeighbors(n_neighbors=self.min_samples).fit(vectors)
        core = np.around(neighbors.kneighbors(vectors)[0][:, -1], decimals=decimals)

        count = len(vectors)
        points = torch.as_tensor(vectors, dtype=torch.float64, device="cuda")
        core = torch.as_tensor(core, device="cuda")
        indices = torch.arange(count, device="cuda")
        processed = torch.zeros(count, dtype=torch.bool, device="cuda")
        ordering = torch.empty(count, dtype=torch.long, device="cuda")
        predecessor = torch.full((count,), -1, device="cuda")
        reachability = torch.full((count,), torch.inf, dtype=torch.float64, device="cuda")
        pending = reachability.clone()  # reachability of unprocessed points, inf for processed ones

        point = indices[:1]
        for step in range(count):
            if step:
                # argmin may return any tied index on the GPU, but scikit-learn takes the first.
                point = torch.where(pending == pending.min(), indices, count).min().view(1)
            ordering[step] = point[0]
            processed[point] = True
            reachability[point] = pending[point]
            pending[point] = torch.inf

            distances = torch.cdist(points[point], points, compute_mode="donot_use_mm_for_euclid_dist")[0]
            distances = torch.round(torch.maximum(distances, core[point]), decimals=decimals)
            improved = (distances < pending) & ~processed
            pending = torch.where(improved, distances, pending)
            predecessor = torch.where(improved, point, predecessor)

        labels, _ = cluster_optics_xi(
            reachability=reachability.cpu().numpy(),
            predecessor=predecessor.cpu().numpy(),
            ordering=ordering.cpu().numpy(),
            min_samples=self.min_samples,
        )
        return labels


def methods(class_count, entity_count=0):
    ward = AgglomerativeClustering(n_clusters=class_count, linkage="ward", metric="euclidean")
    if torch.cuda.is_available():
        ward = GpuWard(class_count)
    elif entity_count >= VECTOR_WARD_MIN_ENTITIES:
        ward = VectorWard(class_count)

    spectral = SpectralClustering(
        n_clusters=class_count,
        affinity="nearest_neighbors",
        n_neighbors=SPECTRAL_NEIGHBORS,
        n_init=100,
        assign_labels="kmeans",
    )
    if entity_count >= ITERATIVE_SPECTRAL_MIN_ENTITIES:
        spectral.set_params(eigen_solver="lobpcg", eigen_tol=1e-8)

    return {
        # Preserve the dense-input defaults of scikit-learn 0.24 used in this era.
        "K-Means": KMeans(n_clusters=class_count, random_state=0, n_init=10, algorithm="elkan"),
        "OPTICS": GpuOPTICS(min_samples=2) if torch.cuda.is_available() else OPTICS(min_samples=2),
        "Agglomerative": ward,
        "Spectral": spectral,
    }


def evaluate(vectors, labels, selected=None):
    labels_true, classes = pd.factorize(np.asarray(labels))
    class_count = len(classes)
    # The reference code passes a list of Python floats to scikit-learn.
    vectors = np.asarray(vectors, dtype=np.float64)
    for name, estimator in methods(class_count, len(vectors)).items():
        if selected is not None and name not in selected:
            continue

        start = monotonic()
        labels_pred = estimator.fit_predict(vectors)
        duration = monotonic() - start
        implementation = type(estimator).__name__
        if name == "Spectral" and estimator.eigen_solver:
            implementation += f" ({estimator.eigen_solver})"
        homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(labels_true, labels_pred)
        yield {
            "Method": name,
            "Entities": len(labels_true),
            "Classes": class_count,
            "ARI": adjusted_rand_score(labels_true, labels_pred),
            "NMI": normalized_mutual_info_score(labels_true, labels_pred, average_method="arithmetic"),
            "V-Measure": v_measure,
            "Homogeneity": homogeneity,
            "Completeness": completeness,
            "MI": mutual_info_score(labels_true, labels_pred),
            "Implementation": implementation,
            "Fit Seconds": round(duration, 3),
        }


def run(dataset, model_digests, experiments, members, embeddings_dir, selected, completed, types_digest):
    for model, embedding_digest in model_digests.items():
        entities, vectors = load_embeddings(dataset, model, embeddings_dir)
        row_of = {entity: index for index, entity in enumerate(entities)}
        for experiment, classes in experiments.items():
            pending = [method for method in selected if (dataset, model, experiment, method) not in completed]
            if not pending:
                continue

            rows, labels = match_entities(members, classes, row_of)
            if len(rows) < 2:
                print(f"Skipping {model} / {experiment}: only {len(rows)} matched entities.", file=sys.stderr)
                continue
            if len(rows) < SPECTRAL_NEIGHBORS and "Spectral" in pending:
                print(f"Skipping Spectral for {model} / {experiment}: only {len(rows)} matched entities.", file=sys.stderr)
                pending.remove("Spectral")
            if not pending:
                continue

            print(f"{model} / {experiment}: {len(rows)} matched entities", flush=True)
            for scores in evaluate(vectors[rows], labels, pending):
                print(f"{model} / {experiment} / {scores['Method']}: NMI = {scores['NMI']:.3f}", flush=True)
                yield {
                    "Dataset": dataset, "Embedding": model, "Experiment": experiment, **scores,
                    "Types SHA256": types_digest, "Embeddings SHA256": embedding_digest,
                }


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_completed(output, dataset, types_digest, model_digests):
    completed = {}
    with output.open(encoding="utf-8", newline="") as stream:
        reader = DictReader(stream)
        required = {*RESULT_KEY, "Types SHA256", "Embeddings SHA256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{output} lacks input checksums. Choose a new --output to start this run.")
        for row in reader:
            if row["Dataset"] != dataset or row["Types SHA256"] != types_digest:
                raise ValueError(f"{output} uses a different dataset or types file. Choose a new --output.")
            model = row["Embedding"]
            if model in model_digests and row["Embeddings SHA256"] != model_digests[model]:
                raise ValueError(f"Embedding export for {model} has changed. Choose a new --output.")
            completed[tuple(row[field] for field in RESULT_KEY)] = row
    return completed


def write_results(output, rows):
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        pd.DataFrame(rows).to_csv(temporary_path, index=False)
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def plot(dataset, results_file):
    results = pd.read_csv(results_file)
    experiments = list(results["Experiment"].unique())
    colors = dict(zip(sorted(results["Embedding"].unique()), plt.get_cmap("tab20").colors))
    markers = {"K-Means": "o", "OPTICS": "D", "Agglomerative": "s", "Spectral": "^"}

    fig, ax = plt.subplots(figsize=(10, 2 + 0.6 * len(experiments)))
    for (embedding, method), group in results.groupby(["Embedding", "Method"]):
        y = [experiments.index(e) for e in group["Experiment"]]
        ax.scatter(group["NMI"], y, color=colors[embedding], marker=markers.get(method, "x"))

    ax.set_yticks(range(len(experiments)), experiments)
    ax.invert_yaxis()
    ax.set_xlabel("NMI")
    ax.set_title(dataset)
    ax.grid(axis="x", alpha=0.3)

    # one legend for embedding colors, a second one below it for method markers
    embedding_handles = [Line2D([], [], color=color, marker="o", linestyle="", label=embedding)
                         for embedding, color in colors.items()]
    method_handles = [Line2D([], [], color="gray", marker=markers.get(method, "x"), linestyle="", label=method)
                          for method in results["Method"].unique()]
    embedding_legend = ax.legend(handles=embedding_handles, title="Embedding", fontsize=8, ncol=2,
                                 loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.add_artist(embedding_legend)
    ax.legend(handles=method_handles, title="Method", fontsize=8,
              loc="lower left", bbox_to_anchor=(1.01, 0))
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_file = FIGURES_DIR / f"clustering_{dataset}.png"
    # grow the canvas to fit the legends outside the axes; the embedding legend was added with
    # add_artist, which the tight bbox ignores unless it is listed explicitly
    fig.savefig(out_file, dpi=150, bbox_inches="tight", bbox_extra_artists=[embedding_legend])
    print(f"Saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=EXPERIMENTS)
    parser.add_argument("--model", action="append", help="exported model to run (default: all available exports)")
    parser.add_argument("--experiment", help="experiment to run (default: all experiments for this dataset)")
    parser.add_argument("--method", action="append", choices=methods(1), help="method to run (default: all)")
    parser.add_argument("--types-file", help="entity types TSV, or '-' to read it from standard input")
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--output", type=Path, help="CSV path (default: results/clustering/<dataset>.csv)")
    parser.add_argument("--resume", action="store_true", help="keep finished rows with the same input files")
    parser.add_argument("--plot", action="store_true", help="only plot the saved NMI scores")
    parser.add_argument("--plot-for-paper", action="store_true",
                        help="only plot the saved NMI scores, naming just the lowest and highest models")
    parser.add_argument("--top", type=int, default=2, help="models to name on each side of the paper plot (default: 2)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")

    output = args.output or RESULTS_DIR / f"{args.dataset}.csv"
    if args.plot or args.plot_for_paper:
        if not output.is_file():
            parser.error(f"no clustering results in {output}. Run the clustering first.")
        if args.plot:
            plot(args.dataset, output)
        if args.plot_for_paper:
            plot_for_paper(pd.read_csv(output), "NMI", "Method",
                           FIGURES_DIR / f"clustering_{args.dataset}_paper.pdf", args.top)
        return

    experiments = EXPERIMENTS[args.dataset]
    if args.experiment:
        if args.experiment not in experiments:
            parser.error(f"unknown experiment {args.experiment!r}. Available: {', '.join(experiments)}")
        experiments = {args.experiment: experiments[args.experiment]}

    types_file = args.types_file or str(TYPES_FILES[args.dataset])
    if types_file != "-" and not Path(types_file).is_file():
        parser.error(f"type file not found: {types_file}. Supply the source mapping with --types-file.")
    if args.resume and types_file == "-":
        parser.error("--resume requires a types file on disk to verify its checksum.")

    model_dir = args.embeddings_dir / args.dataset
    available = {path.stem for path in model_dir.glob("*.parquet")}
    models = list(dict.fromkeys(args.model)) if args.model else sorted(available)
    if not available:
        parser.error(f"no Parquet embedding exports in {model_dir}. Run export-embeddings first.")
    missing = set(models) - available
    if missing:
        parser.error(f"missing embedding exports in {model_dir}: {', '.join(sorted(missing))}")

    types_digest = sha256(types_file) if types_file != "-" else ""
    model_digests = {model: sha256(model_dir / f"{model}.parquet") for model in models}
    completed = {}
    if args.resume and output.is_file():
        try:
            completed = read_completed(output, args.dataset, types_digest, model_digests)
        except ValueError as error:
            parser.error(str(error))

    class_ids = {class_id for classes in experiments.values() for class_id in classes}
    members = read_types(types_file, class_ids)
    selected = tuple(dict.fromkeys(args.method or methods(1)))
    output.parent.mkdir(parents=True, exist_ok=True)

    for row in run(args.dataset, model_digests, experiments, members, args.embeddings_dir, selected, completed, types_digest):
        completed[tuple(row[field] for field in RESULT_KEY)] = row
        write_results(output, list(completed.values()))

    if not completed:
        parser.error(f"no selected experiment had enough matching vectors. Check entity IDs in {types_file}.")
    print(f"{len(completed)} results in {output}")


if __name__ == "__main__":
    main()
