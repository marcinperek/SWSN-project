#  Do Embeddings Actually Capture Knowledge Graph Semantics?
This repository contains code related to a project for Semantic Web and Social Networks class.

The aim of the project is to investigate improvements in knowledge graph embeddings since 2021 and evaluate whether these embeddings effectively capture the semantics of knowledge graphs.

## Datasets
- [Yago3-10](https://huggingface.co/datasets/VLyb/YAGO3-10/)
- [FB15k-237](https://huggingface.co/datasets/KGraph/FB15k-237)

## Original paper
The original paper that inspired this project can be found [here](https://link.springer.com/content/pdf/10.1007/978-3-030-77385-4_9.pdf).

## Assessment criteria
https://docs.google.com/document/d/17d47KwN6Nkk38Y1H7e7mwQUJCT2z3WqebeMw6Z-kBdU

## Milestone 3

**Selected tools.** We use Python and Jupyter for experiments, uv for reproducible dependencies, and Git and GitHub for collaboration. PyKEEN provides a common training workflow for knowledge graph embeddings. pandas and NumPy support data preparation, NLTK and WordNet supply the type hierarchy, scikit-learn handles entity splits and downstream evaluation, and Matplotlib and SciPy support exploratory analysis.

**Selected models.** Our core comparison uses TransE, RESCAL, ComplEx, DistMult, and ConvE as reference models from Jain et al. (2021). These cover translation, bilinear scoring, and convolution. We add [NodePiece](https://openreview.net/forum?id=xMJWUKJnFSw) to test whether a parameter-efficient, compositional representation can distinguish broad and fine-grained entity types as well as those reference models. We plan to compare entity-type classification on the same prepared splits for FB15k-237 and YAGO3-10.

**Introductory notebook and MVP.** After running the FB15k-237 preprocessing notebook below, open [FB15k-237 entity typing](data/fb15k_mvp.ipynb). It trains TransE with PyKEEN, aligns embeddings with labels using pandas, and evaluates a simple scikit-learn classifier against a most-frequent-type baseline.

## Preprocessing

Notebooks: [FB15k-237](data/fb15k_preprocessing.ipynb) and [YAGO3-10](data/yago_preprocessing.ipynb).

Processed data is not committed. Generate it with:

```
uv run jupyter nbconvert --to notebook --execute --inplace data/fb15k_preprocessing.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace data/yago_preprocessing.ipynb
```

This writes `data/processed/<dataset>/`: `train/valid/test.tsv` (triple split), `entity_classes.tsv` and `entity_split.tsv` (80/20 entity split per experiment). Terms are defined in `GLOSSARY.md`.


## Training configs
Training configs for:
- ComplEx
- ConvE
- DistMult
- RESCAL
- TransE
are taken from the LibKGE repository (originals in `train_configs_libkge/`) and converted to PyKEEN pipeline configs in `train_configs/<dataset>-<model>.yaml`. Each converted file lists the LibKGE settings PyKEEN cannot express.

`uv run train-pykeen [--dataset FB15k237] [--model ComplEx] [--epochs N]` trains with the matching config. Without a config, PyKEEN defaults are used.

`uv run tune-pykeen [--dataset ...] [--model ...] [--trials 30] [--epochs 100]` runs Optuna HPO for every pair without a config and writes the best trial to `train_configs/`. Studies are stored in `training/hpo/`, so an interrupted run resumes.

## Clustering

After exporting embeddings, run the clustering experiment with the project CLI.

```bash
uv run cluster --dataset fb15k-237 --model TransE --experiment Level-1
```

Omit `--model`, `--experiment` and `--method` to run all exported models, experiments and methods for the dataset. Use `--embeddings-dir` to read another directory with the layout `<dataset>/<model>.parquet`. Each completed method is saved to `results/clustering/<dataset>.csv` by default. Pass `--resume` to reuse verified rows and calculate the missing ones. Use a distinct `--output` for each simultaneous run or when switching input files.

The protocol uses the experiments and class IDs from the [authors' companion script](https://github.com/nitishajain/KGESemanticAnalysis/blob/2d93782b55e169ec1f5e79c9c6245b709b44c86b/clustering.py). It keeps the first matching class for each entity in source class order and clusters all matched embeddings. Classes determine `k` for k-means, Ward agglomerative clustering and spectral clustering. OPTICS uses `min_samples=2`. The CSV includes NMI, ARI, V-measure, homogeneity, completeness and MI.

FB15k-237 uses the bundled `freebaseTypes.tsv`. For YAGO3-10, provide `yagoTransitiveType.tsv` under `data/external/yago3-10/`, or pass the path with `--types-file`. The [YAGO download](https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/yago-naga/yago/downloads) provides the transitive facts as a compressed TSV. The extracted TSV can also be streamed via `--types-file -`. For a run with the local WordNet-derived mapping, explicitly pass `--types-file data/processed/yago3-10/entity_classes.tsv`. That mapping can produce different labels and scores.

Run the exported models on both datasets with the local YAGO types mapping using these commands.

```bash
uv run cluster --dataset fb15k-237 --resume
uv run cluster --dataset yago3-10 --types-file data/processed/yago3-10/entity_classes.tsv --resume
```

Large experiments use vector-based Ward linkage through fastcluster and the iterative LOBPCG spectral solver to reduce memory use. OPTICS uses scikit-learn and can take longer on large experiments. The CSV records the implementation, fit time and input checksums for each result.

The script sorts entity IDs within each class for a stable input order. Spectral clustering retains the companion script's unset random seed. Matching the original numerical results also depends on the original embedding checkpoints, label files, and library versions.
