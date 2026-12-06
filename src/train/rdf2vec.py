import os
from collections import defaultdict

import numpy as np
from gensim.models import Word2Vec
from pykeen.datasets import get_dataset

from embeddings.export import EMBEDDINGS_DIR, save_embeddings

DATASET_NAMES = {"YAGO310": "yago3-10", "FB15k237": "fb15k-237"}

# settings from the paper: random walks of depth 4, Word2Vec trained for 50 epochs
DEPTH = 4
EPOCHS = 50
WALKS_PER_ENTITY = 100


def random_walks(triples, seed=37):
    rng = np.random.default_rng(seed)
    edges = defaultdict(list)
    for head, relation, tail in triples:
        edges[head].append((relation, tail))

    entities = sorted(set(triples[:, 0]) | set(triples[:, 2]))
    walks = []
    for entity in entities:
        unique_walks = set()
        for _ in range(WALKS_PER_ENTITY):
            walk = [entity]
            node = entity
            for _ in range(DEPTH):
                if not edges[node]:
                    break
                relation, node = edges[node][rng.integers(len(edges[node]))]
                walk += [relation, node]
            unique_walks.add(tuple(walk))
        walks += [list(walk) for walk in unique_walks]
    return entities, walks


def train_rdf2vec(dataset):
    triples = get_dataset(dataset=dataset).training.triples
    entities, walks = random_walks(triples)
    print(f"Training RDF2Vec on {dataset}: {len(walks)} walks for {len(entities)} entities")

    model = Word2Vec(walks, min_count=0, epochs=EPOCHS, workers=os.cpu_count(), seed=37)
    vectors = np.stack([model.wv[entity] for entity in entities])
    save_embeddings(EMBEDDINGS_DIR / DATASET_NAMES[dataset] / "RDF2Vec.parquet", entities, vectors)
