from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


class SDType:
    """Statistical type inference baseline (Paulheim & Bizer, 2013).

    Computes type confidence scores for entities using weighted conditional
    type distributions over incoming (object) and outgoing (subject) relations.
    """

    def __init__(self, threshold: float = 0.5, deduplicate_links: bool = False) -> None:
        self.threshold = threshold
        self.deduplicate_links = deduplicate_links

        self.classes_: np.ndarray | None = None
        self.class_to_idx_: dict[str, int] = {}
        self.prior_: np.ndarray | None = None
        # Maps (relation, position) -> (weight, conditional_probs_vector)
        self.cond_probs_: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
        # Maps entity -> list of (relation, position) links from the graph
        self.entity_links_: dict[str, list[tuple[str, str]]] = {}

    def fit(
        self,
        triples: pd.DataFrame | np.ndarray | Sequence[tuple[str, str, str]],
        entity_types: dict[str, Iterable[str]] | pd.DataFrame,
        classes: Sequence[str] | None = None,
    ) -> SDType:
        """Fit SDType statistics from KG triples and training entity types.

        Parameters
        ----------
        triples:
            Graph triples `(head, relation, tail)` as a DataFrame (first 3 columns)
            or sequence/array of 3-tuples.
        entity_types:
            Mapping `entity -> iterable of class labels` for training entities,
            or a DataFrame with `entity` and `class` columns.
        classes:
            Optional fixed class ordering (e.g., `mlb.classes_`). If omitted,
            inferred from sorted unique classes in `entity_types`.
        """
        triple_rows = self._normalize_triples(triples)
        type_map = self._normalize_entity_types(entity_types)

        if classes is None:
            unique_classes = sorted({c for cs in type_map.values() for c in cs})
        else:
            unique_classes = list(classes)

        self.classes_ = np.asarray(unique_classes, dtype=object)
        self.class_to_idx_ = {c: i for i, c in enumerate(unique_classes)}
        n_classes = len(unique_classes)
        if n_classes == 0:
            raise ValueError("No classes found to fit SDType.")

        # 1. Index incident (relation, position) links for all entities in triples
        links: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for h, r, t in triple_rows:
            links[h].append((r, "subject"))
            links[t].append((r, "object"))

        if self.deduplicate_links:
            self.entity_links_ = {e: list(set(ls)) for e, ls in links.items()}
        else:
            self.entity_links_ = dict(links)

        # 2. Build binary type matrix for training entities and compute prior P(T)
        train_type_vecs: dict[str, np.ndarray] = {}
        prior_counts = np.zeros(n_classes, dtype=np.float64)

        for entity, cs in type_map.items():
            vec = np.zeros(n_classes, dtype=np.float64)
            for c in cs:
                idx = self.class_to_idx_.get(c)
                if idx is not None:
                    vec[idx] = 1.0
            train_type_vecs[entity] = vec
            prior_counts += vec

        n_train = len(train_type_vecs)
        if n_train == 0:
            raise ValueError("No training entities provided in entity_types.")
        self.prior_ = prior_counts / n_train

        # 3. Compute P(T | p, pos) and weights w_{p, pos} = sum_T (P(T|p,pos) - P(T))^2
        rp_type_sums: dict[tuple[str, str], np.ndarray] = defaultdict(
            lambda: np.zeros(n_classes, dtype=np.float64)
        )
        rp_counts: dict[tuple[str, str], int] = defaultdict(int)

        for entity, vec in train_type_vecs.items():
            for rp in self.entity_links_.get(entity, ()):
                rp_type_sums[rp] += vec
                rp_counts[rp] += 1

        self.cond_probs_ = {}
        for rp, count in rp_counts.items():
            p_cond = rp_type_sums[rp] / count
            weight = float(np.sum((p_cond - self.prior_) ** 2))
            if weight > 0.0:
                self.cond_probs_[rp] = (weight, p_cond)

        return self

    def predict_proba(self, entities: Iterable[str]) -> np.ndarray:
        """Return type confidence scores of shape `(n_entities, n_classes)`."""
        if self.prior_ is None or self.classes_ is None:
            raise RuntimeError("SDType must be fitted before calling predict_proba.")

        entity_list = list(entities)
        scores = np.empty((len(entity_list), len(self.classes_)), dtype=np.float64)

        for i, entity in enumerate(entity_list):
            weighted_sum = np.zeros_like(self.prior_)
            total_weight = 0.0

            for rp in self.entity_links_.get(entity, ()):
                entry = self.cond_probs_.get(rp)
                if entry is not None:
                    w, p_cond = entry
                    weighted_sum += w * p_cond
                    total_weight += w

            if total_weight > 0.0:
                scores[i] = weighted_sum / total_weight
            else:
                scores[i] = self.prior_

        return scores

    def predict(
        self,
        entities: Iterable[str],
        threshold: float | None = None,
    ) -> np.ndarray:
        """Return binary multi-label predictions of shape `(n_entities, n_classes)`."""
        thr = self.threshold if threshold is None else threshold
        return (self.predict_proba(entities) >= thr).astype(int)

    @staticmethod
    def _normalize_triples(
        triples: pd.DataFrame | np.ndarray | Sequence[tuple[str, str, str]],
    ) -> list[tuple[str, str, str]]:
        if isinstance(triples, pd.DataFrame):
            arr = triples.iloc[:, :3].to_numpy()
        else:
            arr = np.asarray(triples)
        return [(str(h), str(r), str(t)) for h, r, t in arr]

    @staticmethod
    def _normalize_entity_types(
        entity_types: dict[str, Iterable[str]] | pd.DataFrame,
    ) -> dict[str, list[str]]:
        if isinstance(entity_types, pd.DataFrame):
            grouped = entity_types.groupby("entity")["class"].apply(list)
            return {str(e): [str(c) for c in cs] for e, cs in grouped.items()}
        return {str(e): [str(c) for c in cs] for e, cs in entity_types.items()}