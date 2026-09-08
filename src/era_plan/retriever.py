from __future__ import annotations

from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from .memory import TransitionEvidenceMemory
from .schema import EpisodeQueryView, TransitionEvidence


class FrozenSemanticRetriever:
    def __init__(self, encoder: SentenceTransformer, memory: TransitionEvidenceMemory):
        self.encoder = encoder
        self.memory = memory
        grouped: dict[str, list[TransitionEvidence]] = defaultdict(list)
        for entry in memory.entries:
            grouped[entry.source_task_id].append(entry)
        self.source_ids = tuple(grouped)
        self.source_entries = grouped
        source_texts = []
        for source_id in self.source_ids:
            entries = grouped[source_id]
            first = entries[0]
            goals = " ".join(map(str, first.source_goals))
            roles = " ".join(dict.fromkeys(role for item in entries for role in item.argument_roles))
            source_texts.append(
                f"instruction {first.source_instruction}; task {first.task_type}; roles {roles}; goals {goals}"
            )
        self.source_embeddings = self.encoder.encode(
            source_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def retrieve(self, query: EpisodeQueryView, top_k_demonstrations: int) -> tuple[list[TransitionEvidence], list[tuple[str, float]]]:
        if not self.source_ids:
            return [], []
        query_embedding = self.encoder.encode(
            [query.retrieval_text()], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        similarities = self.source_embeddings @ query_embedding
        count = min(top_k_demonstrations, len(self.source_ids))
        indices = np.argsort(-similarities)[:count]
        ranking = [(self.source_ids[int(index)], float(similarities[int(index)])) for index in indices]
        candidates = [entry for source_id, _ in ranking for entry in self.source_entries[source_id]]
        return candidates, ranking
