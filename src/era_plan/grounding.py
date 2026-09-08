from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .schema import EpisodeQueryView, GroundingPrediction, TransitionEvidence


class EvidenceGroundingNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        compatibility_dim: int = 3,
    ):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.relevance = nn.Linear(hidden_dim, 2)
        self.compatibility = nn.Linear(hidden_dim, compatibility_dim)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(features)
        return self.relevance(hidden), self.compatibility(hidden)


@dataclass(frozen=True)
class GroundingBatch:
    queries: tuple[EpisodeQueryView, ...]
    evidence: tuple[TransitionEvidence, ...]
    relevance: torch.Tensor
    compatibility: torch.Tensor
    support: torch.Tensor
    sample_ids: tuple[str, ...] = ()
    base_sample_ids: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    corruption_types: tuple[str, ...] = ()


def binary_compatibility_targets(labels: torch.Tensor) -> torch.Tensor:
    return torch.where(labels == 2, 1, 0)


class StateAwareGrounder:
    def __init__(
        self,
        encoder: SentenceTransformer,
        network: EvidenceGroundingNetwork,
        device: torch.device,
        *,
        binary_compatibility: bool = False,
        support_enabled: bool = False,
    ):
        if support_enabled:
            raise ValueError("runtime learned support is not part of the two-head ERA-Plan method")
        self.encoder = encoder
        self.network = network.to(device)
        self.device = device
        self.binary_compatibility = binary_compatibility
        self.support_enabled = False

    @classmethod
    def create(
        cls,
        encoder_name: str,
        hidden_dim: int = 256,
        device: str | None = None,
        *,
        binary_compatibility: bool = False,
        support_enabled: bool = False,
    ) -> "StateAwareGrounder":
        resolved = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        encoder = SentenceTransformer(encoder_name, device=str(resolved))
        network = EvidenceGroundingNetwork(
            encoder.get_sentence_embedding_dimension(),
            hidden_dim,
            compatibility_dim=2 if binary_compatibility else 3,
        )
        return cls(
            encoder,
            network,
            resolved,
            binary_compatibility=binary_compatibility,
            support_enabled=support_enabled,
        )

    def encode(self, queries: list[EpisodeQueryView], evidence: list[TransitionEvidence], batch_size: int = 64) -> torch.Tensor:
        if len(queries) != len(evidence):
            raise ValueError("query/evidence length mismatch")
        query_embeddings = self.encoder.encode(
            [item.grounding_text(self.encoder.tokenizer, self.encoder.max_seq_length) for item in queries],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        evidence_embeddings = self.encoder.encode(
            [item.retrieval_text() for item in evidence],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        features = np.concatenate(
            [
                query_embeddings,
                evidence_embeddings,
                np.abs(query_embeddings - evidence_embeddings),
                query_embeddings * evidence_embeddings,
            ],
            axis=1,
        ).astype("float32")
        return torch.from_numpy(features)

    def fit(
        self,
        batch: GroundingBatch,
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        features: torch.Tensor | None = None,
        balanced_sampler_seed: int | None = None,
    ) -> list[float]:
        if features is None:
            features = self.encode(list(batch.queries), list(batch.evidence), batch_size)
        compatibility = batch.compatibility
        if self.binary_compatibility:
            compatibility = binary_compatibility_targets(compatibility)
        tensors = [features, batch.relevance, compatibility]
        dataset = TensorDataset(*tensors)
        sampler = None
        if balanced_sampler_seed is not None:
            counts = torch.bincount(compatibility)
            weights = 1.0 / counts[compatibility].double()
            sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                generator=torch.Generator().manual_seed(balanced_sampler_seed))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler)
        self.sampling_history = []
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=learning_rate)
        class_loss = nn.CrossEntropyLoss()
        history: list[float] = []
        self.network.train()
        for _ in range(epochs):
            total = 0.0
            count = 0
            sampled_counts = torch.zeros(3, dtype=torch.long)
            for values in loader:
                x, relevance, compatibility = values[:3]
                sampled_counts += torch.bincount(compatibility, minlength=3)
                x = x.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                rel_logits, cmp_logits = self.network(x)
                loss = (
                    class_loss(rel_logits, relevance.to(self.device))
                    + class_loss(cmp_logits, compatibility.to(self.device))
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite evidence grounding loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(x)
                count += len(x)
            history.append(total / max(count, 1))
            self.sampling_history.append(sampled_counts.tolist())
        return history

    @torch.inference_mode()
    def predict(
        self,
        query: EpisodeQueryView,
        evidence: list[TransitionEvidence],
        batch_size: int = 256,
    ) -> list[GroundingPrediction]:
        if not evidence:
            return []
        features = self.encode([query] * len(evidence), evidence, batch_size)
        self.network.eval()
        results: list[GroundingPrediction] = []
        for start in range(0, len(features), batch_size):
            rel, cmp = self.network(features[start : start + batch_size].to(self.device))
            rel_probs = torch.softmax(rel, dim=-1).cpu().numpy()
            cmp_probs = torch.softmax(cmp, dim=-1).cpu().numpy()
            for rel_row, cmp_row in zip(rel_probs, cmp_probs):
                results.append(
                    GroundingPrediction(
                        relevance=float(rel_row[1]),
                        compatibility=(
                            (float(cmp_row[0]), 0.0, float(cmp_row[1]))
                            if self.binary_compatibility
                            else tuple(float(value) for value in cmp_row)
                        ),
                        support=(),
                    )
                )
        return results
