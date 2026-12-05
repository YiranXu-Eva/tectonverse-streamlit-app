"""Quality-aware, diversity-constrained reranking of palette shortlists."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from .palette_quality import (
    PaletteQualityEvaluator,
    PaletteQualityResult,
    perceptual_similarity,
)


class PaletteDiversityReranker:
    """Rerank selector output while preserving its scientific score."""

    def __init__(
        self,
        *,
        evaluator: PaletteQualityEvaluator | None = None,
        similarity_threshold: float = 0.50,
        quality_weight: float = 0.45,
        diversity_penalty: float = 32.0,
    ):
        self.evaluator = evaluator or PaletteQualityEvaluator()
        self.similarity_threshold = similarity_threshold
        self.quality_weight = quality_weight
        self.diversity_penalty = diversity_penalty

    def rerank(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        palette_records: Mapping[str, Mapping[str, Any]],
        focus: Any,
        top_k: int = 3,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        quality: dict[str, PaletteQualityResult] = {}
        enriched: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        for candidate in candidates:
            palette_id = str(candidate["palette_id"])
            result = self.evaluator.evaluate(palette_records[palette_id], focus=focus)
            quality[palette_id] = result
            item = deepcopy(dict(candidate))
            scientific_score = float(candidate["score"])
            combined_score = scientific_score + self.quality_weight * (result.score - 70.0)
            item.update(
                {
                    "scientific_score": round(scientific_score, 3),
                    "quality_score": result.score,
                    "combined_score": round(combined_score, 3),
                    "quality_metrics": dict(result.metrics),
                    "quality_warnings": list(result.warnings),
                    "quality_blocking_issues": list(result.blocking_issues),
                }
            )
            if result.blocking_issues:
                rejected.append(
                    {
                        "palette_id": palette_id,
                        "stage": "quality_gate",
                        "reasons": list(result.blocking_issues),
                    }
                )
            else:
                enriched.append(item)

        enriched.sort(key=lambda item: (-item["combined_score"], item["palette_id"]))
        selected: list[dict[str, Any]] = []
        deferred: list[tuple[dict[str, Any], float, str]] = []

        for item in enriched:
            if not selected:
                item["max_similarity_to_selected"] = 0.0
                item["diversity_adjusted_score"] = item["combined_score"]
                selected.append(item)
                continue

            similarities = [
                (
                    perceptual_similarity(quality[item["palette_id"]], quality[chosen["palette_id"]]),
                    chosen["palette_id"],
                )
                for chosen in selected
            ]
            maximum, nearest = max(similarities)
            item["max_similarity_to_selected"] = maximum
            item["nearest_selected_palette"] = nearest
            item["diversity_adjusted_score"] = round(
                item["combined_score"] - self.diversity_penalty * maximum,
                3,
            )
            if maximum > self.similarity_threshold:
                deferred.append((item, maximum, nearest))
                rejected.append(
                    {
                        "palette_id": item["palette_id"],
                        "stage": "diversity_gate",
                        "similarity": maximum,
                        "nearest_palette_id": nearest,
                        "reason": (
                            f"Perceptual similarity {maximum:.3f} exceeds "
                            f"threshold {self.similarity_threshold:.3f}."
                        ),
                    }
                )
                continue

            selected.append(item)
            if len(selected) == top_k:
                break

        # A small registry may not contain enough distinct palettes.  Fill the
        # remaining slots transparently instead of returning fewer candidates.
        if len(selected) < top_k:
            already = {item["palette_id"] for item in selected}
            fallback = sorted(
                (item for item, _, _ in deferred if item["palette_id"] not in already),
                key=lambda item: (
                    item["max_similarity_to_selected"],
                    -item["diversity_adjusted_score"],
                    item["palette_id"],
                ),
            )
            for item in fallback:
                item["diversity_fallback"] = True
                selected.append(item)
                if len(selected) == top_k:
                    break

        report = {
            "schema_version": "0.2",
            "candidate_pool_size": len(candidates),
            "quality_pass_count": len(enriched),
            "quality_reject_count": sum(
                item["stage"] == "quality_gate" for item in rejected
            ),
            "similarity_threshold": self.similarity_threshold,
            "quality_weight": self.quality_weight,
            "diversity_penalty": self.diversity_penalty,
            "selected_palette_ids": [item["palette_id"] for item in selected[:top_k]],
            "rejected": rejected,
            "quality_evaluations": {
                palette_id: result.as_dict()
                for palette_id, result in quality.items()
            },
        }
        return selected[:top_k], report
