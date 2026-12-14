"""Conservative class selection from independent observations of a track."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackEvidenceDecision:
    label: str | None
    reason: str
    votes: int
    supporting_margin: float | None = None


def sample_track_frames(
    boxes: Mapping[int, tuple[int, int]],
    *,
    count: int,
    min_side: int,
    min_spacing: int = 1,
) -> list[int]:
    """Start at the largest box, then sample diverse aspect ratios and scales."""
    if any(type(value) is not int or value < 1 for value in (count, min_side, min_spacing)):
        raise ValueError("Sampling limits must be positive integers.")
    for frame, (width, height) in boxes.items():
        if (type(frame) is not int or frame < 0
                or any(type(side) is not int or side < 1 for side in (width, height))):
            raise ValueError("Expected non-negative frame indices and positive box dimensions.")
    eligible = sorted((f for f, box in boxes.items() if min(box) >= min_side),
                      key=lambda f: (-math.prod(boxes[f]), f))
    if not eligible:
        return []
    features = {
        f: (math.log(boxes[f][0] / boxes[f][1]), math.log(math.prod(boxes[f])))
        for f in eligible
    }
    scales = [max(max(v[i] for v in features.values()) - min(v[i] for v in features.values()), 1e-6)
              for i in range(2)]
    selected = [eligible[0]]
    while len(selected) < count:
        remaining = [f for f in eligible if all(abs(f - s) >= min_spacing for s in selected)]
        if not remaining:
            break
        selected.append(max(remaining, key=lambda f: min(
            sum(((features[f][i] - features[s][i]) / scales[i]) ** 2 for i in range(2))
            for s in selected
        )))
    return selected


def select_track_label(
    observations: Mapping[int, Mapping[str, float]],
    *,
    negative_label: str,
    min_similarity: float,
    min_margin: float,
    min_votes: int,
) -> TrackEvidenceDecision:
    """Select only when qualifying observations agree on one label.

    Keys are distinct frame indexes. Scores must be comparable within each
    observation (e.g., cosine similarity using the same encoder and crop).
    A confident conflicting observation triggers abstention, not a tie-break.
    """
    if not negative_label or not -1 <= min_similarity <= 1 or not 0 < min_margin <= 2:
        raise ValueError("Expected a negative label and thresholds on the cosine scale.")
    if type(min_votes) is not int or min_votes < 1:
        raise ValueError("min_votes must be a positive integer.")
    label_set = None
    votes: dict[str, list[float]] = {}
    for frame, scores in observations.items():
        if type(frame) is not int or frame < 0:
            raise ValueError("Observations must be keyed by non-negative frame indices.")
        labels = frozenset(scores)
        if (len(labels) < 2 or negative_label not in labels
                or any(not isinstance(label, str) or not label for label in labels)
                or (label_set is not None and labels != label_set)):
            raise ValueError("Every observation requires the same targets and negative label.")
        if any(not math.isfinite(score) or not -1 <= score <= 1 for score in scores.values()):
            raise ValueError("Observation scores must be finite cosine similarities.")
        label_set = labels
        first, second = sorted(scores, key=lambda label: (-scores[label], label))[:2]
        margin = scores[first] - scores[second]
        if scores[first] >= min_similarity and margin >= min_margin:
            votes.setdefault(first, []).append(margin)
    if len(votes) > 1:
        return TrackEvidenceDecision(None, "conflicting_evidence", 0)
    if not votes:
        return TrackEvidenceDecision(None, "insufficient_evidence", 0)
    label, margins = next(iter(votes.items()))
    if len(margins) < min_votes:
        return TrackEvidenceDecision(None, "insufficient_evidence", len(margins))
    confidence = sorted(margins, reverse=True)[min_votes - 1]
    if label == negative_label:
        return TrackEvidenceDecision(None, "negative_match", len(margins), confidence)
    return TrackEvidenceDecision(label, "catalog_match", len(margins), confidence)
