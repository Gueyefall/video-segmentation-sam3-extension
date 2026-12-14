import unittest

from concepts.track_evidence import sample_track_frames, select_track_label


def select(rows):
    return select_track_label(
        rows, negative_label="background", min_similarity=0.7, min_margin=0.1, min_votes=2
    )


class TrackEvidenceTests(unittest.TestCase):
    def test_sampling_prefers_diversity_and_skips_nearby_or_small_boxes(self):
        boxes = {1: (50, 50), 2: (48, 48), 6: (45, 45), 10: (21, 50), 22: (5, 8)}
        self.assertEqual(sample_track_frames(boxes, count=3, min_side=20, min_spacing=5),
                         [1, 10])

    def test_weak_observation_does_not_override_repeated_agreement(self):
        decision = select({
            1: {"object": 0.95, "other": 0.7, "background": 0.6},
            4: {"object": 0.9, "other": 0.7, "background": 0.6},
            7: {"object": 0.76, "other": 0.8, "background": 0.7},
        })
        self.assertEqual((decision.label, decision.votes), ("object", 2))
        self.assertAlmostEqual(decision.supporting_margin, 0.2)

    def test_one_strong_conflict_abstains_despite_majority(self):
        decision = select({
            1: {"object": 0.9, "background": 0.6},
            4: {"object": 0.9, "background": 0.6},
            7: {"object": 0.6, "background": 0.9},
        })
        self.assertIsNone(decision.label)
        self.assertEqual(decision.reason, "conflicting_evidence")

    def test_negative_or_insufficient_evidence_never_selects_target(self):
        row = {"object": 0.6, "background": 0.9}
        self.assertEqual(select({1: row}).reason, "insufficient_evidence")
        self.assertEqual(select({1: row, 4: row}).reason, "negative_match")

    def test_bad_catalog_or_nonfinite_score_is_not_abstention(self):
        row = {"object": 0.9, "background": 0.6}
        with self.assertRaises(ValueError):
            select({1: row, 4: {"object": 0.9, "other": 0.6}})
        with self.assertRaises(ValueError):
            select({1: {"object": float("nan"), "background": 0.6}})
