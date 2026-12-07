"""Tests for src/ai_logic.py

The real SentenceTransformer model is never loaded here.  All vectors are
created with torch so the maths is real, but we control the values ourselves.
"""
import torch
import pytest

from src.ai_logic import calculate_score, GLOBAL_HUBS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vec(values):
    """Return a 1-D float tensor from a list of floats."""
    return torch.tensor(values, dtype=torch.float32)


# ---------------------------------------------------------------------------
# calculate_score — vector component
# ---------------------------------------------------------------------------

class TestVectorScore:
    def test_identical_vectors_give_high_score(self):
        v = _vec([1.0, 0.0, 0.0])
        score = calculate_score("Alpha", "Alpha", v, v)
        # cosine similarity of identical vectors is 1.0
        assert score >= 1.0

    def test_orthogonal_vectors_give_zero_base_score(self):
        v1 = _vec([1.0, 0.0])
        v2 = _vec([0.0, 1.0])
        score = calculate_score("Unrelated", "Target", v1, v2)
        # No keyword overlap, not a hub → score should equal cosine sim ≈ 0
        assert pytest.approx(score, abs=1e-5) == 0.0

    def test_opposite_vectors_give_negative_score(self):
        v1 = _vec([1.0, 0.0])
        v2 = _vec([-1.0, 0.0])
        score = calculate_score("Unrelated", "Target", v1, v2)
        assert score < 0.0


# ---------------------------------------------------------------------------
# calculate_score — keyword bonus
# ---------------------------------------------------------------------------

class TestKeywordBonus:
    def test_single_keyword_overlap_adds_bonus(self):
        v = _vec([0.0, 1.0])  # orthogonal → base cosine = 0
        score_with    = calculate_score("Nuclear Physics", "Nuclear Power", v, _vec([1.0, 0.0]))
        score_without = calculate_score("Cheese Factory",  "Nuclear Power", v, _vec([1.0, 0.0]))
        # "nuclear" overlaps in the first case
        assert score_with > score_without

    def test_multiple_keyword_overlaps_stack(self):
        v = _vec([0.0, 1.0])
        base = _vec([1.0, 0.0])
        # Two overlapping non-stopword tokens: "nuclear" and "power"
        score_two = calculate_score("Nuclear Power Station", "Nuclear Power", v, base)
        # One overlapping non-stopword token: "nuclear" only
        score_one = calculate_score("Nuclear Station", "Nuclear Power", v, base)
        assert score_two > score_one

    def test_stopwords_are_not_counted_as_overlap(self):
        v    = _vec([0.0, 1.0])
        base = _vec([1.0, 0.0])
        # "the" and "of" are stopwords — should not trigger keyword bonus
        score = calculate_score("The History of Science", "The Art of War", v, base)
        # "the" and "of" filtered out; no meaningful overlap
        assert score == pytest.approx(0.0, abs=1e-5)

    def test_default_keyword_bonus_value(self):
        v    = _vec([0.0, 1.0])
        base = _vec([1.0, 0.0])
        # One clean overlap ("nuclear"), default bonus = 0.25
        score = calculate_score("Nuclear Station", "Nuclear Power", v, base)
        assert score == pytest.approx(0.25, abs=1e-5)


# ---------------------------------------------------------------------------
# calculate_score — hub bonus
# ---------------------------------------------------------------------------

class TestHubBonus:
    def test_hub_bonus_applied_when_score_is_low_and_no_overlap(self):
        v    = _vec([0.0, 1.0])
        base = _vec([1.0, 0.0])
        # "india" is a hub; cosine = 0, no overlap → hub bonus applies
        score_hub  = calculate_score("India", "Unrelated Target", v, base)
        score_norm = calculate_score("France", "Unrelated Target", v, base)
        assert score_hub > score_norm

    def test_hub_bonus_not_applied_when_there_is_keyword_overlap(self):
        v    = _vec([0.0, 1.0])
        base = _vec([1.0, 0.0])
        # "science" is a hub but "science" overlaps with the target word
        score_hub_overlap = calculate_score("Science", "Science Fiction", v, base)
        # hub bonus condition: len(overlap) == 0  → NOT triggered here
        # score should be keyword_bonus (0.25) only, not keyword + hub
        assert score_hub_overlap == pytest.approx(0.25, abs=1e-5)

    def test_hub_bonus_not_applied_when_cosine_is_already_high(self):
        # Build vectors with cosine similarity > 0.5
        v1 = _vec([1.0, 0.0])
        v2 = _vec([0.9, 0.1])
        # Normalise v2 so cosine > 0.5
        import torch.nn.functional as F
        v2_norm = F.normalize(v2.unsqueeze(0)).squeeze(0)
        v1_norm = F.normalize(v1.unsqueeze(0)).squeeze(0)
        score = calculate_score("India", "Unrelated", v1_norm, v2_norm)
        # cosine > 0.5, no overlap → hub condition (score < 0.5) is false
        from torch.nn.functional import cosine_similarity
        base_cos = torch.nn.functional.cosine_similarity(v1_norm.unsqueeze(0), v2_norm.unsqueeze(0)).item()
        assert score == pytest.approx(base_cos, abs=1e-4)


# ---------------------------------------------------------------------------
# GLOBAL_HUBS content sanity
# ---------------------------------------------------------------------------

class TestGlobalHubs:
    def test_known_hubs_present(self):
        for hub in ("india", "united states", "science", "technology"):
            assert hub in GLOBAL_HUBS

    def test_hubs_are_lowercase(self):
        for hub in GLOBAL_HUBS:
            assert hub == hub.lower(), f"Hub '{hub}' is not lowercase"
