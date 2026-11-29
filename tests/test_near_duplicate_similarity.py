"""Check that the MinHash similarity of the detector estimates the true Jaccard similarity of the shingles.

The texts have 300 different words, so each 3-word shingle occurs once. A copy with k changed words, spread over the
text, shares fewer shingles with the original as k grows. That gives pairs over the full range of similarity.
"""

import math

import pytest

from ostra.services.ingestion.near_duplicate_detector import NUM_PERMUTATIONS, NearDuplicateDetector

WORDS = [f"word{number}" for number in range(300)]
ORIGINAL = " ".join(WORDS)


def edited(changed_words: int) -> str:
    """Return the original text with a number of words changed, at equal distances from each other."""
    words = list(WORDS)
    if changed_words:
        step = len(words) // changed_words
        for number in range(changed_words):
            words[number * step + step // 2] = f"changed{number}"

    return " ".join(words)


def exact_similarity(first: str, second: str) -> float:
    """Return the exact Jaccard similarity of the 3-word shingles of two texts, in lower case."""
    first_shingles, second_shingles = _shingles(first), _shingles(second)
    return len(first_shingles & second_shingles) / len(first_shingles | second_shingles)


def _shingles(text: str) -> set[str]:
    """Return the 3-word shingles of a text, in lower case."""
    words = text.lower().split()
    return {" ".join(words[start : start + 3]) for start in range(len(words) - 2)}


def estimated_similarity(first: str, second: str) -> float:
    """Return the similarity that the MinHash signatures of the detector estimate."""
    detector = NearDuplicateDetector()
    return detector.signature(first).jaccard(detector.signature(second))


def tolerance(similarity: float) -> float:
    """Return three standard errors of a MinHash estimate with 128 values, and at least 0.01.

    One value of two signatures agrees with the probability J, so the share of agreeing values has the standard error
    sqrt(J * (1 - J) / 128).
    """
    return max(3 * math.sqrt(similarity * (1 - similarity) / NUM_PERMUTATIONS), 0.01)


@pytest.mark.parametrize("changed_words", [0, 1, 3, 5, 8, 12, 20, 40, 80])
def test_signature__copy_with_changed_words__estimate_is_near_the_exact_similarity(changed_words: int):
    """Estimate the Jaccard similarity of the shingles within three standard errors, over the full range."""
    copy = edited(changed_words)
    exact = exact_similarity(ORIGINAL, copy)

    assert estimated_similarity(ORIGINAL, copy) == pytest.approx(exact, abs=tolerance(exact))


def test_edited__changed_words__cover_the_range_of_similarity():
    """Check that the test pairs go from a copy to almost no shared shingles, across the threshold of 0.85."""
    similarities = [exact_similarity(ORIGINAL, edited(changed_words)) for changed_words in (0, 8, 80)]

    assert similarities[0] == 1.0
    assert 0.8 < similarities[1] < 0.9
    assert similarities[2] < 0.15


@pytest.mark.parametrize("changed_words", [1, 2, 3])
def test_find_match__exact_similarity_well_above_threshold__finds_the_match(changed_words: int):
    """Find a copy whose exact similarity is above 0.94, well above the default threshold of 0.85."""
    detector = NearDuplicateDetector()
    detector.add("original.txt", "digest", detector.signature(ORIGINAL))
    copy = edited(changed_words)

    match = detector.find_match("copy.txt", detector.signature(copy))

    assert exact_similarity(ORIGINAL, copy) > 0.94
    assert match is not None
    assert match.similarity == estimated_similarity(ORIGINAL, copy)


@pytest.mark.parametrize("changed_words", [20, 40, 80])
def test_find_match__exact_similarity_well_below_threshold__finds_nothing(changed_words: int):
    """Find nothing for a copy whose exact similarity is below 0.7, well below the default threshold of 0.85."""
    detector = NearDuplicateDetector()
    detector.add("original.txt", "digest", detector.signature(ORIGINAL))
    copy = edited(changed_words)

    assert exact_similarity(ORIGINAL, copy) < 0.7
    assert detector.find_match("copy.txt", detector.signature(copy)) is None


def test_signature__other_case_and_spacing__gives_similarity_one():
    """Ignore upper case and the spaces and line breaks between words."""
    reformatted = "\n".join(word.upper() for word in WORDS)

    assert estimated_similarity(ORIGINAL, reformatted) == 1.0


def test_signature__same_words_in_reverse_order__gives_low_similarity():
    """Compare word order through the shingles, so the same words in another order are not a near-duplicate."""
    reversed_text = " ".join(reversed(WORDS))

    assert exact_similarity(ORIGINAL, reversed_text) == 0.0
    assert estimated_similarity(ORIGINAL, reversed_text) < 0.1


def test_signature__two_texts__similarity_is_symmetric():
    """Give the same similarity in both directions."""
    copy = edited(12)

    assert estimated_similarity(ORIGINAL, copy) == estimated_similarity(copy, ORIGINAL)
