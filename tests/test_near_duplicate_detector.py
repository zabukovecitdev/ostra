import subprocess
import sys

import pytest

from ostra.models.signature_record import SignatureRecord
from ostra.services.ingestion.near_duplicate_detector import (
    NearDuplicateDetector,
    signature_from_bytes,
    signature_to_bytes,
)

TEXT = " ".join(f"word{number}" for number in range(200))
"""A chunk of 200 distinct words."""
EDITED_TEXT = TEXT.replace("word50 ", "changed50 ").replace("word150 ", "changed150 ")
"""TEXT with 2 of its words changed, a near duplicate of it."""
UNRELATED_TEXT = " ".join(f"other{number}" for number in range(200))
"""A chunk of 200 words that TEXT does not contain."""


@pytest.fixture
def detector() -> NearDuplicateDetector:
    """Provide a detector with the default threshold that knows one chunk of document a.txt."""
    detector = NearDuplicateDetector()
    detector.add("a.txt", "digest-a", detector.signature(TEXT))
    return detector


def test_find_match__exact_copy_in_other_document__returns_match_with_similarity_one(
    detector: NearDuplicateDetector,
) -> None:
    """Find a copy of the known chunk in another document."""
    match = detector.find_match("b.txt", detector.signature(TEXT))

    assert match is not None
    assert (match.document_id, match.digest, match.similarity) == ("a.txt", "digest-a", 1.0)


def test_find_match__copy_with_small_edits__returns_match_above_threshold(detector: NearDuplicateDetector) -> None:
    """Find a copy with two changed words."""
    match = detector.find_match("b.txt", detector.signature(EDITED_TEXT))

    assert match is not None
    assert 0.85 <= match.similarity < 1.0


def test_find_match__unrelated_text__returns_none(detector: NearDuplicateDetector) -> None:
    """Find nothing for text that shares no shingles."""
    assert detector.find_match("b.txt", detector.signature(UNRELATED_TEXT)) is None


def test_find_match__same_document__returns_none(detector: NearDuplicateDetector) -> None:
    """Ignore the known chunks of the same document, so that an edited chunk does not match its old version."""
    assert detector.find_match("a.txt", detector.signature(EDITED_TEXT)) is None


def test_find_match__similarity_below_threshold__returns_none() -> None:
    """Find nothing when the estimated similarity is below a strict threshold."""
    detector = NearDuplicateDetector(threshold=0.99)
    detector.add("a.txt", "digest-a", detector.signature(TEXT))

    assert detector.find_match("b.txt", detector.signature(EDITED_TEXT)) is None


def test_find_match__two_candidates__returns_the_most_similar() -> None:
    """Return the known chunk with the highest similarity."""
    detector = NearDuplicateDetector()
    detector.add("edited.txt", "digest-edited", detector.signature(EDITED_TEXT))
    detector.add("exact.txt", "digest-exact", detector.signature(TEXT))

    match = detector.find_match("b.txt", detector.signature(TEXT))

    assert match is not None
    assert match.document_id == "exact.txt"


def test_find_match__threshold_above_lsh_threshold__filters_candidates_by_similarity() -> None:
    """Accept a threshold above the LSH threshold, and keep only the candidates that reach it."""
    detector = NearDuplicateDetector(threshold=1.0)
    detector.add("a.txt", "digest-a", detector.signature(TEXT))

    assert detector.find_match("b.txt", detector.signature(TEXT)) is not None
    assert detector.find_match("b.txt", detector.signature(EDITED_TEXT)) is None


def test_signature__text_shorter_than_three_words__matches_only_the_same_text() -> None:
    """Use the whole short text as one shingle."""
    detector = NearDuplicateDetector()
    detector.add("a.txt", "digest-a", detector.signature("Hello world"))

    assert detector.find_match("b.txt", detector.signature("hello  WORLD")) is not None
    assert detector.find_match("b.txt", detector.signature("hello there")) is None


def test_add__same_key_twice__replaces_the_signature(detector: NearDuplicateDetector) -> None:
    """Replace the signature of a known chunk instead of failing."""
    detector.add("a.txt", "digest-a", detector.signature(UNRELATED_TEXT))

    assert detector.find_match("b.txt", detector.signature(TEXT)) is None
    assert detector.find_match("b.txt", detector.signature(UNRELATED_TEXT)) is not None


def test_retain__digest_not_kept__forgets_the_chunk(detector: NearDuplicateDetector) -> None:
    """Forget a chunk that the document no longer has."""
    detector.retain("a.txt", set())

    assert detector.find_match("b.txt", detector.signature(TEXT)) is None


def test_retain__digest_kept__keeps_the_chunk(detector: NearDuplicateDetector) -> None:
    """Keep a chunk that the document still has."""
    detector.retain("a.txt", {"digest-a"})

    assert detector.find_match("b.txt", detector.signature(TEXT)) is not None


def test_signature_bytes__round_trip__gives_the_same_signature() -> None:
    """Store a signature as 512 bytes and read the same values back."""
    signature = NearDuplicateDetector().signature(TEXT)

    data = signature_to_bytes(signature)
    loaded = signature_from_bytes(data)

    assert len(data) == 512
    assert loaded is not None
    assert loaded.jaccard(signature) == 1.0


def test_signature_from_bytes__wrong_length__returns_none() -> None:
    """Reject bytes that do not hold 128 values."""
    assert signature_from_bytes(b"\x00" * 10) is None


def test_load__stored_signature__makes_the_chunk_known_and_computes_nothing() -> None:
    """Use a stored signature as it is."""
    detector = NearDuplicateDetector()
    stored = signature_to_bytes(detector.signature(TEXT))

    computed = detector.load([SignatureRecord("a.txt", "digest-a", signature=stored)])

    assert computed == []
    assert detector.find_match("b.txt", detector.signature(TEXT)) is not None


def test_load__record_with_text_only__computes_and_returns_the_signature() -> None:
    """Compute the signature of a chunk that was stored before the detection existed."""
    detector = NearDuplicateDetector()

    computed = detector.load([SignatureRecord("a.txt", "digest-a", signature=None, text=TEXT)])

    assert computed == [
        SignatureRecord("a.txt", "digest-a", signature=signature_to_bytes(detector.signature(TEXT)), text=None)
    ]
    assert detector.find_match("b.txt", detector.signature(TEXT)) is not None


def test_load__record_without_signature_and_text__is_skipped() -> None:
    """Skip a chunk that has neither a signature nor a text."""
    detector = NearDuplicateDetector()

    assert detector.load([SignatureRecord("a.txt", "digest-a", signature=None)]) == []
    assert detector.find_match("b.txt", detector.signature(TEXT)) is None


@pytest.mark.parametrize("threshold", [0, -0.1, 1.5])
def test_init__threshold_out_of_range__raises_value_error(threshold: float) -> None:
    """Accept only a threshold above 0 and at most 1."""
    with pytest.raises(ValueError, match="Threshold"):
        NearDuplicateDetector(threshold=threshold)


def test_import__cli_and_pipeline__do_not_load_datasketch() -> None:
    """Load datasketch only when a detector is made, because it loads scipy and slows down every command."""
    code = "import sys, ostra.cli.main, ostra.services.ingestion.ingestion_pipeline; print('datasketch' in sys.modules)"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"
