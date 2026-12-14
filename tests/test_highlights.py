from worker.core.highlights import build_ui_highlights, find_slop_spans


def test_slop_spans_have_exact_character_offsets() -> None:
    text = (
        "First, in today's fast-paced digital world, teams delve into caching—and it plays a pivotal role in speed."
    )
    spans = find_slop_spans(text)
    assert len(spans) >= 4
    for sp in spans:
        assert text[sp.start : sp.end] == sp.text
        assert sp.reason
        assert sp.suggestion

    kinds = {sp.kind for sp in spans}
    assert {"phrase", "word", "em_dash", "enum_opener"}.issubset(kinds)


def test_ui_highlights_reconstruct_exact_as_is_and_to_be_strings() -> None:
    as_is = "In today's modern world, teams delve into caching to bolster performance."
    to_be = "Teams inspect caching directly to speed up queries."
    hl = build_ui_highlights(as_is, to_be)

    assert hl.slop_spans_before >= 2
    assert hl.slop_spans_after == 0
    assert hl.changed_ratio > 0.3

    reconstructed_as_is = "".join(seg.text for seg in hl.as_is_diff)
    reconstructed_to_be = "".join(seg.text for seg in hl.to_be_diff)
    assert reconstructed_as_is == as_is
    assert reconstructed_to_be == to_be

    for seg in hl.as_is_diff:
        assert as_is[seg.start : seg.end] == seg.text
    for seg in hl.to_be_diff:
        assert to_be[seg.start : seg.end] == seg.text

    assert any(seg.op in ("replace", "insert") for seg in hl.to_be_diff)
