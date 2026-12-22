from worker.core.locking import lock_segments


def test_lock_and_restore_code_and_urls() -> None:
    text = (
        "Check https://example.com/docs?x=1 and run `uv run pytest`.\n"
        "```python\ndef hello():\n    return 'world'\n```\n"
        "Keep FastAPI intact."
    )
    locked = lock_segments(text, preserve_terms=["FastAPI"])
    assert "https://example.com/docs?x=1" not in locked.text
    assert "`uv run pytest`" not in locked.text
    assert "def hello():" not in locked.text
    assert "__LOCK_0__" in locked.text

    restored = locked.restore(locked.text)
    assert restored == text
    assert locked.verify_preserved(restored, ["FastAPI"]) == []
    assert locked.verify_preserved(restored.replace("FastAPI", "it"), ["FastAPI"]) == ["FastAPI"]


def test_dropped_url_detected_even_when_it_prefixes_another() -> None:
    locked = lock_segments("See https://a.com and https://a.com/docs")
    assert locked.verify_preserved("See https://a.com/docs", []) == ["https://a.com"]
    assert locked.verify_preserved("https://a.com/docs, https://a.com", []) == []


def test_restore_drops_placeholders_the_model_invented() -> None:
    assert lock_segments("No links here.").restore("No links __LOCK_0__.") == "No links."
    literal = "Docs mention __LOCK_9__ literally."
    assert lock_segments(literal).restore(literal) == literal
