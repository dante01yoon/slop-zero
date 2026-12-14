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
    assert locked.verify_preserved("No framework here", ["FastAPI"]) == ["FastAPI"]
