from worker.detectors.slop_heuristics import SlopHeuristicsDetector

AI_SLOP_SAMPLE = (
    "In today's fast-paced digital world, artificial intelligence plays a pivotal role in "
    "transforming how teams build software. It's worth noting that modern tools not only boost "
    "productivity, but also foster seamless collaboration across multifaceted organizations. "
    "Moreover, navigating the complexities of cloud infrastructure requires a holistic approach—"
    "one that serves as a testament to meticulous planning. In conclusion, leveraging cutting-edge "
    "workflows will unlock the full potential of every developer."
)

HUMAN_SAMPLE = (
    "Our deploy script broke twice on Friday because the staging database ran out of disk space. "
    "I trimmed old migration logs, bumped the volume to 80 GB, and added a basic alert at 75%. "
    "Nothing fancy. Just enough so Monday morning stays quiet. Next week I'll move the nightly "
    "backups to object storage so the local disk stops filling up."
)


def test_slop_detector_flags_ai_slop() -> None:
    det = SlopHeuristicsDetector()
    res = det.score(AI_SLOP_SAMPLE, threshold_pct=35.0)
    assert res.ai_pct >= 55.0
    assert res.passed is False
    assert "delve" not in res.details["matched_words"]
    assert "pivotal" in res.details["matched_words"]
    assert len(res.details["matched_phrases"]) >= 3
    assert len(res.feedback) >= 2


def test_slop_detector_passes_human_prose() -> None:
    det = SlopHeuristicsDetector()
    res = det.score(HUMAN_SAMPLE, threshold_pct=35.0)
    assert res.ai_pct < 30.0
    assert res.passed is True
    assert res.details["matched_words"] == []
    assert res.details["matched_phrases"] == []
