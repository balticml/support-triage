from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from support_triage import baseline_llm as bl
from support_triage.files import read_json

NAMES = ["track_order", "cancel_order", "get_refund", "recover_password"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("track_order", 0),
        ("  Track_Order.\n", 0),
        ("`get_refund`", 2),
        ("The intent is: recover_password", 3),
        ("cancel order", 1),
        ("cancel_orde", 1),
        ("track_order\ncancel_order", 0),
        ("I don't know", -1),
        ("", -1),
    ],
)
def test_an_answer_maps_to_a_label_exactly_by_substring_or_fuzzily(
    answer: str, expected: int
) -> None:
    assert bl.normalise(answer, NAMES) == expected


def test_the_system_prompt_lists_every_label_and_explains_numbering_only_for_batches() -> None:
    single = bl.build_system_prompt(NAMES)
    assert all(n in single for n in NAMES)
    assert "numbered" not in single
    assert "numbered" in bl.build_system_prompt(NAMES, batch_size=5)


def test_numbered_answers_are_matched_by_number_not_by_position() -> None:
    assert bl.number_utterances(["a", "b"]) == "1. a\n2. b"
    answer = "1. track_order\n3) get_refund\nnoise\n2. cancel_order\n9. ignored\n0. ignored"
    assert bl.split_numbered(answer, 3) == ["track_order", "cancel_order", "get_refund"]
    assert bl.split_numbered("", 2) == ["", ""]


@pytest.mark.parametrize(
    ("body", "seconds"),
    [
        ({"error": {"details": [{"@type": "x"}, {"retryDelay": "17s"}]}}, 22),
        ({"error": {"details": [{"retryDelay": "0.4s"}]}}, 5),
        ({"error": {"message": "quota"}}, 60),
        ([], 60),
    ],
)
def test_a_429_waits_as_long_as_gemini_says_plus_five_seconds(body: object, seconds: int) -> None:
    assert bl.retry_delay_s(httpx.Response(429, json=body)) == seconds


def test_a_run_scores_every_answer_and_resumes_without_asking_again(
    tmp_path: Path, cache_dir: Path
) -> None:
    calls = []

    def fake(_system: str, user: str) -> bl.Answer:
        calls.append(user)
        answer = "track_order" if "where" in user or "gdzie" in user else "no idea"
        return {"text": answer, "prompt_tokens": 100, "output_tokens": 3}

    cfg = bl.BaselineConfig(
        name="fake",
        locales="en,pl",
        limit_per_locale=None,
        parallel=2,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    res = bl.run_baseline(cfg, fake)
    assert res["overall"]["n"] == 8
    assert res["by_locale"]["en"]["accuracy"] == 0.25
    assert res["unparsable"] == 6
    assert res["tokens"]["prompt_mean"] == 100
    run_dir = Path(cfg.runs_dir) / res["run"]
    assert read_json(run_dir / "eval" / "test.json")["overall"] == res["overall"]
    assert len(calls) == 8

    resumed = bl.run_baseline(cfg, fake, run_dir)
    assert len(calls) == 8
    assert resumed["overall"] == res["overall"]


def test_a_batched_run_shares_tokens_and_cost_between_the_rows_of_a_request(
    tmp_path: Path, cache_dir: Path
) -> None:
    sizes = []

    def fake(_system: str, user: str) -> bl.Answer:
        lines = user.splitlines()
        sizes.append(len(lines))
        return {
            "text": "\n".join(f"{i}. track_order" for i in range(1, len(lines) + 1)),
            "prompt_tokens": 50 * len(lines),
            "output_tokens": 2 * len(lines),
        }

    cfg = bl.BaselineConfig(
        name="fake-batched",
        locales="en,pl",
        limit_per_locale=None,
        batch_size=3,
        parallel=1,
        price_usd_per_m_input=1.0,
        price_usd_per_m_output=10.0,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    res = bl.run_baseline(cfg, fake)
    assert sizes == [3, 3, 2]
    assert res["overall"]["n"] == 8
    assert res["unparsable"] == 0
    assert res["tokens"] == {"prompt_mean": 50.0, "output_mean": 2.0}
    assert res["cost_usd_per_1m_requests"] == 70.0  # 50 * $1 + 2 * $10 per million
    assert res["latency_ms"]["batch_size"] == 3


def test_gemini_retries_a_503_skips_thoughts_and_counts_them_as_output() -> None:
    status = iter([503, 200])
    thought = {"text": "think", "thought": True}
    usage = {"promptTokenCount": 40, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}

    def handler(request: httpx.Request) -> httpx.Response:
        code = next(status)
        if code != 200:
            return httpx.Response(code, json={"error": {"message": "busy"}})
        assert "x-goog-api-key" in request.headers
        assert "1. hi" in request.read().decode()
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [thought, {"text": "1. track_order"}]}}],
                "usageMetadata": usage,
            },
        )

    cfg = bl.BaselineConfig(backend="gemini", host="https://example.test", batch_size=2)
    complete = bl.gemini_completion(cfg, transport=httpx.MockTransport(handler))
    with patch("support_triage.baseline_llm.time.sleep") as sleep:
        out = complete("sys", "1. hi\n2. yo")
    sleep.assert_called_once_with(300)
    assert out == {"text": "1. track_order", "prompt_tokens": 40, "output_tokens": 12}
