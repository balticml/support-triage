"""Zero-shot LLM baseline: a local Ollama server or the Gemini API.

    triage-baseline --config configs/baseline-gemini-flash-lite.yaml   # needs GEMINI_API_KEY
    triage-baseline --config configs/baseline-gemini-flash-lite.yaml --set split=realistic

The model sees the label list and one utterance (or a numbered batch of them); every answer is
normalised to a label (exact, substring, fuzzy) or counted as wrong. Predictions are appended to
`<run>/predictions.jsonl`, so an interrupted run resumes. Result schema matches `triage-eval`.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, get_args

import httpx

from support_triage import data, metrics, oos
from support_triage.cli import parser, prepare_console
from support_triage.config import SEED, YamlConfig
from support_triage.files import JsonDict, new_run_dir, read_jsonl, write_json

Backend = Literal["ollama", "gemini"]
Split = Literal["train", "validation", "test", "realistic"]


class Answer(TypedDict):
    """One reply of the LLM, with the token counts the server reports when it does."""

    text: str
    prompt_tokens: int | None
    output_tokens: int | None


# (system prompt, user text) -> the reply
Completion = Callable[[str, str], Answer]


@dataclass
class BaselineConfig(YamlConfig):
    name: str = "baseline-qwen2.5-7b"
    backend: Backend = "ollama"
    model: str = "qwen2.5:7b-instruct-q4_K_M"
    host: str = "http://localhost:11434"
    batch_size: int = 1  # utterances per request, numbered; answers are matched by number
    locales: str = "all"
    split: Split = "test"  # "realistic": the hand-written messages
    limit_per_locale: int | None = 200
    seed: int = SEED
    temperature: float = 0.0
    num_ctx: int = 2048
    num_predict: int = 16
    parallel: int = 4
    timeout_s: float = 120.0
    price_usd_per_m_input: float | None = None  # list price at run time -> cost per 1M requests
    price_usd_per_m_output: float | None = None
    cache_dir: str = "data/triage"
    runs_dir: str = "runs"

    def __post_init__(self) -> None:
        if self.backend not in get_args(Backend):
            raise ValueError(f"backend must be one of {get_args(Backend)}, got {self.backend!r}")
        if self.split not in get_args(Split):
            raise ValueError(f"split must be one of {get_args(Split)}, got {self.split!r}")


SYSTEM_TEMPLATE = """You triage customer messages for the support desk of an online shop.
The message can be in any language. Choose the single best intent from this list:

{labels}

Use out_of_scope for text that is not a customer-support request.
Answer with the intent label only, exactly as written in the list. No explanation."""

BATCH_NOTE = "\nThe utterances are numbered; answer one line per number: `<number>. <label>`."

_NOT_LABEL_CHARS = re.compile(r"[^a-z0-9_]+")
_NUMBERED = re.compile(r"^\s*(\d+)[.):]\s*(.*)$")


def build_system_prompt(names: list[str], batch_size: int = 1) -> str:
    prompt = SYSTEM_TEMPLATE.format(labels="\n".join(names))
    return prompt + BATCH_NOTE if batch_size > 1 else prompt


def number_utterances(utts: list[str]) -> str:
    return "\n".join(f"{i}. {u}" for i, u in enumerate(utts, 1))


def split_numbered(answer: str, n: int) -> list[str]:
    """Lines `<k>. <text>` -> n texts in order; a missing number gives ''."""
    out = [""] * n
    for line in answer.splitlines():
        m = _NUMBERED.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            out[int(m.group(1)) - 1] = m.group(2).strip()
    return out


def normalise(answer: str, names: list[str]) -> int:
    """Map a free-text answer to a label index; -1 when nothing plausible is found."""
    first_line = answer.strip().splitlines()[0] if answer.strip() else ""
    candidate = _NOT_LABEL_CHARS.sub("_", first_line.lower()).strip("_")
    index = {n: i for i, n in enumerate(names)}
    if candidate in index:
        return index[candidate]
    contained = [n for n in names if n in candidate]
    if contained:
        return index[max(contained, key=len)]
    close = difflib.get_close_matches(candidate, names, n=1, cutoff=0.8)
    return index[close[0]] if close else -1


def ollama_completion(cfg: BaselineConfig) -> Completion:
    """Ollama's `/api/chat`, one request per call, no retries."""
    client = httpx.Client(base_url=cfg.host, timeout=cfg.timeout_s)
    options = {
        "temperature": cfg.temperature,
        "seed": cfg.seed,
        "num_ctx": cfg.num_ctx,
        "num_predict": cfg.num_predict,
    }

    def complete(system: str, user: str) -> Answer:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body = {"model": cfg.model, "messages": messages, "stream": False, "options": options}
        r = client.post("/api/chat", json=body)
        r.raise_for_status()
        j = r.json()
        return {
            "text": j["message"]["content"],
            "prompt_tokens": j.get("prompt_eval_count"),
            "output_tokens": j.get("eval_count"),
        }

    return complete


def retry_delay_s(r: httpx.Response) -> int:
    """Seconds to wait after a 429: Gemini's `retryDelay` plus 5, or 60 when the body has none."""
    try:
        for d in r.json()["error"]["details"]:
            if "retryDelay" in d:
                return max(5, int(float(d["retryDelay"].rstrip("s"))) + 5)
    except (ValueError, KeyError, TypeError):
        pass  # not the documented error body: fall through to the default
    return 60


def gemini_completion(
    cfg: BaselineConfig, transport: httpx.BaseTransport | None = None
) -> Completion:
    """Gemini `generateContent`. Retries 429/503 without limit: free-tier quotas reset daily."""
    client = httpx.Client(
        base_url=cfg.host,
        timeout=cfg.timeout_s,
        headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")},
        transport=transport,
    )
    generation = {
        "temperature": cfg.temperature,
        "maxOutputTokens": cfg.num_predict,
        "thinkingConfig": {"thinkingLevel": "low"},
    }

    def complete(system: str, user: str) -> Answer:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": generation,
        }
        while True:
            try:
                r = client.post(f"/v1beta/models/{cfg.model}:generateContent", json=body)
            except httpx.TransportError as e:
                print(f"  {type(e).__name__}, retrying in 10 s")
                time.sleep(10)
                continue
            if r.status_code in (429, 503):
                # a 503 still counts against the free-tier daily quota: back off hard
                wait = retry_delay_s(r) if r.status_code == 429 else 300
                print(f"  HTTP {r.status_code}, retrying in {wait} s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            j = r.json()
            usage = j.get("usageMetadata", {})
            parts = j["candidates"][0].get("content", {}).get("parts", [])
            return {
                "text": "".join(p.get("text", "") for p in parts if not p.get("thought")),
                "prompt_tokens": usage.get("promptTokenCount"),
                "output_tokens": usage.get("candidatesTokenCount", 0)
                + usage.get("thoughtsTokenCount", 0),
            }

    return complete


BACKENDS: dict[Backend, Callable[[BaselineConfig], Completion]] = {
    "ollama": ollama_completion,
    "gemini": gemini_completion,
}


def load_predictions(path: Path) -> dict[str, JsonDict]:
    """Answers saved by an earlier, possibly interrupted, run, by `<locale>/<id>`."""
    return {r["key"]: r for r in read_jsonl(path)} if path.exists() else {}


def run_baseline(
    cfg: BaselineConfig, complete: Completion, run_dir: Path | None = None
) -> JsonDict:
    """Query the LLM for every utterance not answered yet in `run_dir`, then score all of them."""
    run_dir = run_dir or new_run_dir(cfg.runs_dir, cfg.name)
    cfg.save(run_dir / "config.yaml")
    cache = Path(cfg.cache_dir)
    if cfg.split == "realistic":
        names = [*data.INTENTS, oos.OOS_LABEL]
        ds = data.load_realistic(data.REALISTIC, names)
    else:
        ds = data.load_locales(cfg.locales, cfg.split, cache, cfg.limit_per_locale, cfg.seed)
        names = [*data.intent_names(ds), oos.OOS_LABEL]
    system = build_system_prompt(names, cfg.batch_size)

    pred_path = run_dir / "predictions.jsonl"
    done = load_predictions(pred_path)
    items = list(zip(ds["locale"], ds["id"], ds["utt"], ds["intent"], strict=True))
    todo = [(loc, i, utt, gold) for loc, i, utt, gold in items if f"{loc}/{i}" not in done]
    batches = [todo[k : k + cfg.batch_size] for k in range(0, len(todo), cfg.batch_size)]
    print(f"{len(ds)} utterances, {len(done)} cached, {len(todo)} to query ({cfg.model})")

    def query(batch: list[tuple[str, str, str, int]]) -> list[JsonDict]:
        t = time.perf_counter()
        utts = [utt for _, _, utt, _ in batch]
        if cfg.batch_size > 1:
            out = complete(system, number_utterances(utts))
            answers = split_numbered(out["text"], len(batch))
        else:
            out = complete(system, utts[0])
            answers = [out["text"]]
        # Tokens and wall time are per request; each row of the batch takes an equal share.
        share = len(batch)
        latency = round((time.perf_counter() - t) * 1000 / share, 1)

        def per_row(tokens: int | None) -> float | None:
            return tokens / share if tokens else None

        return [
            {
                "key": f"{loc}/{i}",
                "locale": loc,
                "id": i,
                "utt": utt,
                "label": int(gold),
                "answer": answer,
                "pred": normalise(answer, names),
                "prompt_tokens": per_row(out.get("prompt_tokens")),
                "output_tokens": per_row(out.get("output_tokens")),
                "latency_ms": latency,
            }
            for (loc, i, utt, gold), answer in zip(batch, answers, strict=True)
        ]

    t0 = time.time()
    n = 0
    with (
        pred_path.open("a", encoding="utf-8") as fh,
        ThreadPoolExecutor(max_workers=cfg.parallel) as pool,
    ):
        for rows in pool.map(query, batches):
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[row["key"]] = row
            fh.flush()
            n += len(rows)
            if n % 200 < len(rows):  # this batch passed a multiple of 200
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    wall = time.time() - t0

    rows = [done[f"{loc}/{i}"] for loc, i, _, _ in items]
    throughput = round(len(todo) / wall, 2) if todo and wall else None
    result = baseline_result(cfg, run_dir.name, rows, len(names), throughput)
    write_json(run_dir / "eval" / f"{cfg.split}.json", result)
    write_json(run_dir / "summary.json", {"name": cfg.name, "model": cfg.model})
    return result


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def baseline_result(
    cfg: BaselineConfig,
    run: str,
    rows: list[JsonDict],
    n_classes: int,
    throughput: float | None,
) -> JsonDict:
    """The `triage-eval` schema plus unparsable answers, tokens and the cost at list price."""
    y_true = [r["label"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    by_locale = metrics.per_locale([r["locale"] for r in rows], y_true, y_pred, n_classes)
    latencies = sorted(r["latency_ms"] for r in rows)
    tokens = {
        "prompt_mean": mean([r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]),
        "output_mean": mean([r["output_tokens"] for r in rows if r.get("output_tokens")]),
    }
    result: JsonDict = {
        "run": run,
        "model": cfg.model,
        "split": cfg.split,
        "limit_per_locale": cfg.limit_per_locale,
        "backend": cfg.backend,
        "overall": metrics.summarize(by_locale),
        "by_locale": by_locale,
        "unparsable": sum(p == -1 for p in y_pred),
        "latency_ms": {
            "median": latencies[len(latencies) // 2] if latencies else None,
            "p95": latencies[int(len(latencies) * 0.95)] if latencies else None,
            "parallel": cfg.parallel,
            "batch_size": cfg.batch_size,
        },
        "throughput_utt_per_s": throughput,
        "tokens": tokens,
    }
    if cfg.price_usd_per_m_input is not None and tokens["prompt_mean"]:
        result["cost_usd_per_1m_requests"] = round(
            tokens["prompt_mean"] * cfg.price_usd_per_m_input
            + (tokens["output_mean"] or 0) * (cfg.price_usd_per_m_output or 0),
            2,
        )
    return result


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--resume", type=Path, default=None, help="existing run dir to continue")
    a = p.parse_args(argv)
    cfg = BaselineConfig.load(a.config, a.set)
    result = run_baseline(cfg, BACKENDS[cfg.backend](cfg), a.resume)
    print(metrics.format_table(result))
    print("unparsable answers:", result["unparsable"])
    if "cost_usd_per_1m_requests" in result:
        print(f"cost per 1M requests at list price: ${result['cost_usd_per_1m_requests']}")


if __name__ == "__main__":
    main()
