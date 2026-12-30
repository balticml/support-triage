"""Build the README results tables from finished runs. Nothing is typed by hand.

    triage-report
    triage-report --locales en,pl --readme README.md

Reads `runs/*/eval/test.json` (fine-tuned models and LLM baselines share the schema) and the
`export.json` of the shipped artifacts (sizes, parity, ONNX latency), prints Markdown and
optionally writes it between the `RESULTS` markers of a README.
"""

from __future__ import annotations

from pathlib import Path

from support_triage.cli import parser, prepare_console
from support_triage.files import JsonDict, read_json

HEADLINE_LOCALES = ("en", "pl", "de", "fr", "es")
# The exports published on the Hub; other directories under artifacts/ are experiments.
SHIPPED_ARTIFACTS = ("mmbert-small-support-triage", "mmbert-small-support-triage-extra-light")
BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
NA = "—"


def load_results(runs_dir: Path) -> list[JsonDict]:
    """Test results, each with its realistic-messages result attached when there is one.

    `triage-eval` writes both into one run. An LLM baseline scores the hand-written messages in
    a run of its own (`--set split=realistic`), which is attached to the test result of the same
    `model`, the latest such run when there are several.
    """
    runs_dir = Path(runs_dir)
    separate: dict[str, JsonDict] = {}
    for f in sorted(runs_dir.glob("*/eval/realistic.json")):
        if not f.with_name("test.json").exists():
            real = read_json(f)
            separate[real["model"]] = real["overall"]
    results = []
    for f in sorted(runs_dir.glob("*/eval/test.json")):
        result = read_json(f)
        own = f.with_name("realistic.json")
        if own.exists():
            result["realistic"] = read_json(own)["overall"]
        elif result.get("model") in separate:
            result["realistic"] = separate[result["model"]]
        results.append(result)
    return results


def load_exports(artifacts_dir: Path, names: tuple[str, ...] = SHIPPED_ARTIFACTS) -> list[JsonDict]:
    """`<artifacts_dir>/<name>/export.json` of every `names` that exists, with its `name`."""
    files = [Path(artifacts_dir) / name / "export.json" for name in names]
    return [{"name": f.parent.name, **read_json(f)} for f in files if f.exists()]


def pct(x: float | None) -> str:
    return NA if x is None else f"{100 * x:.1f}"


def markdown_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def describe_latency(latency: JsonDict) -> str:
    """Per-utterance latency of a baseline (median under concurrency) or of each device."""
    if not latency:
        return NA
    if "median" in latency:  # LLM baseline: wall time per utterance under concurrency
        how = f"{latency.get('parallel', 1)} parallel"
        if latency.get("batch_size", 1) > 1:
            how = f"{latency['batch_size']} per request, " + how
        return f"{latency['median']:.0f} ms median ({how})"
    return ", ".join(f"{v:.1f} ms {k.split('_')[0]}" for k, v in latency.items())


def describe_oos(o: JsonDict | None) -> str:
    """Out-of-scope recall with the false-reject rate in brackets."""
    return NA if not o else f"{pct(o['mean_locale_recall'])} ({pct(o['false_reject_rate'])})"


def results_table(results: list[JsonDict], locales: tuple[str, ...] = HEADLINE_LOCALES) -> str:
    """One row per run: headline locales, mean over all locales, n, latency, cost."""
    head = ["run", "model", *locales, "all (mean of locales)", "n test", "latency"]
    head += ["realistic messages", "API cost / 1M", "not-a-request recall (false reject)"]
    rows = []
    for r in results:
        by, overall = r.get("by_locale", {}), r.get("overall", {})
        rows.append(
            [
                r.get("run", "?"),
                str(r.get("model", "?")),
                *[pct(by[loc]["accuracy"]) if loc in by else NA for loc in locales],
                pct(overall.get("mean_locale_accuracy")) if overall.get("n_locales") else NA,
                str(overall.get("n", NA)),
                describe_latency(r.get("latency_ms", {})),
                pct(r["realistic"]["accuracy"]) if "realistic" in r else NA,
                f"${r['cost_usd_per_1m_requests']:,.0f}" if "cost_usd_per_1m_requests" in r else NA,
                describe_oos(r.get("out_of_scope")),
            ]
        )
    return markdown_table(head, rows)


def export_table(exports: list[JsonDict]) -> str:
    """One row per browser artifact: size, vocabulary, int8 parity and ONNX Runtime latency."""
    head = ["artifact", "params", "vocab", "fp32", "int8", "int8 vs fp32 agreement", "ORT CPU int8"]
    rows = []
    for e in exports:
        sizes = e.get("size_mb", {})
        parity = e.get("parity", {}).get("model_quantized.onnx", {})
        latency = e.get("latency_ms_cpu_bs1", {}).get("model_quantized.onnx")
        vocab = (
            f"{e['vocab_size_pruned']:,} of {e['vocab_size_original']:,}"
            if e.get("pruned")
            else f"{e.get('vocab_size_original', 0):,}"
        )
        rows.append(
            [
                e["name"],
                f"{e.get('params', 0) / 1e6:.1f}M",
                vocab,
                f"{sizes.get('model.onnx', 0):.0f} MB",
                f"{sizes.get('model_quantized.onnx', 0):.0f} MB",
                f"{pct(parity.get('argmax_agreement'))} %" if parity else NA,
                f"{latency:.1f} ms" if latency else NA,
            ]
        )
    return markdown_table(head, rows)


def inject(readme: Path, block: str) -> None:
    """Replace everything between the RESULTS markers in `readme` with `block`."""
    text = readme.read_text(encoding="utf-8")
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    new = text[:start] + "\n" + block.strip() + "\n" + text[end:]
    readme.write_text(new, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--locales", default=",".join(HEADLINE_LOCALES))
    p.add_argument("--readme", type=Path, default=None, help="write the tables into this README")
    a = p.parse_args(argv)
    block = "\n\n".join(
        [
            "**Accuracy on the test split (%)**",
            results_table(load_results(a.runs), tuple(a.locales.split(","))),
            "**Browser artifact**",
            export_table(load_exports(a.artifacts)),
        ]
    )
    print(block)
    if a.readme:
        inject(a.readme, block)


if __name__ == "__main__":
    main()
