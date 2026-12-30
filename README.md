# support-triage

A small model that reads a customer message in any of 10 European languages, names the
department and the request, says "not a support request" to everything else, runs in the
visitor's browser, and is benchmarked against a zero-shot LLM.
[Live demo](https://balticml.eu/demos/support-triage/).

- Model: [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (ModernBERT,
  hidden 384), its first 16 of 22 layers fine-tuned for 27 request types in 11 departments plus
  `out_of_scope`.
- Data: [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
  (English, 26,872 requests), machine-translated with MADLAD-400 into pl, de, fr, es, it, nl,
  pt, cs, sv; a "not a request" class from FLORES-200 and Tatoeba sentences; 1,625 hand-written
  messages, 160 as a second test set and 1,465 for training (`data/realistic/`).
- Baseline: a local open LLM (Qwen 2.5 7B instruct, int4, through Ollama), zero-shot.
  `triage-baseline` also calls the Gemini API; no Gemini run is in the table.
- Runtime: ONNX, weight-only int8, transformers.js; WebGPU with a WASM fallback. Text never
  leaves the page. Computers load the 16-layer model: a 55 MB download and about 240 MB of
  browser memory. Phones and tablets load
  [`mmbert-small-support-triage-extra-light`](https://huggingface.co/balticml/mmbert-small-support-triage-extra-light):
  12 layers, 47 MB and about 190 MB, 91.9% instead of 96.9% on the hand-written messages
  (int8, table in `MODEL_CARD_EXTRA_LIGHT.md`), on WASM with one thread.

## The problem

Every support inbox starts with the same step: who should read this, and what does the customer
want? Doing it with a hosted LLM costs money per message, adds latency and sends customer text
to a third party. A small model fine-tuned on the task is faster, cheaper and private, and on
in-domain data at least as accurate. This repo is the whole path: data, fine-tune, evaluate,
compare, export, ship to a web page.

## Results

<!-- RESULTS:BEGIN -->
**Accuracy on the test split (%)**

| run | model | en | pl | de | fr | es | all (mean of locales) | n test | latency | realistic messages | API cost / 1M | not-a-request recall (false reject) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261101-190958-mmbert-small | jhu-clsp/mmBERT-small | 99.8 | 98.9 | 99.2 | 99.4 | 99.6 | 99.5 | 12289 | 16.1 ms cpu, 15.7 ms cuda | 48.1 | — | 99.7 (0.1) |
| 20261101-192333-mmbert-small | jhu-clsp/mmBERT-small | 99.8 | 99.0 | 99.3 | 99.4 | 99.5 | 99.4 | 12289 | 17.4 ms cpu, 15.8 ms cuda | 73.8 | — | 99.3 (0.1) |
| 20261101-193239-mmbert-base | jhu-clsp/mmBERT-base | 99.9 | 98.9 | 99.3 | 99.4 | 99.4 | 99.4 | 12289 | 31.7 ms cpu, 33.7 ms cuda | 75.6 | — | 99.6 (0.1) |
| 20261101-193308-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 98.9 | 99.4 | 99.4 | 99.3 | 99.4 | 12289 | 17.9 ms cpu, 45.7 ms cuda | 85.6 | — | 99.3 (0.1) |
| 20261101-195705-mmbert-small | jhu-clsp/mmBERT-small | 99.8 | 99.1 | 99.2 | 99.4 | 99.4 | 99.4 | 12289 | 16.0 ms cpu, 15.4 ms cuda | 97.5 | — | 99.2 (0.1) |
| 20261101-201057-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 98.8 | 99.4 | 99.4 | 99.5 | 99.5 | 12289 | 15.7 ms cpu, 15.3 ms cuda | 96.2 | — | 99.2 (0.1) |
| 20261103-100349-mmbert-small | jhu-clsp/mmBERT-small | 99.8 | 99.2 | 99.4 | 99.4 | 99.4 | 99.4 | 12289 | 15.9 ms cpu, 15.8 ms cuda | 98.1 | — | 99.2 (0.0) |
| 20261103-101500-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 99.4 | 99.3 | 99.4 | 99.4 | 99.5 | 12289 | 16.2 ms cpu, 15.4 ms cuda | 95.6 | — | 99.1 (0.1) |
| 20261103-102601-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 99.3 | 99.4 | 99.4 | 99.6 | 99.5 | 12289 | 15.9 ms cpu, 18.9 ms cuda | 95.6 | — | 99.3 (0.1) |
| 20261103-103654-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 99.1 | 99.2 | 99.3 | 99.4 | 99.4 | 12289 | 16.9 ms cpu, 20.6 ms cuda | 95.6 | — | 99.1 (0.1) |
| 20261103-111242-mmbert-small-l22 | jhu-clsp/mmBERT-small | 99.9 | 99.0 | 99.3 | 99.4 | 99.4 | 99.4 | 12289 | 15.9 ms cpu, 15.6 ms cuda | 95.0 | — | 99.2 (0.1) |
| 20261103-112304-mmbert-small-l16 | jhu-clsp/mmBERT-small | 99.8 | 98.9 | 99.4 | 99.4 | 99.4 | 99.4 | 12289 | 12.3 ms cpu, 11.3 ms cuda | 97.5 | — | 98.9 (0.1) |
| 20261103-113103-mmbert-small-l12 | jhu-clsp/mmBERT-small | 99.8 | 99.0 | 99.0 | 99.3 | 99.3 | 99.3 | 12289 | 8.5 ms cpu, 8.6 ms cuda | 93.1 | — | 98.6 (0.1) |
| 20261103-113745-mmbert-small-l8 | jhu-clsp/mmBERT-small | 99.9 | 99.0 | 99.2 | 99.4 | 99.5 | 99.3 | 12289 | 5.1 ms cpu, 13.0 ms cuda | 88.8 | — | 97.0 (0.1) |
| 20261103-114307-mmbert-small | jhu-clsp/mmBERT-small | 99.9 | 98.9 | 99.4 | 99.4 | 99.4 | 99.4 | 12289 | 11.3 ms cpu, 15.6 ms cuda | 96.2 | — | 98.9 (0.1) |
| 20261104-002145-baseline-qwen2.5-7b | qwen2.5:7b-instruct-q4_K_M | 76.0 | 72.0 | 71.8 | 73.1 | 74.3 | 73.0 | 10000 | 91 ms median (25 per request, 2 parallel) | 86.9 | — | — |

**Browser artifact**

| artifact | params | vocab | fp32 | int8 | int8 vs fp32 agreement | ORT CPU int8 |
|---|---|---|---|---|---|---|
| mmbert-small-support-triage | 48.8M | 46,681 of 256,000 | 198 MB | 52 MB | 100.0 % | 5.7 ms |
| mmbert-small-support-triage-extra-light | 41.1M | 46,681 of 256,000 | 167 MB | 44 MB | 100.0 % | 5.2 ms |
<!-- RESULTS:END -->

Accuracy is per locale on the test split (English: 2,569 held-out Bitext requests; other
locales: 1,080 machine-translated requests each, 40 per intent); "all" is the unweighted mean
over 10 locales. "Realistic messages" is accuracy on the 160 hand-written messages in
`data/realistic/messages.jsonl` (28 classes including `out_of_scope`), which no model saw in
training, scored in PyTorch fp32; the int8 files the browser loads score 96.9 (16 layers) and
91.9 (extra-light) in ONNX Runtime (`export.json` of each artifact). An LLM's run on these
messages is a run of its own, which the report joins to its test run by model name. The LLMs
are scored on a seeded subsample of 1,000 per locale with 25 messages per request, so their
latency is the per-message share of a request, for Qwen on the local GPU. "API cost / 1M" is
measured tokens per message times the public list price on the run date (the local model has
none). "Not-a-request recall" is the share of held-out FLORES and Tatoeba sentences the model
rejects; "false reject" the share of test requests it rejects. "int8 vs fp32 agreement" is the
share of messages where the browser model picks the same class as PyTorch fp32.

- Every run nearly solves the test split (99.4 to 99.5 mean over 10 locales): Bitext requests
  are templated, so the split measures little. The column that matters is "realistic
  messages". It went from 48.1 to 96 through data alone: unrelated sentences attached to
  requests and richer message templates (48.1 → 73.8), then 325, 525 and 705 hand-written
  training messages (85.6, 97.5, 96.2). mmBERT-base on the same recipe without the hand-written
  rows: 75.6. Model size bought 2 points, written messages bought 22.
- The 160-message set is near saturation and stays flat (95 to 98 across seeds, repeat counts
  and data additions, all within noise), so later choices were made on short blind probes
  that are not in the repo: 440 short emotional lines ("your product sucks", "best shop ever",
  in all ten languages; ids `s-*` and `h-*` in `data/realistic/train.jsonl`) fixed
  `place_order` / `out_of_scope` answers to such text; 160 short commands and fragments
  ("compute the loop", "Berlin") as `out_of_scope` (`o-*`), 140 very short requests (`y-*`)
  and 20 "I love this shop" lines (`v-*`) fixed junk landing on a department with 40%
  confidence. 705 + 440 + 160 + 140 + 20 = 1,465 training messages.
- Fewer layers: the runs `-l22`, `-l16`, `-l12` and `-l8` keep the first 22, 16, 12 and 8 of
  the encoder's layers: 95.0, 97.5, 93.1 and 88.8 on the hand-written messages at 15.9, 12.3,
  8.5 and 5.1 ms per message on the CPU (the 22- and 16-layer runs saw 1,445 hand-written rows,
  the 12- and 8-layer runs 1,465, the 20 "I love this shop" lines having been added in
  between). Sixteen layers lose nothing measurable and save a quarter of the latency; twelve
  start to cost accuracy. The shipped run (`20261103-114307`) is the 16-layer recipe re-run on
  the final 1,465 rows: 99.4 on the test split, 96.2 on the hand-written messages (within the
  seed spread of the 97.5 grid run), 98.9% of held-out Wikipedia, news and Tatoeba sentences
  rejected and 0.10% of real requests, 5.7 ms per message on four CPU threads, 48.8M
  parameters, 52 MB int8. The same recipe with seeds 7 and 2026, not kept in the table: 93.1
  and 96.2 on the hand-written messages, 99.2 and 98.8 out-of-scope recall; three points on 160
  items is the seed spread, so no single run in the table above is distinguishable from its
  neighbours.
- The 96 is an upper bound. The test messages and the hand-written training messages come
  from the same author, with disjoint scenarios, products, names and order numbers (the longest
  wording a training row shares with a test message is five words, in one pair). The test split
  and the out-of-scope sentences do not depend on that author.
- int8 costs nothing measurable: the browser model agrees with fp32 on all 400 parity messages,
  52 MB plus a 3 MB pruned tokenizer (34 MB in full).
- The open LLM (Qwen 2.5 7B instruct, int4, zero-shot with the label list, run
  `20261104-002145`) scores 73.0 on the test split and 86.9 on the hand-written messages, at
  91 ms per message on the GPU with 25 messages per request; 67 of 10,000 answers were not a
  label at all. A hosted LLM at list price would cost about $23 per million test messages and
  $35 per million hand-written ones (Gemini Flash-Lite prices, token counts measured with the
  Qwen tokenizer, so an estimate).

## Design

The decisions that shape the repo, and what each one costs.

- **An encoder, not an LLM.** Routing a message is classification over a fixed label set: one
  forward pass of a 49M-parameter encoder, 5.7 ms on four CPU threads, against 91 ms per
  message on a GPU for a zero-shot 7B LLM that scores 86.9 instead of 96.2 on the hand-written
  messages. The cost: the label set is fixed at training time. A new request type needs
  examples and a retrain, where an LLM needs a line in its prompt.
- **Data before model size.** The hand-written messages went from 48.1 to 96 through data;
  mmBERT-base on the same recipe without the hand-written rows reached 75.6. The cost: the
  hand-written training and test messages share an author, so 96 is an upper bound.
- **One normalisation, written twice.** Every input is lower-cased and stripped of punctuation,
  in training (`text.py`) and in the browser (`web/text.js`); both test suites read
  `tests/normalise_cases.json`, so the two cannot drift apart. Casing and punctuation can then
  never separate requests from everything else, and the model cannot read tone from them
  either: the tone flag comes from the words, through `complaint` and `review`.
- **Fewer layers, two models.** Keeping 16 of the 22 encoder layers loses nothing measurable
  and saves a quarter of the latency; 12 cost accuracy (see above). Computers get 16 layers,
  phones and tablets the 12-layer model, which needs less memory, and the page says so.
- **Pruning inside the graph, not in the tokenizer.** The export keeps the 46,681 embedding
  rows that occur in the train and validation splits (requests and out-of-scope sentences) and
  remaps ids in the ONNX graph, so token ids never change and one graph serves the full and the
  pruned tokenizer. The pruned tokenizer is exact on any text made of kept tokens (the argument
  is in `tokenizer_prune.py`, the check is `--verify`). The cost: words the model never saw are
  split into known pieces. On the hand-written messages that changes nothing for the 16-layer
  model and costs 3 of 160 for the 12-layer one.
- **Weight-only int8 with standard ONNX ops.** Weights are stored as int8 and dequantised in
  the graph (`DequantizeLinear`, `Gather`, `Cast`, `Mul`); activations stay fp32. The same file
  runs on WASM and WebGPU and agrees with PyTorch fp32 on 400 of 400 parity messages. The
  cost: WebGPU holds the dequantised weights in fp32, about 200 MB, which is why phones run
  WASM.
- **Pinned tags and a fallback chain.** The widget loads Hub tags, never `main`: the browser
  cache is keyed by URL, so a new model needs a new tag. When a tag cannot be fetched it falls
  back to the previous one, down to v1.2.0, and a WebGPU failure retries on WASM; on iOS it
  skips the Cache Storage copy of the files (reasons in `web/model.js`). `web/model.test.js`
  pins the chain down against a fake transformers.js.
- **Results come from run directories.** Every run writes its config, log and metrics to
  `runs/<timestamp>-<name>/`; `triage-report` builds the tables above from them, so no number
  in them is typed by hand. Configs are YAML files that reject unknown keys.
- **No build step for the widget.** Plain ES modules with JSDoc types (checked by
  `tsc --checkJs`) and no npm dependencies at runtime. The website copies a tagged release, so
  a change here never reaches the site by accident.

## Reproduce

### Locally (any CUDA 12.8 card; RTX 5070 Ti used here)

```bash
uv sync                                                # torch from the CUDA 12.8 index
uv run triage-data                                     # Bitext CSV -> data/triage/en/
uv run triage-oos                                      # FLORES-200 + Tatoeba -> data/oos/ (245 MB download)
uv run triage-translate                                # MADLAD-400 3B, 9 locales, on the GPU
uv run triage-train --config configs/smoke.yaml        # en + pl, 1 epoch, ~2 min
uv run triage-train --config configs/mmbert-small.yaml # the shipped recipe
uv run triage-eval --run runs/<timestamp>-mmbert-small
uv run triage-baseline --config configs/baseline-qwen2.5-7b.yaml   # Ollama running locally
uv run triage-baseline --config configs/baseline-qwen2.5-7b.yaml --set split=realistic  # a run of its own
GEMINI_API_KEY=... uv run triage-baseline --config configs/baseline-gemini-flash-lite.yaml  # or -flash
uv run triage-export --run runs/<timestamp>-mmbert-small \
    --out artifacts/mmbert-small-support-triage --prune-vocab
uv run triage-map --run runs/<timestamp>-mmbert-small  # web/map.json, ~1 min on a CPU
uv run triage-export --run runs/20261103-113103-mmbert-small-l12 \
    --out artifacts/mmbert-small-support-triage-extra-light --prune-vocab  # the extra-light model
uv run triage-prune-tokenizer --model artifacts/mmbert-small-support-triage-extra-light --verify
uv run triage-prune-tokenizer --model artifacts/mmbert-small-support-triage --verify
powershell -ExecutionPolicy Bypass -File scripts/publish-models.ps1 -Tag <tag> \
    -ExtraLightTag <tag> -Message "<what changed>"   # Hub upload and tags (needs write access)
uv run triage-report --readme README.md
```

Each run writes `runs/<timestamp>-<name>/` with its config, log history, `summary.json` and
model. `data/` (except the hand-written messages), `runs/` and `artifacts/` are not committed.
CPU-only machine: `uv sync --no-install-package torch`, then
`uv pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Development checks (as in CI)

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                                        # strict, src and tests
uv run pytest                                      # tiny random models on a CPU, 3.11 and 3.12 in CI
node --test "web/*.test.js"
npx --yes prettier@3.3.3 --check "web/*.js"        # print width 120, .prettierrc.json
npx --yes -p typescript@5.6.3 tsc -p jsconfig.json # the widget's JSDoc types
```

### Widget against a local export

```bash
python -m http.server 8000     # repo root; open /web/?local=mmbert-small-support-triage
```

The widget is a set of dependency-free ES modules in `web/` that import each other by relative
path; transformers.js is imported at runtime from a pinned CDN URL. `triage-widget.css` styles
everything the widget creates; the page links it and supplies the colour and font tokens and the
`.panel`, `.eyebrow` and `.notice` classes (`index.html`, the dev page, shows which).

| file | holds |
|---|---|
| `triage-widget.js` | the entry and its only export, `createTriageWidget(root, options)`: the DOM widget |
| `config.js` | labels in plain words, the options and their defaults, the URL switches |
| `text.js` | pure helpers: normalisation as in training, label names, tone, word weights |
| `model.js` | device detection, the model fallback chain, loading with transformers.js |
| `map.js` | the request-type map |
| `debug.js` | the `?debug` log |
| `map.json` | the map's layout (`triage-map`) |
| `triage-widget.css` | the styles |

Each module has its `*.test.js` next to it; `types.d.ts` only serves the type check
(`jsconfig.json` at the root) and is not vendored.

Support switches, read from the page URL and inert without them: `?debug` shows a timestamped
log in the widget (download steps, model ready, each classification, 15 s of idle ticks) and
keeps it in localStorage, so after a crash and reload the page shows where the previous run
stopped; `?device=webgpu|wasm`, `?model=full|extra-light`, `?cache=0|1` (Cache Storage, off on
iOS by default), `?wasm=plain|bundled` (ONNX Runtime build on WASM) and `?threads=N` (1 to 8)
isolate a cause on a visitor's device.

## How it works

1. `data.py`: the Bitext CSV, placeholders filled with plausible values, de-duplicated,
   stratified 80/10/10 split per intent. `translate.py`: MADLAD-400 3B translates a stratified
   sample of each split into the other nine locales. `oos.py`: FLORES-200 + Tatoeba sentences
   for the "not a request" class.
2. `train.py`: Hugging Face `Trainer`, YAML configs, fixed seeds, bf16, all locales mixed.
   70% of the training rows are wrapped into a message (greeting, details, sign-off from
   `templates.py`), 40% of request rows get an unrelated sentence attached, 30% get a typo or
   a swapped word; the 1,465 hand-written messages are repeated 12 times. `layers: 16` keeps
   the first 16 encoder layers before fine-tuning. Every input is lower-cased and stripped of
   punctuation (`text.normalise_text`). The out-of-scope class has loss weight 0.3.
3. `evaluate.py`: accuracy and macro-F1 per locale, out-of-scope recall and false-reject rate,
   accuracy on the realistic messages, latency, every error saved for analysis.
4. `baseline_llm.py`: the LLM sees the 28 labels and a numbered batch of messages; answers
   are normalised (exact, substring, fuzzy), anything else counts as wrong. Resumable, honours
   the free tier's retry delays.
5. `export_onnx.py` + `quantize.py`: `torch.onnx.export` with eager attention; vocabulary
   pruning keeps the embedding rows seen in train+validation and remaps ids inside the graph
   (tokenizer unchanged); weight-only int8 with standard ONNX ops.
6. `web/`: transformers.js text-classification pipeline; an inbox of sample messages sorted
   on the visitor's device, then a compose box; department + request + confidence per message,
   and a tone flag (upset or happy customer) read off the probability of `complaint` or `review`;
   under 50% confidence the widget says it is not sure instead of naming a department.
7. `tokenizer_prune.py`: the pruned tokenizer of both models. It keeps the tokens the export
   kept, every token BPE forms on the way to one of them, the byte and special tokens, and the
   merges between them (51,032 of 256,000 tokens, 128,416 of 580,604 merges), ids unchanged.
   Text whose full tokenization uses only kept tokens comes out identical (all 9,819 such
   texts in the check).
8. `intent_map.py` + `web/map.json`: the map below the compose box and its result. The 27
   requests sit on a ring, each department's requests together, "Unrelated" at the top; the
   order around the ring comes from the base model (mmBERT-small before fine-tuning): its
   mean-pooled representation of the validation messages, averaged per class, placed by
   classical MDS of the cosine distances. The fine-tuned model is no use for a layout: it
   pushes all 28 classes about equally far apart (cosine 0.34 to 0.49 between class centroids,
   same department or not), while the base model keeps meaning (0.47 within a department, 0.12
   across). The dot for the visitor's message sits at the mean of the positions weighted by the
   fine-tuned model's probabilities: on the ring when it is sure, inside it when it hesitates.
   "Words that decided it" leaves each word out in turn (one batch, after a 600 ms typing
   pause) and tints a word by the probability of the top class lost without it; 20 words take
   about 300 ms on desktop WASM and 30 ms on WebGPU. Skipped in low-memory mode.

## Limitations

- Bitext requests are templated and short; the model learns message structure from the
  wrapping templates, and the hand-written messages are the only measurement on human text.
- Nine of the ten test locales are machine translations. Translation errors count against the
  model, real customers write differently from a translation of an English template, and two
  English requests can translate to one sentence, so a translated test row can equal a
  training row: after normalisation 13.5% of the test rows do (1% in English, 9 to 21% in the
  translated locales). The hand-written messages share no row with the training data.
- 27 request types from one e-commerce taxonomy. Product questions, warranty claims or B2B
  topics have no class and land on the nearest one or on `out_of_scope`.
- A message asking two things gets one label.
- Pruned vocabulary: the browser model only knows tokens that occur in the request and
  out-of-scope splits; other words reach it as known pieces or as UNK. That includes words that
  occur only in the hand-written training messages.
- The LLM baseline is zero-shot by design. Few-shot prompts with label glosses would score
  higher at more tokens per request.
- Differences of a point are noise; the seed spread is three points on the hand-written set.

## Licence

Apache-2.0. mmBERT: Apache-2.0. Bitext customer support: CDLA-Sharing-1.0. MADLAD-400:
Apache-2.0. FLORES-200: CC BY-SA 4.0. Tatoeba: CC BY 2.0.
