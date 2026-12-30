/*
 * Customer-support triage in the browser. Widget v1.11.2.
 * Vanilla ES modules, no build step; transformers.js is imported at runtime from a pinned URL.
 *
 *   import { createTriageWidget } from "./triage-widget.js";
 *   createTriageWidget(document.querySelector("#demo"));
 *
 * First an inbox of sample messages that one button sorts; then the visitor writes a message
 * and sees the department, the request, the tone and the words that decided it; last, a map of
 * the request types with a dot for the message. Everything runs on the visitor's device;
 * nothing the visitor types leaves the page. Support switches in the page URL: see readUrlOptions.
 *
 * Modules, all in this folder: config.js (labels, options, URL switches), text.js (pure
 * helpers), model.js (device detection, model choice and loading), map.js (the map),
 * debug.js (the ?debug log) and this file (the DOM widget). map.json holds the map's layout,
 * triage-widget.css the styles.
 */

import { DEFAULTS, OUT_OF_SCOPE, TONE_LABELS, readUrlOptions } from "./config.js";
import { logIdleSeconds, startDebugLog } from "./debug.js";
import { createMap } from "./map.js";
import { isModelFileProgress, loadClassifier } from "./model.js";
import {
  describeDepartment,
  describeLabel,
  formatScore,
  importances,
  isUnsure,
  modelInput,
  splitWords,
  toneOf,
  topWords,
  withoutWord,
} from "./text.js";

/**
 * @typedef {import("./config.js").TriageOptions} TriageOptions
 * @typedef {import("./text.js").Score} Score
 * @typedef {(input: string | string[], options: { top_k: null }) => Promise<any>} Classifier
 */

const TINT_MIN = 0.05; // word weights below this stay untinted
const WHY_MIN = 0.2; // the strongest word weight below this: "Words that decided it" stays hidden

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {Record<string, string>} [attrs] `text` sets the text, `hidden` hides the element
 * @param {Node[]} [children]
 * @returns {HTMLElementTagNameMap[K]}
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = v;
    else if (k === "hidden") node.hidden = true;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

/** @param {number[]} values */
const sum = (values) => values.reduce((a, b) => a + b, 0);
/** @param {unknown} err */
const logError = (err) => console.error("[triage-widget]", err);

/**
 * Department + request + confidence (+ tone) from a full score list; `.tag.oos` for
 * non-requests, `.tag.unsure` when the best score is under `minScore`.
 * @param {Score[]} scores
 * @param {TriageOptions} opts
 * @returns {HTMLElement}
 */
function renderTag(scores, opts) {
  const top = scores[0];
  const oos = top.label === OUT_OF_SCOPE;
  const unsure = isUnsure(scores, opts.minScore);
  const tone = oos || unsure ? null : toneOf(scores, opts.toneThreshold);
  const cls = oos ? "tag oos" : unsure ? "tag unsure" : "tag";
  const dep = oos ? "—" : unsure ? "?" : describeDepartment(top.label);
  const req = unsure ? `Not sure, maybe: ${describeLabel(top.label)}` : describeLabel(top.label);
  return el("span", { class: cls, title: top.label }, [
    el("span", { class: "dep", text: dep }),
    el("span", { class: "req", text: req }),
    el("span", { class: "v", text: formatScore(top.score) }),
    ...(tone ? [el("span", { class: `tone ${tone}`, text: TONE_LABELS[tone] })] : []),
  ]);
}

/**
 * Build the widget into `root`, replacing its content. The model loads on the first focus of
 * the compose box or the first click on "Sort the inbox".
 * @param {HTMLElement} root
 * @param {Partial<TriageOptions>} [options] see DEFAULTS in config.js
 * @returns {{ element: HTMLElement, compose: HTMLTextAreaElement,
 *   sortInbox: () => Promise<void>, classify: (text: string) => Promise<Score[] | null>,
 *   state: object }}
 */
export function createTriageWidget(root, options = {}) {
  const base = { ...DEFAULTS, ...options };
  const fromUrl = base.urlOptions && typeof location !== "undefined" ? readUrlOptions(location.search) : {};
  const opts = { ...base, ...fromUrl };
  const id = `triage-${Math.random().toString(36).slice(2, 8)}`;

  const rows = opts.messages.map(({ from, text }) =>
    el("li", { class: "msg" }, [
      el("span", { class: "from", text: from }),
      el("span", { class: "text", text }),
      el("span", { class: "slot" }),
    ]),
  );
  const inbox = el("ol", { class: "inbox", "aria-label": "Inbox" }, rows);
  const sortButton = el("button", { type: "button", class: "sort", text: "Sort the inbox" });
  const status = el("p", { class: "notice", id: `${id}-status`, "aria-live": "polite" });
  const sortedNote = el("p", { class: "notice", "aria-live": "polite" });
  const unread = el("span", { class: "eyebrow", text: `Inbox · ${rows.length} unread` });

  const compose = el("textarea", {
    id,
    rows: "3",
    autocomplete: "off",
    spellcheck: "false",
    maxlength: String(opts.maxChars),
    placeholder: opts.composePlaceholder,
    "aria-describedby": `${id}-status`,
  });
  const result = el("div", { class: "result", role: "status" });
  const whyText = el("p", { class: "why-text" });
  const whyHint = el("span", { class: "sr-only" });
  const why = el("div", { class: "why", hidden: "" }, [
    el("span", { class: "eyebrow", text: "Words that decided it" }),
    whyText,
    whyHint,
  ]);
  const map = createMap();
  const mapBlock = el("figure", { class: "tmap", hidden: "" }, [
    map.element,
    el("figcaption", {
      class: "notice",
      text: "Each dot is a type of request. Your message is pulled toward the ones the model thinks fit.",
    }),
  ]);

  const extraLightNote = el("p", { class: "notice extra-light-note", hidden: "", text: opts.extraLightNote });
  const debugBox = el("pre", { class: "debug-log", hidden: "" });
  root.replaceChildren(
    debugBox,
    extraLightNote,
    el("div", { class: "inbox-head" }, [unread, sortButton]),
    inbox,
    sortedNote,
    status,
    el("label", { for: id, class: "eyebrow", text: "New message" }),
    compose,
    result,
    why,
    mapBlock,
  );
  const log = opts.debug ? startDebugLog(debugBox, fromUrl) : () => {};

  const state = { classifier: null, device: null, sizes: {}, loading: null, low: false };
  let timer = null;
  let explainTimer = null;
  let latestRun = 0;
  fetch(new URL(opts.mapUrl, import.meta.url))
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`map.json: ${r.status}`))))
    .then((data) => {
      mapBlock.hidden = false; // first, so the map can measure itself
      map.setData(data.classes);
    })
    .catch((err) => console.warn("[triage-widget] no map", err));

  const setStatus = (text) => {
    status.textContent = text;
  };
  const deviceName = () => (state.device === "webgpu" ? "WebGPU" : "WASM");

  /**
   * One load for everyone: concurrent callers await the same promise.
   * @returns {Promise<Classifier | null>} null when the model could not be loaded
   */
  function ensureModel() {
    if (state.classifier) return Promise.resolve(state.classifier);
    if (!state.loading) {
      setStatus("Loading model…");
      const bytes = {}; // file -> [loaded, total]
      const onProgress = (p) => {
        if (!isModelFileProgress(p) || !p.total) return;
        bytes[p.file] = [p.loaded || 0, p.total];
        const done = sum(Object.values(bytes).map(([l]) => l)) / 1e6;
        const total = sum(Object.values(bytes).map(([, t]) => t)) / 1e6;
        setStatus(
          `Downloading the model, first time only: ${done.toFixed(0)} of ${total.toFixed(0)} MB. It stays in your browser.`,
        );
      };
      state.loading = loadClassifier(opts, onProgress, log)
        .then(({ classifier, device, sizes, low, model }) => {
          Object.assign(state, { classifier, device, sizes, low, model });
          extraLightNote.hidden = !model.extraLight;
          setStatus("Ready.");
          if (opts.debug) logIdleSeconds(log);
          return classifier;
        })
        .catch((err) => {
          log(`load failed: ${err.message}`);
          logError(err);
          setStatus("The model could not be loaded. Check your connection and try again.");
          return null;
        })
        .finally(() => {
          state.loading = null;
        });
    }
    return state.loading;
  }

  // top_k null: every class, so the tone can be read off the full distribution
  const classify = async (text) => {
    const classifier = await ensureModel();
    return classifier ? classifier(modelInput(text, opts.maxChars), { top_k: null }) : null;
  };

  async function sortInbox() {
    sortButton.disabled = true;
    const classifier = await ensureModel();
    if (!classifier) {
      sortButton.disabled = false;
      return;
    }
    sortedNote.textContent = "Sorting…";
    log("warm-up");
    await classify(opts.messages[0].text); // warm-up: the first call compiles kernels
    let total = 0;
    for (const [i, row] of rows.entries()) {
      const t0 = performance.now();
      const out = await classify(opts.messages[i].text);
      const ms = performance.now() - t0;
      total += ms;
      log(`sorted message ${i + 1} in ${ms.toFixed(0)} ms`);
      row.querySelector(".slot").replaceChildren(renderTag(out, opts));
      row.classList.add("done");
      const left = rows.length - i - 1;
      unread.textContent = left ? `Inbox · ${left} unread` : `Inbox · ${rows.length} sorted`;
      if (opts.staggerMs) await new Promise((r) => setTimeout(r, opts.staggerMs));
    }
    sortButton.textContent = "Sorted";
    const download = sum(Object.values(state.sizes));
    const size = download ? `, ${(download / 1e6).toFixed(0)} MB download` : "";
    sortedNote.textContent = `${rows.length} messages sorted in ${total.toFixed(0)} ms on your device (${deviceName()}${size}). Nothing left this page.`;
  }

  async function runCompose() {
    const text = modelInput(compose.value, opts.maxChars);
    if (!text) {
      result.replaceChildren();
      why.hidden = true;
      map.show(null);
      return;
    }
    const classifier = await ensureModel();
    if (!classifier || text !== modelInput(compose.value, opts.maxChars)) return; // stale by now
    const stamp = ++latestRun;
    const t0 = performance.now();
    const out = await classifier(text, { top_k: null });
    if (stamp !== latestRun) return; // a newer keystroke superseded this run
    const ms = performance.now() - t0;
    log(`classified ${text.length} characters in ${ms.toFixed(0)} ms`);
    const others = out.slice(1, opts.topK).map((o) => `${describeLabel(o.label)} ${formatScore(o.score)}`);
    result.replaceChildren(
      renderTag(out, opts),
      el("span", { class: "alts", text: others.length ? `also considered: ${others.join(" · ")}` : "" }),
    );
    map.show(out, opts.mapLinks);
    setStatus(`${ms.toFixed(0)} ms on your device (${deviceName()}). Nothing left this page.`);
    clearTimeout(explainTimer);
    if (!state.low) {
      explainTimer = setTimeout(() => explain(stamp, compose.value, out).catch(logError), opts.explainMs);
    }
  }

  /**
   * Leave each word out in turn, one batch, and tint the words by the probability they carry.
   * @param {number} stamp the run that asked; a newer keystroke makes the answer stale
   * @param {string} raw the text as typed
   * @param {Score[]} out its scores
   */
  async function explain(stamp, raw, out) {
    const pieces = splitWords(raw.trim());
    const words = pieces.filter((p) => p.word);
    if (words.length < 2 || words.length > opts.explainWords) {
      why.hidden = true;
      return;
    }
    const top = out[0];
    const variants = words.map((_, i) => modelInput(withoutWord(pieces, i), opts.maxChars));
    const batch = await state.classifier(variants, { top_k: null });
    if (stamp !== latestRun) return;
    const left = batch.map((scores) => scores.find((s) => s.label === top.label)?.score ?? 0);
    const weights = importances(top.score, left, opts.explainFloor);
    let i = -1;
    whyText.replaceChildren(
      ...pieces.map((p) => {
        if (!p.word) return document.createTextNode(p.text);
        const w = weights[++i];
        const span = el("span", { class: "w", text: p.text });
        if (w > TINT_MIN) span.style.setProperty("--w", w.toFixed(2));
        return span;
      }),
    );
    why.hidden = Math.max(...weights) < WHY_MIN;
    whyHint.textContent = `Words that weighed most: ${topWords(
      words.map((w) => w.text),
      weights,
    ).join(", ")}.`;
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => runCompose().catch(logError), opts.debounceMs);
  }

  sortButton.addEventListener("click", () => sortInbox().catch(logError));
  compose.addEventListener("input", schedule);
  compose.addEventListener("focus", () => {
    ensureModel().then((classifier) => {
      if (classifier && !compose.value) setStatus("Ready.");
    });
  });

  return {
    element: root,
    compose,
    sortInbox,
    classify,
    state,
  };
}
