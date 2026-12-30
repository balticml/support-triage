/* Pure functions on the text in and the words out: normalisation as in training, the names
 * shown for a score list, and the weight of each word in the answer. */

import { DEFAULTS, DEPARTMENTS, DEPARTMENT_NAMES, LABELS, OUT_OF_SCOPE } from "./config.js";

/**
 * One class and its probability; the classifier returns every class, best first.
 * @typedef {{ label: string, score: number }} Score
 * @typedef {{ text: string, word: boolean }} Piece
 */

/**
 * Lower-case, no punctuation except apostrophes, single spaces: the model saw nothing else.
 * The same as `normalise_text` in src/support_triage/text.py; tests/normalise_cases.json
 * holds the cases both must agree on.
 * @param {string} text
 * @returns {string}
 */
export function normaliseText(text) {
  return text
    .toLowerCase()
    .replace(/[^\P{P}']/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * What the model is given for `text`: normalised, at most `maxChars` characters.
 * @param {string} text
 * @param {number} maxChars
 * @returns {string}
 */
export function modelInput(text, maxChars) {
  const t = normaliseText(text);
  return t.length > maxChars ? t.slice(0, maxChars) : t;
}

/**
 * @param {string} label
 * @returns {string} the request in plain words
 */
export function describeLabel(label) {
  return LABELS[label] ?? label.replaceAll("_", " ");
}

/**
 * @param {string} label
 * @returns {string} the department code, "" for out_of_scope and unknown labels
 */
export function departmentOf(label) {
  return label === OUT_OF_SCOPE ? "" : (DEPARTMENTS[label] ?? "");
}

/**
 * @param {string} label
 * @returns {string} the department in plain words, "" when there is none
 */
export function describeDepartment(label) {
  const dep = departmentOf(label);
  return dep ? (DEPARTMENT_NAMES[dep] ?? dep) : "";
}

/**
 * @param {number} p a probability
 * @returns {string} whole percent
 */
export function formatScore(p) {
  return `${Math.round(p * 100)}%`;
}

/**
 * True when the best class is a request the model is not confident about.
 * @param {Score[]} scores best first
 * @param {number} [minScore]
 * @returns {boolean}
 */
export function isUnsure(scores, minScore = DEFAULTS.minScore) {
  const top = scores[0];
  return Boolean(top) && top.label !== OUT_OF_SCOPE && top.score < minScore;
}

/**
 * The tone of a message, read off the probability of a complaint or of praise.
 * @param {Score[]} scores every class, best first
 * @param {number} [threshold]
 * @returns {"negative" | "positive" | null}
 */
export function toneOf(scores, threshold = DEFAULTS.toneThreshold) {
  const p = Object.fromEntries(scores.map((s) => [s.label, s.score]));
  const neg = p.complaint ?? 0;
  const pos = p.review ?? 0;
  const top = scores[0]?.label;
  if (top === "complaint" || (neg >= threshold && neg > pos)) return "negative";
  if (top === "review" || (pos >= threshold && pos > neg)) return "positive";
  return null;
}

/**
 * Words and the whitespace between them, so that joining the pieces gives the text back.
 * @param {string} text
 * @returns {Piece[]}
 */
export function splitWords(text) {
  return text
    .split(/(\s+)/)
    .filter((s) => s !== "")
    .map((s) => ({ text: s, word: !/^\s+$/.test(s) }));
}

/**
 * The text with the `n`-th word left out, whitespace collapsed.
 * @param {Piece[]} pieces from splitWords
 * @param {number} n
 * @returns {string}
 */
export function withoutWord(pieces, n) {
  let i = -1;
  return pieces
    .filter((p) => !p.word || ++i !== n)
    .map((p) => p.text)
    .join("")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * How much each word holds up the top class, 0..1: the probability lost without it, divided
 * by the largest loss, or by `floor` when that is larger, so that no word looks decisive when
 * none is.
 * @param {number} base the top class's probability with every word
 * @param {number[]} without its probability with each word left out
 * @param {number} [floor]
 * @returns {number[]}
 */
export function importances(base, without, floor = DEFAULTS.explainFloor) {
  const drops = without.map((p) => Math.max(0, base - p));
  const scale = Math.max(floor, ...drops);
  return drops.map((d) => d / scale);
}

/**
 * The `n` words with the highest weight, strongest first, each word once whatever its case.
 * @param {string[]} words
 * @param {number[]} weights one per word
 * @param {number} [n]
 * @returns {string[]}
 */
export function topWords(words, weights, n = 3) {
  const ranked = words
    .map((word, i) => ({ word, weight: weights[i] }))
    .filter((w) => w.weight > 0)
    .sort((a, b) => b.weight - a.weight);
  const seen = new Set();
  const out = [];
  for (const { word } of ranked) {
    if (out.length >= n) break;
    const key = word.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(word);
  }
  return out;
}
