import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { OUT_OF_SCOPE } from "./config.js";
import {
  departmentOf,
  describeDepartment,
  describeLabel,
  formatScore,
  importances,
  isUnsure,
  modelInput,
  normaliseText,
  splitWords,
  toneOf,
  topWords,
  withoutWord,
} from "./text.js";

const CASES = JSON.parse(readFileSync(new URL("../tests/normalise_cases.json", import.meta.url), "utf8"));

test("normaliseText prepares text exactly as training did (cases shared with the Python tests)", () => {
  assert.ok(CASES.length > 5);
  for (const { text, normalised } of CASES) assert.equal(normaliseText(text), normalised, JSON.stringify(text));
});

test("the model input is normalised and cut at maxChars", () => {
  assert.equal(modelInput("  Hello \n world!  ", 100), "hello world");
  assert.equal(modelInput("abcdef", 3), "abc");
});

test("labels and departments read in plain words; unknown labels fall back to their name", () => {
  assert.equal(describeLabel("track_order"), "Where is my order");
  assert.equal(describeDepartment("track_order"), "Orders");
  assert.equal(describeLabel("new_thing"), "new thing");
  assert.equal(departmentOf("new_thing"), "");
});

test("out_of_scope has no department", () => {
  assert.equal(departmentOf(OUT_OF_SCOPE), "");
  assert.equal(describeDepartment(OUT_OF_SCOPE), "");
});

test("scores are whole percent", () => {
  assert.equal(formatScore(0.999), "100%");
  assert.equal(formatScore(0.4249), "42%");
  assert.equal(formatScore(0), "0%");
});

test("the tone comes from the probability of a complaint or of praise", () => {
  const scores = (top, rest) => [{ label: top, score: 0.6 }, ...rest];
  assert.equal(toneOf(scores("complaint", [])), "negative");
  assert.equal(toneOf(scores("review", [])), "positive");
  assert.equal(toneOf(scores("track_order", [{ label: "complaint", score: 0.25 }])), "negative");
  assert.equal(toneOf(scores("track_order", [{ label: "review", score: 0.3 }])), "positive");
  assert.equal(toneOf(scores("track_order", [{ label: "complaint", score: 0.1 }])), null, "under the threshold");
  const tie = [
    { label: "complaint", score: 0.3 },
    { label: "review", score: 0.3 },
  ];
  assert.equal(toneOf(scores("track_order", tie)), null, "neither side wins");
  assert.equal(toneOf([]), null);
});

test("a request under minScore is unsure; out_of_scope never is", () => {
  assert.equal(isUnsure([{ label: "check_cancellation_fee", score: 0.39 }]), true);
  assert.equal(isUnsure([{ label: "track_order", score: 0.9 }]), false);
  assert.equal(isUnsure([{ label: OUT_OF_SCOPE, score: 0.39 }]), false);
  assert.equal(isUnsure([{ label: "track_order", score: 0.45 }], 0.4), false);
  assert.equal(isUnsure([]), false);
});

test("words split and join back to the same text; one word can be left out", () => {
  for (const text of ["hi", "where is  my order 48213?", " leading and trailing ", "zwei\tPaar\nSchuhe"]) {
    assert.equal(
      splitWords(text)
        .map((p) => p.text)
        .join(""),
      text,
    );
  }
  const pieces = splitWords("please cancel  order 77102");
  assert.deepEqual(
    pieces.filter((p) => p.word).map((p) => p.text),
    ["please", "cancel", "order", "77102"],
  );
  assert.equal(withoutWord(pieces, 1), "please order 77102");
  assert.equal(withoutWord(pieces, 3), "please cancel order");
});

test("a word's weight is the probability lost without it, scaled to the largest loss", () => {
  assert.deepEqual(importances(0.9, [0.3, 0.9, 0.95, 0.6]), [1, 0, 0, 0.5]);
});

test("when no word matters much, the floor keeps every weight low", () => {
  assert.deepEqual(
    importances(0.5, [0.48, 0.5], 0.1).map((v) => +v.toFixed(2)),
    [0.2, 0],
  );
});

test("the top words are the heaviest, each once whatever its case, weightless ones never", () => {
  assert.deepEqual(topWords(["Refund", "my", "refund", "now"], [0.5, 0, 1, 0.2], 2), ["refund", "now"]);
  assert.deepEqual(topWords(["a", "b"], [0, 0]), []);
  assert.deepEqual(topWords(["a", "b"], [1, 1], 0), []);
});
