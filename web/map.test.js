import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { DEPARTMENTS, OUT_OF_SCOPE } from "./config.js";
import { fitPositions, weightedPosition } from "./map.js";

test("the message sits at the probability-weighted mean of the class positions", () => {
  const pos = { a: { x: 0, y: 0 }, b: { x: 10, y: 20 } };
  assert.deepEqual(weightedPosition([{ label: "a", score: 1 }], pos), { x: 0, y: 0 });
  assert.deepEqual(
    weightedPosition(
      [
        { label: "a", score: 0.5 },
        { label: "b", score: 0.5 },
      ],
      pos,
    ),
    { x: 5, y: 10 },
  );
});

test("classes missing from the map are left out and the rest renormalised", () => {
  const pos = { b: { x: 10, y: 20 } };
  assert.deepEqual(
    weightedPosition(
      [
        { label: "b", score: 0.25 },
        { label: "zzz", score: 0.75 },
      ],
      pos,
    ),
    { x: 10, y: 20 },
  );
  assert.equal(weightedPosition([{ label: "zzz", score: 1 }], pos), null);
  assert.equal(weightedPosition([], pos), null);
});

test("the unit circle fills the box minus the padding, y pointing down", () => {
  const classes = [
    { label: "top", x: 0, y: 1 },
    { label: "right", x: 1, y: 0 },
  ];
  const pos = fitPositions(classes, 600, 400, 100, 50);
  assert.deepEqual(pos.top, { x: 300, y: 50 });
  assert.deepEqual(pos.right, { x: 500, y: 200 });
});

test("a box too small for the padding still leaves a ring of 40 px", () => {
  const pos = fitPositions([{ label: "right", x: 1, y: 0 }], 100, 100, 80, 80);
  assert.deepEqual(pos.right, { x: 90, y: 50 });
});

test("map.json places every class the widget knows on the unit circle, Unrelated at the top", () => {
  const map = JSON.parse(readFileSync(new URL("./map.json", import.meta.url), "utf8"));
  const labels = map.classes.map((c) => c.label).sort();
  assert.deepEqual(labels, [...Object.keys(DEPARTMENTS), OUT_OF_SCOPE].sort());
  for (const c of map.classes) assert.ok(Math.abs(Math.hypot(c.x, c.y) - 1) < 1e-3, c.label);
  assert.deepEqual(
    map.classes.find((c) => c.label === OUT_OF_SCOPE),
    { label: OUT_OF_SCOPE, department: "", x: 0, y: 1 },
  );
});
