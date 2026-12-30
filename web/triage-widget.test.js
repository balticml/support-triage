import assert from "node:assert/strict";
import { test } from "node:test";

test("the entry module exports the widget and nothing else", async () => {
  const entry = await import("./triage-widget.js");
  assert.deepEqual(Object.keys(entry), ["createTriageWidget"]);
});
