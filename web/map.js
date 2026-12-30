/* The request-type map: the classes of map.json on a ring, the message as a dot among them. */

import { describeDepartment, describeLabel, formatScore } from "./text.js";

const SVG = "http://www.w3.org/2000/svg";
const NARROW_PX = 520; // below this width the map is taller than wide, with smaller names
const MOVE_MS = 350; // the dot's glide to a new place
const MIN_NODE_SCORE = 0.02; // classes below this keep their resting size
const MIN_LINK_SCORE = 0.1; // classes below this get no line to the dot

/**
 * @typedef {import("./text.js").Score} Score
 * @typedef {{ x: number, y: number }} Point
 * @typedef {{ label: string, department?: string, x: number, y: number }} MapClass
 */

/**
 * The message's place on the map: the probability-weighted mean of the class positions.
 * Classes without a position are left out and the rest renormalised.
 * @param {Score[]} scores
 * @param {Record<string, Point>} positions
 * @returns {Point | null} null when no class has a position
 */
export function weightedPosition(scores, positions) {
  let x = 0;
  let y = 0;
  let total = 0;
  for (const { label, score } of scores) {
    const p = positions[label];
    if (!p) continue;
    x += score * p.x;
    y += score * p.y;
    total += score;
  }
  return total > 0 ? { x: x / total, y: y / total } : null;
}

/**
 * map.json's unit circle (x right, y up) onto an ellipse centred in a `w` x `h` box, `padX`
 * and `padY` left free around it for the department names.
 * @param {MapClass[]} classes
 * @param {number} w
 * @param {number} h
 * @param {number} padX
 * @param {number} padY
 * @returns {Record<string, Point>} pixel positions by label, y down
 */
export function fitPositions(classes, w, h, padX, padY) {
  const rx = Math.max(40, w / 2 - padX);
  const ry = Math.max(40, h / 2 - padY);
  return Object.fromEntries(classes.map((c) => [c.label, { x: w / 2 + c.x * rx, y: h / 2 - c.y * ry }]));
}

/**
 * @param {string} tag
 * @param {Record<string, string | number>} [attrs]
 * @returns {SVGElement}
 */
function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/**
 * The map as an SVG drawn at its on-screen size, so text stays readable on a phone.
 * `setData(classes)` takes map.json's classes; `show(scores, count)` moves the dot and links it
 * to the `count` most likely classes, `show(null)` hides it.
 * @returns {{ element: SVGElement, setData: (classes: MapClass[]) => void,
 *   show: (scores: Score[] | null, count?: number) => void }}
 */
export function createMap() {
  const svg = svgEl("svg", {
    class: "tmap-svg",
    role: "img",
    "aria-label": "Map of the 27 request types and Unrelated; similar requests sit close.",
  });
  const still = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const links = svgEl("g", { class: "tmap-links" });
  const dots = svgEl("g", { class: "tmap-nodes" });
  const names = svgEl("g", { class: "tmap-deps" });
  const tags = svgEl("g", { class: "tmap-tags" });
  const you = svgEl("circle", { class: "tmap-you", r: "7", visibility: "hidden" });
  const tag = /** @type {SVGTextElement} */ (svgEl("text", { class: "tmap-tag" })); // the best request, next to the dot
  tags.append(tag);
  svg.append(names, links, dots, you, tags);
  let classes = [];
  /** @type {Record<string, Point>} label -> position in px */
  let pos = {};
  let nodes = {};
  let last = null; // [scores, count] of the last show()
  let size = [0, 0];
  let at = null;
  let frame = 0;

  function layout() {
    const w = Math.round(svg.clientWidth) || 640;
    const narrow = w < NARROW_PX;
    const h = Math.round(narrow ? w * 1.1 : Math.min(440, w * 0.6));
    if (!classes.length || (w === size[0] && h === size[1])) return;
    size = [w, h];
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("height", String(h));
    const [padX, padY] = narrow ? [62, 30] : [120, 34];
    const gap = narrow ? 12 : 20; // from the ring to a department name
    pos = fitPositions(classes, w, h, padX, padY);
    nodes = {};
    dots.replaceChildren(
      ...classes.map((c) => {
        const node = svgEl("circle", {
          cx: pos[c.label].x.toFixed(1),
          cy: pos[c.label].y.toFixed(1),
          r: "4",
          class: "tmap-node",
        });
        const title = svgEl("title");
        title.textContent = `${describeDepartment(c.label) || "Unrelated"} · ${describeLabel(c.label)}`;
        node.append(title);
        nodes[c.label] = node;
        return node;
      }),
    );
    // department names outside the ring, at the middle of their requests
    const groups = {};
    for (const c of classes) (groups[describeDepartment(c.label) || "Unrelated"] ??= []).push(c);
    names.replaceChildren(
      ...Object.entries(groups).map(([name, cs]) => {
        const ux = cs.reduce((a, c) => a + c.x, 0) / cs.length;
        const uy = cs.reduce((a, c) => a + c.y, 0) / cs.length;
        const n = Math.hypot(ux, uy) || 1;
        const [dx, dy] = [ux / n, uy / n];
        const edge = fitPositions([{ label: "", x: dx, y: dy }], w, h, padX, padY)[""];
        const text = svgEl("text", {
          x: (edge.x + dx * gap).toFixed(1),
          y: (edge.y - dy * gap + 4).toFixed(1),
          class: "tmap-dep",
          "text-anchor": dx > 0.25 ? "start" : dx < -0.25 ? "end" : "middle",
        });
        if (narrow) text.style.fontSize = "9px";
        text.textContent = name;
        return text;
      }),
    );
    // names kept inside the box, and those that would overlap moved toward the middle
    /** @type {DOMRect[]} */
    const placed = [];
    for (const text of /** @type {SVGTextElement[]} */ (Array.from(names.children))) {
      const box = text.getBBox();
      const shift = Math.max(0, 2 - box.x) - Math.max(0, box.x + box.width - (w - 2));
      if (shift) text.setAttribute("x", (Number(text.getAttribute("x")) + shift).toFixed(1));
      for (let tries = 0; tries < 6; tries++) {
        const b = text.getBBox();
        if (
          !placed.some(
            (o) => b.x < o.x + o.width && o.x < b.x + b.width && b.y < o.y + o.height && o.y < b.y + b.height,
          )
        )
          break;
        const y = Number(text.getAttribute("y"));
        text.setAttribute("y", (y + (y > h / 2 ? -14 : 14)).toFixed(1));
      }
      placed.push(text.getBBox());
    }
    at = null;
    if (last) show(...last);
  }

  function setData(data) {
    classes = data;
    size = [0, 0];
    layout();
  }

  /** Dot, the lines to the requests it leans to, and its name, which sits on the inner side
   * of the dot so the department names around the ring stay clear. */
  function place(p) {
    at = p;
    you.setAttribute("cx", p.x.toFixed(1));
    you.setAttribute("cy", p.y.toFixed(1));
    for (const line of Array.from(links.children)) {
      line.setAttribute("x1", p.x.toFixed(1));
      line.setAttribute("y1", p.y.toFixed(1));
    }
    const [cx, cy] = [size[0] / 2, size[1] / 2];
    const n = Math.hypot(cx - p.x, cy - p.y);
    const [ux, uy] = n > 1 ? [(cx - p.x) / n, (cy - p.y) / n] : [0, 1];
    tag.setAttribute("x", (p.x + ux * 16).toFixed(1));
    tag.setAttribute("y", (p.y + uy * 16 + 4).toFixed(1));
    tag.setAttribute("text-anchor", ux > 0.35 ? "start" : ux < -0.35 ? "end" : "middle");
    if (!tag.textContent) return;
    const b = tag.getBBox(); // kept inside the box on a narrow screen
    const shift = Math.max(0, 4 - b.x) - Math.max(0, b.x + b.width - (size[0] - 4));
    if (shift) tag.setAttribute("x", (Number(tag.getAttribute("x")) + shift).toFixed(1));
  }

  function moveTo(target) {
    cancelAnimationFrame(frame);
    if (!at || still) {
      place(target);
      return;
    }
    const from = at;
    const t0 = performance.now();
    const step = (now) => {
      const k = Math.min(1, (now - t0) / MOVE_MS);
      const e = 1 - (1 - k) ** 3;
      place({ x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e });
      if (k < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }

  function show(scores, count = 3) {
    last = scores ? [scores, count] : null;
    for (const node of Object.values(nodes)) {
      node.setAttribute("r", "4");
      node.style.removeProperty("--p");
    }
    links.replaceChildren();
    tag.textContent = "";
    const target = scores && weightedPosition(scores, pos);
    if (!target) {
      you.setAttribute("visibility", "hidden");
      at = null;
      cancelAnimationFrame(frame);
      return;
    }
    for (const { label, score } of scores) {
      if (!nodes[label] || score < MIN_NODE_SCORE) continue;
      nodes[label].setAttribute("r", (4 + 10 * score).toFixed(1));
      nodes[label].style.setProperty("--p", score.toFixed(2));
    }
    const linked = scores.filter((s) => s.score >= MIN_LINK_SCORE && pos[s.label]).slice(0, count);
    for (const { label, score } of linked) {
      const p = pos[label];
      links.append(svgEl("line", { x2: p.x.toFixed(1), y2: p.y.toFixed(1), style: `--p:${score.toFixed(2)}` }));
    }
    tag.textContent = `${describeLabel(scores[0].label)} ${formatScore(scores[0].score)}`;
    you.setAttribute("visibility", "visible");
    moveTo(target);
  }

  if (typeof ResizeObserver === "function") new ResizeObserver(layout).observe(svg);
  return { element: svg, setData, show };
}
