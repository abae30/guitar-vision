"use strict";
// Draws tab as rows down the page. Used while playing and for saved recordings.
//
//   const tab = new Score(element, {live: true});
//   tab.set({columns: [...]})            without a beat: spaced by time
//   tab.set({tempo: 90, bars: [...]})    in bars, with stems and rests
//   tab.cursor(12.5)                     put the line at this moment
//
// See score.py for what columns and bars hold. Every column is given the room its numbers and
// signs need, so nothing is ever drawn over anything else; a full row continues on the next.
// Live rows are never stretched to the edge, so what is written stays where it is. Live bars
// all have one width and are drawn before they are played, so the line can run ahead evenly.
{
const GAP = 15, STAFF = 5 * GAP, LEFT = 26, RIGHT = 10;
const CHORD = 20, BEND = 34, HEAD = 18, STEMS = 46, FOOT = 18;  // heights above and below the lines
const NUMBER = "700 14px Arial, Helvetica, sans-serif", NAME = "600 14px Arial, Helvetica, sans-serif";
const LENGTHS = {1: 27, 2: 34, 3: 40, 4: 48, 6: 58, 8: 68, 12: 84, 16: 100};  // usual width by sixteenths
const AMOUNT = {1: "\u00bd", 2: "full", 3: "1\u00bd"};
const STRINGS = ["E", "A", "D", "G", "B", "E"];

const pen = document.createElement("canvas").getContext("2d"), widths = new Map();
function wide(text, font) {
  const key = font + text;
  if (!widths.has(key)) { pen.font = font; widths.set(key, pen.measureText(text).width); }
  return widths.get(key);
}
const label = n => (n.how === "n" ? "\u25c7" : "") + n.fret;  // a harmonic has a diamond, as in printed tab
const r = v => Math.round(v * 10) / 10;
const line = (x1, y1, x2, y2, kind) => `<path class="${kind}" d="M${r(x1)} ${r(y1)}L${r(x2)} ${r(y2)}"/>`;
const words = (x, y, text, kind, more = "") => `<text class="${kind}" x="${r(x)}" y="${r(y)}"${more}>${text}</text>`;

/** One column or rest with the room it needs. */
function cell(c, width) {
  const notes = c.notes || [], shown = c.tied ? [] : notes;
  const size = Math.max(0, ...shown.map(n => wide(label(n), NUMBER)));
  const runUp = shown.some(n => n.how === "s" && n.from === undefined) ? 15 : 0;
  const bend = Math.max(0, ...shown.map(n => n.how?.[0] === "b" ? 34 : n.how?.[0] === "r" ? 62 : 0));
  const lead = 5 + runUp + (size || 10) / 2;
  const least = Math.max(lead + size / 2 + bend + 9, c.chord ? lead - size / 2 + wide(c.chord, NAME) + 10 : 0);
  return {c, notes, size, lead, least, need: least, width: Math.max(width, least)};
}

/** Leave room for the line between two joined notes. */
function joinRoom(cells) {
  const last = [];
  cells.forEach((cell, i) => {
    if (cell.c.rest) return;
    for (const n of cell.notes) {
      if (n.from !== undefined && last[n.string] === i - 1) {
        const before = cells[i - 1];
        before.least = Math.max(before.least, before.lead + before.size / 2 + 30);
        before.width = Math.max(before.width, before.least);
      }
      last[n.string] = i;
    }
  });
}

function measure(data) {
  if (data.columns) {
    const cells = data.columns.map((c, i, all) => cell(c, 20 + 64 * Math.min((all[i + 1]?.time ?? c.time + 0.5) - c.time, 1.6)));
    joinRoom(cells);
    return cells.map(one => [one]);
  }
  const bars = data.bars.map((bar, number) => bar.map((c, i) =>
    Object.assign(cell(c, LENGTHS[c.length]), {opens: i === 0 ? number + 1 : 0, closes: i === bar.length - 1 && c.step + c.length === 16})));
  joinRoom(bars.flat());
  return bars;
}

const BAR = 15;  // extra room after a bar line
const sizeOf = cells => cells.reduce((sum, c) => sum + c.width + (c.opens ? BAR : 0), 0);

/** Pieces that belong together (bars, or single columns) into rows. */
function fill(pieces, room, live) {
  const rows = [[]];
  let used = 0;
  for (const piece of pieces) {
    const size = sizeOf(piece), whole = !live && size <= room;
    if (whole) {
      if (used + size > room && used) { rows.push([]); used = 0; }
      rows.at(-1).push(...piece); used += size;
    } else for (const one of piece) {  // live, or a bar that is longer than a row
      const width = sizeOf([one]);
      // Only what is drawn has to fit: the space after it may still grow, and must not move it.
      if (used + width - one.width + one.need > room && used) { rows.push([]); used = 0; }
      rows.at(-1).push(one); used += width;
    }
  }
  return rows;
}

function rest(length, x, top) {
  const y = top + 2 * GAP;
  if (length >= 16) return `<rect class="rest" x="${r(x - 6)}" y="${y}" width="12" height="6"/>`;
  if (length >= 8) return `<rect class="rest" x="${r(x - 6)}" y="${y + 9}" width="12" height="6"/>`;
  if (length >= 4) return `<path class="rest-line" d="M${r(x - 3)} ${y - 6}l6 8q-6 5 1 12q-9 -3 -4 6"/>`;
  const flags = length >= 2 ? [0] : [0, 8];
  return flags.map(d => `<circle class="rest" cx="${r(x - 4 - d / 4)}" cy="${y + d}" r="2.3"/><path class="rest-line" d="M${r(x - 4 - d / 4)} ${y + d + 1}q5 3 8 -2"/>`).join("")
    + `<path class="rest-line" d="M${r(x + 4)} ${y - 1}l-5 ${flags.length * 8 + 9}"/>`;
}

/** Stems and beams under one row. */
function stems(cells, bottom) {
  const from = bottom + 13, to = bottom + 36, out = [];
  let group = [];
  const close = () => {
    const tails = c => c.c.length === 1 ? 2 : 1;
    for (let level = 1; level <= 2; level++) {
      const y = to - (level - 1) * 6;
      group.forEach((c, i) => {
        if (tails(c) < level) return;
        const next = group[i + 1], before = group[i - 1];
        if (next && tails(next) >= level) out.push(line(c.x, y, next.x, y, "beam"));
        else if (!before || tails(before) < level) out.push(line(c.x, y, c.x + (next || !before ? 7 : -7), y, "beam"));
      });
    }
    group = [];
  };
  for (const c of cells) {
    const {length, step} = c.c;
    if (c.c.rest || length > 3) close();
    if (c.c.rest) continue;
    if (group.length && Math.floor(group.at(-1).c.step / 4) !== Math.floor(step / 4) || c.opens) close();
    if (length < 16) out.push(line(c.x, length >= 8 ? to - 11 : from, c.x, to + (length <= 3 ? 1.5 : 0), "stem"));
    if ([3, 6, 12].includes(length)) out.push(`<circle class="rest" cx="${r(c.x + 5)}" cy="${to - (length === 3 ? 6 : 2)}" r="1.6"/>`);
    if (length <= 3) group.push(c);
  }
  close();
  return out.join("");
}

function bendSign(n, x, y, size, top, room = Infinity) {
  const tight = Math.min(1, Math.max((room - size / 2 - 12) / (n.how[0] === "r" ? 46 : 21), 0.3));
  const a = x + size / 2 + 2, b = a + 21 * tight, tip = top - 14, amount = AMOUNT[n.how[1]];
  let out = `<path class="bend" d="M${r(a)} ${y - 3}C${r(b - 4)} ${y - 3} ${r(b)} ${y - 12} ${r(b)} ${tip + 5}"/><path class="tip" d="M${r(b)} ${tip}l-3.5 7h7z"/>`
    + words(b, tip - 5, amount, "amount");
  if (n.how[0] === "r") out += `<path class="bend" d="M${r(b)} ${tip}C${r(b + 16 * tight)} ${tip} ${r(b + 25 * tight)} ${tip + 3} ${r(b + 25 * tight)} ${top - 5}"/><path class="tip" d="M${r(b + 25 * tight)} ${top + 1}l-3.5 -7h7z"/>`;
  return out;
}

const STEP = 23;  // least width of a sixteenth in live bars: two digits and a gap
const pageEnd = row => row.at(-1).end + RIGHT + 8;  // where the page ends
/** Rows of live bars, or of half bars where a whole one does not fit. */
function evenly(bars, room, ahead) {
  const part = room >= 16 * STEP + BAR ? 16 : room >= 8 * STEP + BAR ? 8 : 4, least = part * STEP + BAR;
  const across = Math.max(Math.floor(room / least), 1), width = room / across, step = (width - BAR) / part;
  const parts = [], total = Math.max(bars.length, ahead + 1);
  for (let bar = 0; bar < total; bar++) for (let from = 0; from < 16; from += part) parts.push({bar, from});
  while (parts.length % across || parts.length < across * 2) {
    const {bar, from} = parts.at(-1), next = from + part;
    parts.push(next < 16 ? {bar, from: next} : {bar: bar + 1, from: 0});
  }
  const rows = [];
  parts.forEach(({bar, from}, i) => {
    if (i % across === 0) rows.push([]);
    const left = LEFT + (i % across) * width, blank = {rest: true, blank: true};
    const row = rows.at(-1), first = left + BAR + 8;
    row.push({c: blank, notes: [], size: 0, opens: from ? 0 : bar + 1, start: left, x: first, end: first, step: bar * 16 + from, per: step});
    for (const c of bars[bar] || []) if (c.step >= from && c.step < from + part) row.push({...cell(c, 0), start: left, x: first + (c.step - from) * step, end: left + width});
    row.push({c: blank, notes: [], size: 0, closes: from + part === 16, start: left, x: left + width, end: left + width});
  });
  // Bars have no room to give here, so a long chord name is squeezed when another follows soon.
  for (const row of rows) {
    const named = row.filter(c => c.c.chord);
    named.forEach((c, i) => { const space = (named[i + 1] ? named[i + 1].x : pageEnd(row)) - c.x - 6; if (wide(c.c.chord, NAME) > space) c.squeeze = Math.max(space, 12); });
  }
  for (const row of rows) row.forEach((c, i) => { c.room = (row[i + 1]?.x ?? Infinity) - c.x; c.space = i ? c.x - row[i - 1].x : Infinity; });
  return rows;
}

class Score {
  /** live: rows are never stretched, and bars may continue on the next row. */
  constructor(host, {live = false} = {}) {
    this.host = host; this.live = live; this.data = {columns: []}; this.rows = []; this.marks = [];
    this.line = document.createElement("div"); this.line.className = "score-line"; this.line.hidden = true; host.append(this.line);
    host.classList.add("score");
    new ResizeObserver(() => { if (host.clientWidth !== this.width) requestAnimationFrame(() => this.draw()); }).observe(host);
  }
  set(data) { this.data = data; this.draw(); }

  draw() {
    this.width = this.host.clientWidth;
    if (!this.width) return;
    const room = Math.max(this.width - LEFT - RIGHT, 120), inBars = Boolean(this.data.bars), even = this.live && inBars;
    const rows = even ? evenly(this.data.bars, room, this.ahead || 0) : fill(measure(this.data), room, this.live || !inBars);
    const last = [];  // string -> {x, row, size, fret} of the note before
    let before = null;
    const drawn = rows.map((cells, number) => {
      if (even) {
        const row = {cells, end: cells.at(-1).end, number, after: []};
        if (before) before.next = row;
        return before = row;
      }
      const used = sizeOf(cells), full = used >= 0.7 * room || number < rows.length - 1;
      const stretch = !this.live && inBars && full ? room / used : 1;
      const end = this.live || !inBars ? this.width - RIGHT : LEFT + used * stretch;
      let x = LEFT;
      for (const c of cells) {
        c.x = x + (c.opens ? BAR * stretch : 0) + c.lead;
        c.start = x; x += (c.width + (c.opens ? BAR : 0)) * stretch; c.end = x;
      }
      const row = {cells, end, number, after: []};
      if (before) before.next = row;
      return before = row;
    });
    // A slide or hammer-on is drawn by the row its second note is on, and begun on the row before.
    for (const row of drawn) for (const c of row.cells) for (const n of c.notes) {
      const from = last[n.string];
      if (n.from !== undefined && from && from.row !== row) from.row.after.push({n, from});
      n.start = from; last[n.string] = {x: c.x, row, size: c.tied ? 0 : c.size, fret: n.fret};
    }
    const made = drawn.map(row => this.row(row, inBars));
    made.forEach((text, i) => {
      if (!this.rows[i]) { const e = document.createElement("div"); e.className = "score-row"; this.host.append(e); this.rows[i] = {e, text: ""}; }
      if (this.rows[i].text !== text) { this.rows[i].e.innerHTML = text; this.rows[i].text = text; }  // what has not changed is left alone
    });
    for (const old of this.rows.splice(made.length)) old.e.remove();
    this.drawn = drawn; this.even = even;
    this.marks = even ? [] : this.moments(drawn, inBars);
    if (this.at !== undefined) this.cursor(this.at);
  }

  /** When each place in the tab is played, in order. */
  moments(drawn, inBars) {
    const marks = [];
    let bar = -1, time = -Infinity;
    for (const row of drawn) for (const c of row.cells) {
      if (c.opens) bar = c.opens - 1;
      const t = c.c.time ?? (inBars ? this.timeOf(bar * 16 + c.c.step) : undefined);
      if (t !== undefined && t > time) { marks.push({time: t, x: c.x, row, end: inBars ? this.timeOf(bar * 16 + c.c.step + c.c.length) : t + 1.6}); time = t; }
    }
    return marks;
  }
  // Bars know when they are played from a few moments in between which the beat is even.
  timeOf(step) { return this.between(step, 1, 0); }
  stepOf(time) { return this.between(time, 0, 1); }
  between(value, from, to) {
    const beats = this.data.beats || [], pace = 15 / (this.data.tempo || 120), slope = to ? 1 / pace : pace;
    if (!beats.length) return value * slope;
    const i = beats.findLastIndex(b => b[from] <= value);
    if (i < 0) return beats[0][to] + (value - beats[0][from]) * slope;
    const a = beats[i], b = beats[i + 1];
    return b && b[from] > a[from] ? a[to] + (value - a[from]) * (b[to] - a[to]) / (b[from] - a[from]) : a[to] + (value - a[from]) * slope;
  }

  /** Put the line at a moment, or take it away with undefined. Returns the element of the row it is on. */
  cursor(time) {
    this.at = time;
    if (time === undefined) this.last = null;
    const place = time === undefined || !this.drawn ? null : this.even ? this.evenPlace(time) : this.place(time);
    this.line.hidden = !place;
    if (!place) return null;
    // Spacing is only known once a note is written, but a line that jumps back is confusing.
    const last = this.last, onward = this.live && !this.even && last?.number === place.row.number && time > last.time - 1;
    const row = place.row, x = onward ? Math.max(place.x, last.x) : place.x, e = this.rows[row.number].e;
    this.last = {number: row.number, x, time};
    this.line.style.height = `${row.bottom - row.top + (this.data.bars ? 44 : 18)}px`;
    this.line.style.transform = `translate(${r(Math.min(x, row.end))}px, ${e.offsetTop + row.top - 9}px)`;
    return e;
  }
  evenPlace(time) {
    const step = Math.max(this.stepOf(time), 0), bar = Math.floor(step / 16);
    if (bar + 1 > (this.ahead || 0)) { this.ahead = bar + 1; this.draw(); }  // always a bar in hand
    const starts = this.drawn.flatMap(row => row.cells.filter(c => c.per).map(c => ({row, c})));
    const {row, c} = starts.findLast(({c}) => c.step <= step);
    return {row, x: c.x + (step - c.step) * c.per};
  }
  place(time) {
    const marks = this.marks, i = marks.findLastIndex(m => m.time <= time);
    if (!marks.length) return null;
    if (i < 0) return {row: marks[0].row, x: Math.max(marks[0].x - (marks[0].time - time) * 64, LEFT)};
    const a = marks[i], b = marks[i + 1];
    if (!b && this.live) return {row: a.row, x: a.x + Math.min(time - a.time, 1.6) * 64};
    const until = b ? b.time : a.end, part = Math.min((time - a.time) / Math.max(until - a.time, 0.01), 1);
    return {row: a.row, x: a.x + part * ((b && b.row === a.row ? b.x : a.row.end) - a.x)};
  }
  /** The moment written at a point of the page. */
  timeAt(x, y) {
    const number = this.rows.findIndex(({e}) => { const box = e.getBoundingClientRect(); return y >= box.top && y <= box.bottom; });
    const marks = this.marks.filter(m => m.row.number === number), left = x - this.host.getBoundingClientRect().left;
    return marks.sort((a, b) => Math.abs(a.x - left) - Math.abs(b.x - left))[0]?.time;
  }

  /** The note written nearest to a point of the page: {id, string, fret, ...}. */
  noteAt(x, y) {
    const number = this.rows.findIndex(({e}) => { const box = e.getBoundingClientRect(); return y >= box.top && y <= box.bottom; });
    if (number < 0) return undefined;
    const row = this.drawn[number], left = x - this.host.getBoundingClientRect().left, down = y - this.rows[number].e.getBoundingClientRect().top;
    const near = row.cells.filter(c => !c.c.tied && !c.c.rest).flatMap(c => c.notes.map(n => ({n, d: Math.hypot(c.x - left, row.top + (5 - n.string) * GAP - down)})));
    const best = near.sort((a, b) => a.d - b.d)[0];
    return best && best.d < 24 ? best.n : undefined;
  }
  /** The row of the page that has a note this test accepts. */
  rowOf(test) { const row = this.drawn?.find(row => row.cells.some(c => !c.c.tied && c.notes.some(test))); return row && this.rows[row.number].e; }

  row(row, inBars) {
    const {cells, end, number, after} = row;
    const has = test => this.live || cells.some(c => !c.c.tied && test(c));
    const top = HEAD + (has(c => c.c.chord) ? CHORD : 0) + (has(c => c.notes.some(n => /^[br]/.test(n.how || ""))) ? BEND : 0);
    const bottom = top + STAFF, height = bottom + (inBars ? STEMS : FOOT), y = string => top + (5 - string) * GAP;
    row.top = top; row.bottom = bottom;
    const lines = [], signs = [], numbers = [], fresh = this.data.fresh ?? Infinity;
    for (let s = 0; s < 6; s++) lines.push(line(LEFT - 4, y(s), end, y(s), "string"));
    if (!number) STRINGS.forEach((name, s) => numbers.push(words(LEFT - 14, y(s) + 4, name, "tuning")));
    if (!inBars && number && cells[0]) numbers.push(words(2, top + STAFF / 2 + 4, `${Math.floor(cells[0].c.time / 60)}:${String(Math.floor(cells[0].c.time % 60)).padStart(2, "0")}`, "count"));
    for (const c of cells) {
      if (c.opens) { lines.push(line(c.start, top, c.start, bottom, "bar")); numbers.push(words(c.start, top - 6, c.opens, "count")); }
      if (c.closes) lines.push(line(c.end, top, c.end, bottom, "bar"));
      if (c.c.blank) continue;
      if (c.c.rest) { signs.push(rest(c.c.length, c.x, top)); continue; }
      const kind = c.c.time >= fresh ? " fresh" : "";
      if (c.c.chord) numbers.push(words(c.x - c.size / 2, top - (top > HEAD + CHORD ? BEND + 12 : 10), c.c.chord, "chord" + kind, c.squeeze ? ` textLength="${r(c.squeeze)}" lengthAdjust="spacingAndGlyphs"` : ""));
      for (const n of c.notes) {
        const at = y(n.string), start = n.start, here = start?.row.number === number, left = here ? start.x : LEFT - 4;
        if (c.c.tied) { signs.push(`<path class="arc" d="M${r(left + (here ? 9 : 0))} ${at + 5}Q${r((left + c.x) / 2)} ${at + 13} ${r(c.x)} ${at + 5}"/>`); continue; }
        const text = label(n), size = wide(text, NUMBER), edge = c.x - size / 2 - 3;
        if (n.from !== undefined && start) {
          if (n.how === "s") { const d = n.fret > n.from ? 3 : -3; signs.push(line(left + (here ? start.size / 2 + 3 : 0), at + (here ? d : 0), edge, at - d, "slide")); }
          else signs.push(`<path class="arc" d="M${r(left)} ${at - 8}Q${r((left + c.x) / 2)} ${at - 17} ${r(c.x)} ${at - 8}"/>`);
        } else if (n.how === "s") signs.push(line(edge - (c.space < 34 ? 5 : 12), at + 5, edge, at - 5, "slide"));
        if (/^[br]/.test(n.how || "")) signs.push(bendSign(n, c.x, at, size, top, c.room));
        lines.push(`<rect class="gap${n.mark?.includes("picked") ? " picked" : ""}" x="${r(c.x - size / 2 - 3)}" y="${at - 7}" width="${r(size + 6)}" height="14"/>`);
        numbers.push(words(c.x, at + 5, text, "number" + (n.mark ? " " + n.mark : kind)));
        if (n.mark === "gone") numbers.push(line(c.x - size / 2 - 3, at + 4, c.x + size / 2 + 3, at - 4, "crossed"));
      }
    }
    for (const {n, from} of after) {  // goes on in the next row
      const at = y(n.string), d = n.fret > n.from ? 3 : -3;
      signs.push(n.how === "s" ? line(from.x + from.size / 2 + 3, at + d, end, at, "slide")
        : `<path class="arc" d="M${r(from.x)} ${at - 8}Q${r((from.x + end) / 2)} ${at - 15} ${r(end)} ${at - 13}"/>`);
    }
    return `<svg width="${this.width}" height="${height}" role="img" aria-label="Tab, row ${number + 1}">${lines.join("")}${signs.join("")}${numbers.join("")}${inBars ? stems(cells, bottom) : ""}</svg>`;
  }
}
window.Score = Score;
}
