"use strict";
// The neck in the picture: where frets and strings are, and drawing on it. Board millimetres match fretboard.py.
{
const MAX_FRET = 24;
const fretX = n => 648 * (1 - 2 ** (-n / 12));
const boardWidth = x => 43 + 10 * x / 324;
const stringY = (s, x) => { const span = boardWidth(x) - 7; return -span / 2 + s * span / 5; };
const spot = p => { const x = p.fret ? fretX(p.fret - 1) + 0.65 * (fretX(p.fret) - fretX(p.fret - 1)) : 0; return [x, stringY(p.string, x)]; };
const through = (h, [x, y]) => { const w = h[6] * x + h[7] * y + h[8]; return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w]; };

function drawGrid(c, h, unit) {
  c.strokeStyle = "rgba(60,230,110,.75)"; c.lineWidth = unit;
  c.beginPath();
  for (let n = 0; n <= MAX_FRET; n++) {
    const x = fretX(n), half = boardWidth(x) / 2;
    c.moveTo(...through(h, [x, -half])); c.lineTo(...through(h, [x, half]));
  }
  c.stroke();
}
function dot(c, [x, y], r, fill, stroke, text) {
  c.beginPath(); c.arc(x, y, r, 0, 7);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.stroke(); }
  if (text !== undefined) { c.fillStyle = "#fff"; c.font = `700 ${r * 1.15}px system-ui`; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(text, x, y + r * 0.06); }
}
window.board = {fretX, boardWidth, stringY, spot, through, drawGrid, dot};
}
