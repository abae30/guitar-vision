"use strict";
// The metronome, and a plucked string to hear the tab with.
//
// The microphone hears the metronome too, so its cowbell is made not to be taken for a guitar: its
// lowest tone lies above the highest fret (1319 Hz), and its tones do not fit together as a string's do.
{
const TUNING = [40, 45, 50, 55, 59, 64];
let context = null, out = null;
const strings = new Map(), sounding = new Set();

/** Browsers only allow sound after a click, so this is called from one. */
function wake() {
  if (!context) { context = new AudioContext(); out = context.createGain(); out.connect(context.destination); }
  if (context.state !== "running") context.resume();
  return context;
}
/** The clock of the sound card for a moment `ahead` seconds from now, allowing for the time sound takes to come out. */
const when = ahead => Math.max(context.currentTime + ahead - (context.outputLatency || context.baseLatency || 0), context.currentTime);

function keep(source) { sounding.add(source); source.onended = () => sounding.delete(source); }

let bell = null;
/** A small cowbell: tones that do not fit together, struck hard and damped soon. */
function cowbell() {
  if (bell) return bell;
  const rate = context.sampleRate, size = Math.floor(rate / 4), data = new Float32Array(size), base = 1420;
  for (const [ratio, loud, rings] of [[1, 1, 0.07], [1.504, 0.9, 0.06], [2.62, 0.35, 0.03], [3.41, 0.2, 0.025]])
    for (let i = 0; i < size; i++) { const t = i / rate; data[i] += loud * Math.sin(2 * Math.PI * base * ratio * t) * (0.6 * Math.exp(-t / 0.018) + 0.4 * Math.exp(-t / rings)); }
  let most = 0;
  for (let i = 0; i < size; i++) {
    const t = i / rate;
    data[i] *= Math.sin(Math.PI / 2 * Math.min(t / 0.002, 1)) ** 2 * Math.min((0.25 - t) / 0.04, 1);
    most = Math.max(most, Math.abs(data[i]));
  }
  bell = context.createBuffer(1, size, rate);
  bell.copyToChannel(data.map(v => v / most), 0);
  return bell;
}
function beat(ahead, first) {
  if (!context) return;
  const source = context.createBufferSource(), loud = context.createGain();
  source.buffer = cowbell(); loud.gain.value = first ? 0.6 : 0.36;
  source.connect(loud).connect(context.destination); source.start(when(ahead)); keep(source);
}

/** A plucked string after Karplus and Strong: a burst of noise that runs round and round and grows softer. */
function string(midi) {
  if (strings.has(midi)) return strings.get(midi);
  const rate = context.sampleRate, period = rate / (440 * 2 ** ((midi - 69) / 12)) - 0.5, size = Math.floor(period), rest = period - size;
  const buffer = context.createBuffer(1, Math.floor(rate * 2.2), rate), data = buffer.getChannelData(0);
  let soft = 0;
  for (let i = 0; i <= size; i++) { soft += 0.45 * (Math.random() * 2 - 1 - soft); data[i] = soft; }
  const mean = data.slice(0, size + 1).reduce((a, b) => a + b, 0) / (size + 1);
  for (let i = 0; i <= size; i++) data[i] -= mean;
  for (let i = size + 1; i < data.length; i++) {
    // Reading between two samples keeps high notes in tune.
    const a = data[i - size], b = data[i - size - 1], c = data[i - size - 2] || 0;
    data[i] = 0.996 * (0.5 * ((1 - rest) * a + rest * b) + 0.5 * ((1 - rest) * b + rest * c));
  }
  strings.set(midi, buffer);
  return buffer;
}
function pluck(ahead, {string: number, fret, how = ""}, length) {
  if (!context) return;
  const at = when(ahead), source = context.createBufferSource(), loud = context.createGain();
  source.buffer = string(TUNING[number] + fret);
  if (/^[br]/.test(how)) {
    const up = 100 * Number(how[1]);
    source.detune.setValueAtTime(0, at); source.detune.linearRampToValueAtTime(up, at + 0.18);
    if (how[0] === "r") { source.detune.setValueAtTime(up, at + 0.3); source.detune.linearRampToValueAtTime(0, at + 0.45); }
  }
  const end = at + Math.min(Math.max(length, 0.15), 2);
  loud.gain.setValueAtTime(0.5, at); loud.gain.setValueAtTime(0.5, end); loud.gain.linearRampToValueAtTime(0, end + 0.08);
  source.connect(loud).connect(out); source.start(at); source.stop(end + 0.1); keep(source);
}
function silence() { for (const source of sounding) try { source.stop(); } catch { /* it had ended */ } sounding.clear(); }
window.sound = {wake, beat, pluck, silence};
}
