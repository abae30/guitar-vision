"use strict";
{
const {fretX, boardWidth, stringY, spot, through, drawGrid, dot} = window.board;
const $ = id => document.getElementById(id);
const STRINGS = ["E", "A", "D", "G", "B", "e"];  // index 0 = low E
const TUNING = [40, 45, 50, 55, 59, 64];
const MAX_FRET = 24;
const PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const video = $("video"), paint = $("paint"), tab = $("tab"), strip = $("strip"), wave = $("wave"), editor = $("editor");

let library = {clips: []}, open = null, loading = 0;
let notes = [], removed = [], revision = 0, picked = null, past = [], future = [];
let clip = null, track = null, zoom = 160, snippet = null, typed = "", typedAt = 0, seenVersion = null;
let marking = null, build = null, beats = [];

// ---------- small helpers
const midi = n => TUNING[n.string] + n.fret;
const pitch = m => PITCHES[m % 12] + (Math.floor(m / 12) - 1);
const places = m => TUNING.map((t, string) => ({string, fret: m - t})).filter(p => p.fret >= 0 && p.fret <= MAX_FRET);
const rowY = string => 18 + (5 - string) * 25;  // high e on top, like printed tab
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

async function api(path, body) {
  const response = await fetch("/api/" + path, body === undefined ? {} : {method: "POST", body: JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || "something went wrong"), {status: response.status});
  return data;
}

// ---------- library
function describe(c) {
  if (c.job?.error) return ["Failed: " + c.job.error, true];
  if (c.job) return [c.job.stage + (c.job.fraction ? ` ${Math.round(c.job.fraction * 100)}%` : ""), false];
  if (c.ready) return [c.checked ? `${c.checked} of ${c.notes} notes checked` : `${c.notes} notes, none checked`, false];
  return c.proxy && !c.neck ? ["Show it where the neck is", true] : ["Not processed yet", false];
}

function drawLibrary() {
  $("hello").textContent = library.clips.length ? "Pick a clip on the left, or add a video." : "Add your first video to start.";
  $("clips").replaceChildren(...library.clips.map(c => {
    const [text, bad] = describe(c);
    const button = el("button", {className: "clip" + (c.name === open ? " open" : "")},
      el("b", {textContent: c.name}), el("span", {textContent: text, className: bad ? "bad" : ""}));
    button.onclick = () => openClip(c.name);
    return button;
  }));
  const checked = library.clips.reduce((sum, c) => sum + c.checked, 0);
  const job = library.training, r = library.report, busy = Boolean(job.stage);
  $("train").disabled = busy || checked < library.needed;
  let text = checked < library.needed
    ? `Check ${library.needed - checked} more notes to train it (${checked} of ${library.needed}).`
    : `${checked} checked notes to learn from.`;
  if (r) {
    text += ` Last training: on ${r.checked} notes it was tested on but had not learned from, ` +
      `the version it started from got ${r.before} positions right and the trained version ${r.after}. ` +
      (r.use_position ? "The trained version is in use." : "The earlier version stays in use.");
    text += r.use_filter ? ` It also learned to skip false notes (caught ${r.false_caught} of ${r.false_notes}, wrongly dropped ${r.real_lost} real).`
      : r.false_notes ? " It cannot reliably skip false notes yet." : "";
  }
  $("learned").textContent = text;
  $("training").textContent = job.error ? "Training stopped: " + job.error
    : busy ? job.stage + (job.fraction ? ` ${Math.round(job.fraction * 100)}%` : "...") : job.done ? "Training finished." : "";
}

async function refresh() {
  try { library = await api("library"); } catch { return setSaved("The app is not running. Start it again in the terminal.", true); }
  build ??= library.build;
  if (library.build !== build && !unsaved) return location.reload();  // the app was updated and restarted
  $("outdated").hidden = !library.outdated;
  drawLibrary();
  const now = library.clips.find(c => c.name === open);
  if (open && !now) showOnly("welcome");
  else if (now && !marking) {
    if (!now.ready || now.job) showBusy(now);
    else if (!clip) loadClip(open);
    else if (seenVersion !== null && library.version !== seenVersion && !library.training.stage) {
      await saving; loadClip(open, true);  // new transcription after training
    }
  }
}

async function poll() {
  await refresh();
  const active = library.training?.stage || library.clips.some(c => c.job && !c.job.error);
  setTimeout(poll, active ? 700 : 3000);
}

function showOnly(id) {
  for (const s of ["welcome", "busy", "editor"]) $(s).hidden = s !== id;
}

function showBusy(c) {
  if (c.proxy && !c.neck && !c.job) return startMarking(c.name, false);
  video.pause(); clip = null;
  showOnly("busy");
  $("busy-title").textContent = c.name;
  $("busy-text").textContent = c.job?.stage ? "You can add or check other clips while this runs. " + describe(c)[0]
    : describe(c)[0];
  $("busy-bar").hidden = !c.job?.stage;
  $("busy-bar").value = c.job?.fraction || 0;
  $("busy-go").hidden = Boolean(c.job?.stage);
  $("busy-go").textContent = c.job?.error ? "Try again" : "Process this clip";
}
$("busy-go").onclick = async () => { await api("process/" + encodeURIComponent(open), {}); refresh(); };

function openClip(name) {
  if (name === open && (clip || marking)) return;
  stopMarking(); showRename(false); video.pause();
  open = name; clip = null; track = null; picked = null; beats = [];
  location.hash = encodeURIComponent(name);
  const c = library.clips.find(c => c.name === name);
  if (!c) return showOnly("welcome");
  drawLibrary();
  if (c.ready && !c.job) loadClip(name); else showBusy(c);
}

async function loadClip(name, keepPlace = false) {
  const ticket = ++loading, at = keepPlace ? video.currentTime : 0;
  clip = clip || {};
  const data = await api("clip/" + encodeURIComponent(name));
  if (ticket !== loading || name !== open || !data.notes) return;
  const sameVideo = video.dataset.clip === name;
  clip = data; notes = data.notes; removed = data.removed; revision = data.revision; seenVersion = data.version;
  picked = null; past = []; future = [];
  showOnly("editor"); editor.classList.remove("marking"); $("marking").hidden = true; $("review").hidden = false;
  $("title").textContent = name;
  if (!sameVideo) { video.src = "/api/video/" + encodeURIComponent(name); video.dataset.clip = name; }
  setSaved("");
  drawTab();
  if (!keepPlace) pick(notes.find(n => !n.checked) || notes[0], false); else pick(nearest(at), false, false);
  track = null;
  loadRhythm();
  const frames = await api("frames/" + encodeURIComponent(name));
  if (ticket === loading) track = frames;
}

// ---------- uploads
let uploading = Promise.resolve();
function upload(files) {
  for (const file of files) {
    const line = el("p", {textContent: `${file.name}: waiting`}), bar = el("progress", {max: 1, value: 0});
    const box = el("div", {}, line, bar);
    $("uploads").append(box);
    uploading = uploading.then(() => new Promise(done => {
      const request = new XMLHttpRequest();
      request.open("PUT", "/api/upload?name=" + encodeURIComponent(file.name));
      request.upload.onprogress = e => { bar.value = e.loaded / e.total; line.textContent = `${file.name}: ${Math.round(100 * e.loaded / e.total)}%`; };
      request.onloadend = () => {
        let reply = {};
        try { reply = JSON.parse(request.responseText); } catch {}
        if (request.status === 200 && reply.new) box.remove();
        else {
          bar.remove();
          line.textContent = request.status === 200 ? `${file.name} is already here as ${reply.name}.`
            : `${file.name} was not added: ${reply.error || "the app is not running"}.`;
          setTimeout(() => box.remove(), 12000);
        }
        refresh(); done();
      };
      request.send(file);
    }));
  }
}
$("file").onchange = e => { upload([...e.target.files]); e.target.value = ""; };
let dragDepth = 0;
const hasFiles = e => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", e => { if (hasFiles(e)) { dragDepth++; document.body.classList.add("dropping"); } });
addEventListener("dragleave", e => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
addEventListener("dragover", e => { if (hasFiles(e)) e.preventDefault(); });
addEventListener("drop", e => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping"); upload([...e.dataTransfer.files]); });

// ---------- saving
let saving = Promise.resolve(), unsaved = 0;
function setSaved(text, bad = false) { $("saved").textContent = text; $("saved").className = bad ? "bad" : ""; }
function reviewedUntil() {
  const first = notes.find(n => !n.checked);
  return first ? Math.max(first.time - 0.05, 0) : clip.duration;
}
function save() {
  const name = open;
  const body = {reviewed_until: reviewedUntil(), removed: structuredClone(removed), notes: notes.filter(n => n.checked)
    .map(({time, string, fret, origin, how}) => ({time, string, fret, origin, how: how || ""}))};
  unsaved++; setSaved("Saving...");
  saving = saving.then(async () => {
    try {
      const reply = await api("save/" + encodeURIComponent(name), {...body, revision});
      if (name === open) { revision = reply.revision; setSaved("All changes saved"); loadRhythm(); }
    } catch (error) {
      setSaved(error.status === 409 ? "Not saved: changed in another window. Reload this page." : "Not saved: " + error.message, true);
    }
    unsaved--;
  });
}
addEventListener("beforeunload", e => { if (unsaved) e.preventDefault(); });

// ---------- editing
const copy = () => ({notes: structuredClone(notes), removed: structuredClone(removed), at: notes.indexOf(picked)});
function restore(from, to) {
  if (!from.length) return;
  to.push(copy());
  const old = from.pop();
  notes = old.notes; removed = old.removed; picked = notes[old.at] || null;
  drawTab(); showPicked(); save();
}
function edit(action) {
  past.push(copy()); future = [];
  action();
  notes.sort((a, b) => a.time - b.time || a.string - b.string);
  drawTab(); showPicked(); save();
}
function place(p) {
  if (!picked) return;
  edit(() => { Object.assign(picked, {string: p.string, fret: p.fret, checked: true}); });
  pluck(midi(picked));
}
function setHow(how) {
  if (picked && (picked.how || "") !== how) edit(() => { picked.how = how; picked.checked = true; });
}
const toggleHow = how => setHow(picked?.how === how ? "" : how);
function correct() {
  if (!picked) return;
  const at = notes.indexOf(picked);
  if (!picked.checked) edit(() => { picked.checked = true; });
  const next = notes.slice(at + 1).find(n => !n.checked) || notes[at + 1];
  if (next) pick(next);
}
function notReal() {
  if (!picked) return;
  const at = notes.indexOf(picked);
  edit(() => {
    if (picked.origin) removed.push(picked.origin);
    notes.splice(at, 1);
    picked = null;
  });
  if (notes.length) pick(notes[Math.min(at, notes.length - 1)]);
}
function addNote() {
  const time = Math.round(video.currentTime * 1000) / 1000;
  const like = picked || nearest(time) || {string: 2, fret: 5};
  edit(() => { picked = {time, string: like.string, fret: like.fret, checked: true, origin: null}; notes.push(picked); });
}
function addOctave(by) {
  if (!picked) return;
  // The usual octave shape skips one string; otherwise take the shortest stretch.
  const other = places(midi(picked) + by).filter(p => p.string !== picked.string).sort((a, b) =>
    (b.string === picked.string + by / 6) - (a.string === picked.string + by / 6)
    || Math.abs(a.fret - picked.fret) - Math.abs(b.fret - picked.fret))[0];
  if (!other) return;
  edit(() => { picked.checked = true; const add = {time: picked.time, ...other, checked: true, origin: null}; notes.push(add); picked = add; });
  pluck(midi(picked));
}
function allCorrect() {
  const until = video.currentTime + 0.02;
  if (notes.some(n => !n.checked && n.time <= until)) edit(() => notes.forEach(n => { if (n.time <= until) n.checked = true; }));
}
function otherString(by) {
  if (!picked) return;
  const all = places(midi(picked)), at = all.findIndex(p => p.string === picked.string);
  if (all.length > 1) place(all[(at + by + all.length) % all.length]);
}
function typeFret(digit) {
  if (!picked) return;
  const now = performance.now();
  typed = now - typedAt < 800 && Number(typed + digit) <= MAX_FRET ? typed + digit : digit;
  typedAt = now;
  place({string: picked.string, fret: Number(typed)});
}

// ---------- rhythm
let rhythmSet = {tempo: null, bar_at: null, full_chords: false}, rhythmAsk = 0;
async function loadRhythm(change) {
  const name = open, ticket = ++rhythmAsk;
  try {
    const r = await api("rhythm/" + encodeURIComponent(name), change && {...rhythmSet, ...change});
    if (name !== open || ticket !== rhythmAsk) return;
    rhythmSet = r.set; beats = r.beats;
    if (document.activeElement !== $("tempo")) $("tempo").value = Math.round(r.tempo);
    $("tab-text").textContent = r.text;
    $("full-chords").checked = r.set.full_chords;
    $("get-gp").href = "/api/guitar-pro/" + encodeURIComponent(name); $("get-text").href = "/api/text/" + encodeURIComponent(name);
    $("rhythm-note").textContent = (!r.set.full_chords ? "" : r.chords.length ? "Showing full chord shapes, including strings you may not have played. " : "No known chord shapes found in this clip. ") + (r.metronome ? "Following the metronome in your recording. " : r.set.tempo ? `You set ${Math.round(r.set.tempo)}; your playing measures ${Math.round(r.tempo)}. ` : "Tempo worked out from your playing. ")
      + (r.fit < 0.7 ? "Many notes do not sit on a steady beat, so check this one. " : "")
      + "To check it, tick Click the beat and press Play. If the clicks are twice too fast or slow, use Half or Double.";
    drawTab();
  } catch (error) { if (name === open) $("rhythm-note").textContent = "Rhythm not available: " + error.message; }
}
function click(strong) {
  if (!sound) try { sound = new AudioContext(); } catch { return; }
  sound.resume();
  const now = sound.currentTime, gain = sound.createGain(), tone = sound.createOscillator();
  tone.type = "square"; tone.frequency.value = strong ? 1600 : 1000;
  gain.gain.setValueAtTime(0.12, now); gain.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
  tone.connect(gain).connect(sound.destination); tone.start(now); tone.stop(now + 0.05);
}
$("tempo").onchange = e => { const v = Number(e.target.value); e.target.blur(); if (v) loadRhythm({tempo: v}); };
$("half").onclick = () => loadRhythm({tempo: Number($("tempo").value) / 2});
$("double").onclick = () => loadRhythm({tempo: Number($("tempo").value) * 2});
$("full-chords").onchange = e => loadRhythm({full_chords: e.target.checked});
$("bar-here").onclick = () => { if (picked) loadRhythm({bar_at: picked.time}); };
$("auto-rhythm").onclick = () => loadRhythm({tempo: null, bar_at: null});

// ---------- choosing notes and playing
function nearest(time) {
  return notes.reduce((best, n) => !best || Math.abs(n.time - time) < Math.abs(best.time - time) ? n : best, null);
}
function pick(n, play = true, seek = true) {
  picked = n || null;
  if (picked && seek) {
    if (play) hear(); else { snippet = null; video.pause(); video.currentTime = picked.time + 0.05; }
  }
  showPicked(); center();
}
function step(by) {
  if (!notes.length) return;
  const at = picked ? notes.indexOf(picked) + by : notes.indexOf(nearest(video.currentTime));
  pick(notes[clamp(at, 0, notes.length - 1)]);
}
function hear() {
  // Play just this note, then stop back on it so the picture shows the finger.
  if (!picked) return;
  snippet = {end: picked.time + 0.6, back: picked.time + 0.05};
  video.currentTime = Math.max(picked.time - 0.2, 0);
  start();
}
function start() {
  video.play().catch(() => { snippet = null; });  // some browsers want a click first
}
function togglePlay() {
  snippet = null;
  if (video.paused) start(); else video.pause();
}
video.onplay = video.onpause = () => { $("play").textContent = video.paused ? "Play" : "Pause"; };

let sound = null;
function pluck(m) {
  if (!sound) try { sound = new AudioContext(); } catch { return; }
  sound.resume();
  const now = sound.currentTime, gain = sound.createGain(), tone = sound.createOscillator();
  tone.type = "triangle"; tone.frequency.value = 440 * 2 ** ((m - 69) / 12);
  gain.gain.setValueAtTime(0.25, now); gain.gain.exponentialRampToValueAtTime(0.001, now + 0.6);
  tone.connect(gain).connect(sound.destination); tone.start(now); tone.stop(now + 0.6);
}

// ---------- techniques, coded as in techniques.py
const HOW = {"": "Picked normally", s: "Slide from the note before", h: "Hammer-on", p: "Pull-off",
  b1: "Bend up 1 fret", b2: "Bend up 2 frets", b3: "Bend up 3 frets",
  r1: "Bend up 1 fret and back", r2: "Bend up 2 frets and back", r3: "Bend up 3 frets and back"};
$("how").append(...Object.entries(HOW).map(([value, textContent]) => el("option", {value, textContent})));
$("how").onchange = e => { setHow(e.target.value); e.target.blur(); };
function mark(n) {
  if (!n.how) return "";
  if (n.how === "s") { const last = notes.slice(0, notes.indexOf(n)).findLast(o => o.string === n.string); return last && last.fret > n.fret ? "\\" : "/"; }
  return n.how === "h" || n.how === "p" ? n.how : "";
}
const bent = n => /^[br]/.test(n.how || "") ? (n.how[0] === "b" ? "\u2191" : "\u2191\u2193") : "";

// ---------- the tab
function drawTab() {
  strip.style.width = clip.duration * zoom + "px";
  strip.replaceChildren(...STRINGS.map((_, s) => { const w = el("div", {className: "wire"}); w.style.top = rowY(s) + "px"; return w; }),
    ...beats.map((t, i) => { const b = el("div", {className: i % 4 ? "beat" : "beat bar"}); b.style.left = t * zoom + "px"; return b; }),
    ...notes.map(n => {
      const e = el("div", {className: n.how ? "note how" : "note", textContent: mark(n) + n.fret + bent(n), title: n.how ? HOW[n.how] : ""});
      e.style.left = n.time * zoom + "px"; e.style.top = rowY(n.string) + "px";
      e.onpointerdown = ev => dragNote(ev, n, e);
      n.view = undefined; views.set(n, e);
      return e;
    }));
  colourNotes(); drawWave();
  const done = notes.filter(n => n.checked).length;
  $("count").textContent = `${done} of ${notes.length} notes checked`;
}
const views = new WeakMap();
function colourNotes() {
  for (const n of notes) {
    const list = views.get(n)?.classList;
    if (!list) continue;
    list.toggle("checked", n.checked); list.toggle("picked", n === picked);
    list.toggle("doubt", !n.checked && n.confidence < 0.7);
  }
}
function drawWave() {
  if (!clip?.peaks) return;
  const w = tab.clientWidth, h = 160, ratio = devicePixelRatio || 1;
  wave.width = w * ratio; wave.height = h * ratio; wave.style.width = w + "px"; wave.style.height = h + "px";
  wave.style.marginBottom = -h + "px";
  const c = wave.getContext("2d");
  c.scale(ratio, ratio);
  c.fillStyle = getComputedStyle(document.body).getPropertyValue("color"); c.globalAlpha = 0.13;
  for (let x = 0; x < w; x++) {
    const from = Math.floor((tab.scrollLeft + x) / zoom * 100), to = Math.max(Math.floor((tab.scrollLeft + x + 1) / zoom * 100), from + 1);
    let top = 0;
    for (let i = from; i < to && i < clip.peaks.length; i++) top = Math.max(top, clip.peaks[i]);
    c.fillRect(x, h / 2 - top * h / 2, 1, top * h);
  }
}
function dragNote(ev, n, view) {
  if (ev.button) return;
  ev.preventDefault(); ev.stopPropagation();
  const x = ev.clientX, y = ev.clientY;
  let moved = false, time = n.time, string = n.string;
  view.setPointerCapture(ev.pointerId);
  view.onpointermove = e => {
    if (!moved && Math.hypot(e.clientX - x, e.clientY - y) < 5) return;
    moved = true;
    time = clamp(n.time + (e.clientX - x) / zoom, 0, clip.duration);
    const row = clamp(n.string - Math.round((e.clientY - y) / 25), 0, 5);
    string = places(midi(n)).some(p => p.string === row) ? row : n.string;
    view.style.left = time * zoom + "px"; view.style.top = rowY(string) + "px";
  };
  view.onpointercancel = () => { view.onpointermove = view.onpointerup = null; drawTab(); };
  view.onpointerup = () => {
    view.onpointermove = view.onpointerup = null;
    if (!moved) return pick(n);
    picked = n;
    edit(() => Object.assign(n, {time: Math.round(time * 1000) / 1000, ...places(midi(n)).find(p => p.string === string), checked: true}));
  };
}
strip.onpointerdown = ev => {
  if (ev.button) return;
  snippet = null;
  video.currentTime = clamp((ev.clientX - strip.getBoundingClientRect().left) / zoom, 0, clip.duration);
};
tab.onscroll = drawWave;
function center() { tab.scrollLeft = (picked ? picked.time : video.currentTime) * zoom - tab.clientWidth / 2; }
function setZoom(by) { const mid = (tab.scrollLeft + tab.clientWidth / 2) / zoom; zoom = clamp(zoom * by, 40, 640); drawTab(); tab.scrollLeft = mid * zoom - tab.clientWidth / 2; }
new ResizeObserver(drawWave).observe(tab);

// ---------- the note being checked
const cells = [];
{
  const table = el("table"), body = el("tbody"), foot = el("tfoot");
  for (let s = 5; s >= 0; s--) {
    const row = el("tr", {}, el("th", {textContent: STRINGS[s]}));
    for (let f = 0; f <= MAX_FRET; f++) {
      const b = el("button", {textContent: f, title: `${STRINGS[s]} string, fret ${f}`, tabIndex: -1});
      b.onclick = () => place({string: s, fret: f});
      cells.push({string: s, fret: f, b}); row.append(el("td", {}, b));
    }
    body.append(row);
  }
  const numbers = el("tr", {}, el("th"));
  for (let f = 0; f <= MAX_FRET; f++) numbers.append(el("th", {textContent: f || "open", className: [3, 5, 7, 9, 12, 15, 17, 19, 21, 24].includes(f) ? "dot" : ""}));
  foot.append(numbers); table.append(body, foot); $("board").append(table);
  $("names").append(...STRINGS.map((n, s) => { const e = el("span", {textContent: n}); e.style.top = rowY(s) + 1 + "px"; return e; }));
}
function showPicked() {
  colourNotes();
  for (const id of ["right", "false", "octave", "below", "replay", "how"]) $(id).disabled = !picked;
  $("how").value = picked?.how || "";
  $("undo").disabled = !past.length; $("redo").disabled = !future.length;
  for (const {string, fret, b} of cells) {
    const same = picked && TUNING[string] + fret === midi(picked);
    b.className = !picked ? "" : same && string === picked.string ? "here" : same ? "same" : "";
  }
  $("question").textContent = !picked ? "Click a note in the tab to check it."
    : `${pitch(midi(picked))} on the ${picked.string === 5 ? "high e" : picked.string === 0 ? "low E" : STRINGS[picked.string]} string, ` +
      (picked.fret ? `fret ${picked.fret}` : "open") +
      (picked.how ? `, ${HOW[picked.how].toLowerCase()}` : "") + (picked.checked ? ". Checked." : ". Is that right?");
}

// ---------- drawing on the video
let choices = [];

function drawVideo(time) {
  const w = video.videoWidth, hgt = video.videoHeight;
  if (!w) return;
  if (paint.width !== w || paint.height !== hgt) { paint.width = w; paint.height = hgt; }
  const c = paint.getContext("2d"), unit = w / (paint.clientWidth || w);
  c.clearRect(0, 0, w, hgt);
  choices = [];
  if (marking) return drawMarks(c, unit);
  if (!track) return;
  const i = clamp(Math.floor(time * track.fps + 0.01), 0, track.neck.length - 1), h = track.neck[i];
  drawGrid(c, h, unit);
  c.lineWidth = 2 * unit;
  const tips = track.fingers[i];
  if (tips) for (let k = 0; k < 8; k += 2) dot(c, through(h, [tips[k], tips[k + 1]]), 5 * unit, null, "#ffd84a");
  // Stopped on a note: show only that note and any struck with it, not the one before.
  const stopped = video.paused && picked && Math.abs(time - picked.time) < 0.3;
  const sounding = notes.filter(n => n !== picked && (stopped ? Math.abs(n.time - picked.time) < 0.03
    : n.time <= time + 0.02 && time < n.time + 0.25));
  for (const n of sounding) dot(c, through(h, spot(n)), 9 * unit, "#e5352b", "#fff", n.fret);
  if (!picked || Math.abs(time - picked.time) > 0.6) return;
  for (const p of places(midi(picked))) {
    const at = through(h, spot(p)), here = p.string === picked.string;
    dot(c, at, (here ? 11 : 9) * unit, here ? "#e5352b" : "rgba(20,40,80,.75)", "#fff", p.fret);
    choices.push({p, at});
  }
}
function onVideo(ev) {
  const box = paint.getBoundingClientRect();
  return [(ev.clientX - box.left) * paint.width / box.width, (ev.clientY - box.top) * paint.height / box.height, paint.width / box.width];
}
paint.onclick = ev => {
  if (marking) return;
  const [x, y, unit] = onVideo(ev);
  const hit = choices.map(c => ({...c, d: Math.hypot(c.at[0] - x, c.at[1] - y)})).sort((a, b) => a.d - b.d)[0];
  if (hit && hit.d < 14 * unit) place(hit.p); else togglePlay();
};

let lastTime = -1;
function tick() {
  if (clip || marking) {
    const now = video.currentTime;
    if (snippet && now >= snippet.end) { video.pause(); video.currentTime = snippet.back; snippet = null; }
    if (!marking && clip) {
      $("head").style.transform = `translateX(${now * zoom}px)`;
      if (!video.paused && !snippet) {
        tab.scrollLeft = now * zoom - tab.clientWidth / 2;
        const current = notes.findLast(n => n.time <= now + 0.02);
        if (current && current !== picked) { picked = current; showPicked(); }
        if ($("sound").checked && now > lastTime && now - lastTime < 0.3)
          for (const n of notes) if (n.time > lastTime && n.time <= now) pluck(midi(n));
        if ($("click").checked && now > lastTime && now - lastTime < 0.3)
          beats.forEach((t, i) => { if (t > lastTime && t <= now) click(i % 4 === 0); });
      }
    }
    lastTime = now;
    drawVideo(now);
  }
  requestAnimationFrame(tick);
}

// ---------- showing it where the neck is
function startMarking(name, again) {
  if (marking) return;
  marking = {name, again, marks: [], neck: null, drag: null};
  video.pause(); snippet = null;
  showOnly("editor"); editor.classList.add("marking");
  $("title").textContent = name; $("count").textContent = "";
  setSaved(""); $("marking").hidden = false; $("review").hidden = true;
  if (video.dataset.clip !== name) { video.src = "/api/video/" + encodeURIComponent(name); video.dataset.clip = name; }
  const length = () => { $("mark-time").max = Math.max(video.duration - 0.1, 0); $("mark-time").value = video.currentTime; };
  if (video.readyState) length(); else video.addEventListener("loadedmetadata", length, {once: true});
  askMark();
}
function stopMarking() {
  marking = null; editor.classList.remove("marking"); $("marking").hidden = true; $("review").hidden = false;
}
const corners = () => [["fret-a", "low", "low E (thickest string)"], ["fret-a", "high", "high e (thinnest string)"],
  ["fret-b", "low", "low E (thickest string)"], ["fret-b", "high", "high e (thinnest string)"]];
function askMark() {
  const step = corners()[marking.marks.length];
  $("mark-step").textContent = step ? `Click the metal bar of fret ${$(step[0]).value}, at the edge of the neck next to the ${step[2]}.`
    : "Do the green lines sit on every fret? If not, drag the dots.";
  $("mark-save").disabled = !marking.neck; $("mark-back").disabled = !marking.marks.length;
}
async function fitMarks() {
  const mine = marking;
  mine.neck = null;
  if (mine.marks.length === 4) try {
    const reply = await api("neck-preview/" + encodeURIComponent(mine.name), {marks: markData()});
    if (marking === mine) mine.neck = reply.neck;
  } catch (error) { setSaved(error.message, true); }
  if (marking) askMark();
}
const markData = () => marking.marks.map(([x, y], i) => ({x, y, side: corners()[i][1], fret: Number($(corners()[i][0]).value)}));
function drawMarks(c, unit) {
  if (marking.neck) drawGrid(c, marking.neck, unit * 1.5);
  c.lineWidth = 2 * unit;
  for (const m of marking.marks) { dot(c, m, 7 * unit, "rgba(229,53,43,.45)", "#fff"); dot(c, m, 1.5 * unit, "#fff"); }
}
paint.onpointerdown = ev => {
  if (!marking || ev.button) return;
  const [x, y, unit] = onVideo(ev), near = marking.marks.find(m => Math.hypot(m[0] - x, m[1] - y) < 14 * unit);
  if (near) marking.drag = near;
  else if (marking.marks.length < 4) { marking.drag = [x, y]; marking.marks.push(marking.drag); }
  paint.setPointerCapture(ev.pointerId);
};
paint.onpointermove = ev => { if (marking?.drag) { const [x, y] = onVideo(ev); marking.drag[0] = x; marking.drag[1] = y; } };
paint.onpointerup = () => { if (marking?.drag) { marking.drag = null; fitMarks(); } };
$("fret-a").onchange = $("fret-b").onchange = fitMarks;
$("mark-time").oninput = e => {  // marks belong to one moment, so start over at another
  video.currentTime = Number(e.target.value); marking.marks = []; fitMarks();
};
$("mark-back").onclick = () => { marking.marks.pop(); fitMarks(); };
$("mark-cancel").onclick = () => { const again = marking.again; stopMarking(); if (again) loadClip(open, true); else { open = null; location.hash = ""; showOnly("welcome"); drawLibrary(); } };
$("mark-save").onclick = async () => {
  try {
    await api("neck/" + encodeURIComponent(marking.name), {marks: markData(), width: video.videoWidth, time: video.currentTime});
    stopMarking(); clip = null; refresh();
  } catch (error) { setSaved(error.message, true); }
};
$("fix-neck").onclick = () => { if (!marking) startMarking(open, true); };

// ---------- buttons and keys
$("play").onclick = togglePlay; $("prev").onclick = () => step(-1); $("next").onclick = () => step(1); $("replay").onclick = hear;
const RATES = [1, 0.5, 0.25];
let rate = 1;
function setRate(value) {
  rate = value; video.defaultPlaybackRate = video.playbackRate = rate;
  for (const b of $("speed").children) b.setAttribute("aria-pressed", Number(b.dataset.rate) === rate);
}
for (const b of $("speed").children) b.onclick = () => setRate(Number(b.dataset.rate));
video.addEventListener("loadeddata", () => setRate(rate));
setRate(1);
$("zoom-in").onclick = () => setZoom(1.5); $("zoom-out").onclick = () => setZoom(1 / 1.5);
$("right").onclick = correct; $("false").onclick = notReal; $("octave").onclick = () => addOctave(12); $("below").onclick = () => addOctave(-12); $("add").onclick = addNote;
$("all").onclick = allCorrect; $("undo").onclick = () => restore(past, future); $("redo").onclick = () => restore(future, past);
$("train").onclick = async () => { await saving; await api("train", {}); refresh(); };
const renaming = () => !$("title-form").hidden;
function showRename(on) {
  $("title-form").hidden = !on; $("title").hidden = $("rename").hidden = on;
  if (on) { $("new-name").value = open; $("new-name").focus(); $("new-name").select(); }
}
$("rename").onclick = () => showRename(true);
$("rename-cancel").onclick = () => showRename(false);
$("new-name").onkeydown = e => { if (e.key === "Escape") showRename(false); };
$("title-form").onsubmit = async e => {
  e.preventDefault();
  const old = open, to = $("new-name").value.trim();
  if (to === old) return showRename(false);
  try {
    await saving;
    const reply = await api("rename/" + encodeURIComponent(old), {to});
    showRename(false); document.activeElement?.blur();
    stopMarking(); video.dataset.clip = "";
    library = await api("library");
    openClip(reply.name);
  } catch (error) { setSaved("Not renamed: " + error.message, true); }
};
$("remove-clip").onclick = async () => {
  if (!confirm(`Remove "${open}" and its corrections from the app? The files move to the "removed" folder in the project, so you can get them back.`)) return;
  try { await saving; stopMarking(); await api("remove/" + encodeURIComponent(open), {}); video.pause(); open = clip = null; location.hash = ""; showOnly("welcome"); refresh(); }
  catch (error) { setSaved(error.message, true); }
};
const keys = {
  " ": togglePlay, ArrowLeft: () => step(-1), ArrowRight: () => step(1), ArrowUp: () => otherString(1), ArrowDown: () => otherString(-1),
  Enter: correct, x: notReal, Delete: notReal, Backspace: notReal, o: () => addOctave(12), O: () => addOctave(-12), a: addNote, r: hear, s: () => setRate(RATES[(RATES.indexOf(rate) + 1) % RATES.length]),
  h: () => toggleHow("h"), p: () => toggleHow("p"), l: () => toggleHow("s"), b: () => toggleHow("b2"), B: () => toggleHow("r2"),
  z: () => restore(past, future), Z: () => restore(future, past),
};
addEventListener("keydown", e => {
  if (!clip?.notes || marking || editor.hidden || e.altKey) return;
  const undoKeys = (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z";
  if ((e.metaKey || e.ctrlKey) && !undoKeys) return;
  if (e.target.closest("select, input[type=number], aside, details, header") && !undoKeys) return;
  const action = /^[0-9]$/.test(e.key) ? () => typeFret(e.key) : keys[e.key] || (undoKeys && keys.z);
  if (!action) return;
  e.preventDefault(); action();
});
// A button that was just clicked should not swallow the next Space or Enter.
addEventListener("click", e => { if (e.detail && e.target.closest("button, summary, input[type=checkbox]") && !renaming()) document.activeElement?.blur(); });

(async () => {
  await refresh();
  const wanted = decodeURIComponent(location.hash.slice(1));
  if (library.clips.some(c => c.name === wanted)) openClip(wanted);
  tick();
  setTimeout(poll, 700);
})();
}
