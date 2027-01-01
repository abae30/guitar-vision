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
const TOP = 42, HIGH = 184;  // room for bend arrows above the lines
const rowY = string => TOP + (5 - string) * 25;  // high e on top, like printed tab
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
  if (c.ready && c.asked) return [`${c.asked} ${c.asked === 1 ? "question" : "questions"} from the tab`, false];
  if (c.ready) return [c.checked ? `${c.checked} of ${c.notes} notes checked` : `${c.notes} notes, none checked`, false];
  return c.proxy && !c.neck ? ["Show it where the neck is", true] : ["Not processed yet", false];
}

function drawLibrary() {
  $("hello").textContent = library.clips.length ? "Pick a clip on the left, record one, or add a video." : "Record something or add a video to start.";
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
  $("skills").replaceChildren(...skills(r));
  $("training").textContent = job.error ? "Training stopped: " + job.error
    : busy ? job.stage + (job.fraction ? ` ${Math.round(job.fraction * 100)}%` : "...") : job.done ? "Training finished." : "";
}

/** What it knows about each technique, and what it still needs. */
function skills(r) {
  const t = r?.techniques;
  if (!t) return [];
  const line = (name, k) => {
    const got = t.use ? k.learned : k.rules, wrong = t.use ? k.learned_wrong : k.rules_wrong;
    return el("li", {}, el("b", {textContent: name}), !k.marked ? "none marked yet" : `finds ${got} of ${k.marked}` + (wrong ? `, ${wrong} wrong` : "")
      + (k.clips < 3 ? `. Mark some in ${3 - k.clips} more ${k.clips === 2 ? "clip" : "clips"}` : ""));
  };
  return [line("Hammer-ons, pull-offs", t.joined), line("Slides", t.slides), line("Bends", t.bends),
    el("li", {}, el("b", {textContent: "Missed notes"}), r.missed ? `${r.missed} were only faint` + (r.use_rescue ? `, finds ${r.missed_found}` : ", cannot find them reliably yet") : "none it could have heard")];
}

async function refresh() {
  if (recording) return;  // it needs the computer to itself, and a reload would end it
  try { library = await api("library"); } catch { return setSaved("The app is not running. Start it again in the terminal.", true); }
  build ??= library.build;
  if (library.build !== build && !unsaved) return location.reload();  // the app was updated and restarted
  $("outdated").hidden = !library.outdated;
  drawLibrary();
  const now = library.clips.find(c => c.name === open);
  if (open && !now) {
    showOnly("welcome");
    if (open === recorded) $("hello").textContent = `The video of \u201c${open}\u201d could not be finished. Its tab is under Recordings.`;
  }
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
  showOnly("editor"); working(true); showFilled();
  $("title").textContent = name;
  if (!sameVideo) { video.src = "/api/video/" + encodeURIComponent(name); video.dataset.clip = name; }
  setSaved("");
  drawTab();
  if (!keepPlace) pick(notes.find(n => n.why) || notes.find(n => !n.checked) || notes[0], false); else pick(nearest(at), false, false);
  track = null;
  loadRhythm();
  const frames = await api("frames/" + encodeURIComponent(name));
  if (ticket === loading) track = frames;
}

// ---------- recording, with the recorder of the main page on top of this one
let recording = false, recorded = null;
$("record").onclick = () => {
  if (recording) return;
  recording = true; snippet = null; video.pause();
  $("recorder").replaceChildren(el("iframe", {src: "/?record", title: "Record", allow: "autoplay"}));
  $("recorder").showModal();
};
$("recorder").oncancel = e => e.preventDefault();  // Escape must not end a recording
addEventListener("message", async e => {
  // Not compared with the frame's window: in the Mac app those are never equal.
  if (!recording || e.origin !== location.origin || e.data?.recorded === undefined) return;
  recording = false; recorded = e.data.recorded;
  $("recorder").close(); $("recorder").replaceChildren(); document.activeElement?.blur();
  await refresh();
  if (recorded) openClip(recorded);
});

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
  const body = {reviewed_until: reviewedUntil(), removed: structuredClone(removed),
    notes: notes.filter(n => n.checked).map(({time, string, fret, origin, how, by}) => ({time, string, fret, origin, how: how || "", by})),
    asked: notes.filter(n => !n.checked && n.why).map(({time, string, fret, origin, how, why, tab}) => ({time, string, fret, origin, how: how || "", why, tab}))};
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
/** A person has decided about this note. */
function decide(n, more = {}) { Object.assign(n, more, {checked: true}); delete n.why; delete n.tab; delete n.by; }
function place(p) {
  if (!picked) return;
  edit(() => decide(picked, {string: p.string, fret: p.fret, how: picked.how === "n" && !HARMONICS.includes(p.fret) ? "" : picked.how}));
  pluck(midi(picked));
}
/** The note a hammer-on, pull-off or slide starts from. */
const from = n => notes.slice(0, notes.indexOf(n)).findLast(o => o.string === n.string && o.time < n.time && n.time - o.time <= 1.5);
function setHow(how) {
  if (!picked) return;
  const start = from(picked);
  if ((how === "h" || how === "p") && start && start.fret !== picked.fret) how = picked.fret > start.fret ? "h" : "p";
  if ((picked.how || "") !== how || !picked.checked) edit(() => decide(picked, {how}));
}
const toggleHow = how => setHow((picked?.how || "") === how ? "" : how);
/** Other places in the clip with the same move, played differently according to the tab. */
function alike(n) {
  const start = n && from(n);
  if (!start || !["", "h", "p", "s"].includes(n.how || "")) return [];
  return notes.filter(o => { const b = o !== n && o.string === n.string && o.fret === n.fret && (o.how || "") !== (n.how || "") && from(o); return b && b.fret === start.fret && o.time - b.time < 0.6; });
}
$("alike").onclick = () => { const all = alike(picked), how = picked.how || ""; edit(() => { for (const n of all) { n.how = how; if (n.checked) delete n.by; } }); };
/** What to look at next: questions a tab left first. */
function following(at) {
  const later = notes.slice(at + 1);
  return later.find(n => n.why) || notes.find(n => n.why) || later.find(n => !n.checked) || notes[at + 1];
}
function correct() {
  if (!picked) return;
  if (!picked.checked) edit(() => decide(picked));
  const next = following(notes.indexOf(picked));
  if (next) pick(next);
}
function asTab() {
  if (!picked?.tab) return;
  edit(() => decide(picked, picked.tab));
  const next = following(notes.indexOf(picked));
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
  if (notes.length) pick(notes.some(n => n.why) ? following(at - 1) : notes[Math.min(at, notes.length - 1)]);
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
  edit(() => { decide(picked); const add = {time: picked.time, ...other, checked: true, origin: null}; notes.push(add); picked = add; });
  pluck(midi(picked));
}
function allCorrect() {
  const until = video.currentTime + 0.02;
  const all = notes.filter(n => !n.checked && !n.why && n.time <= until);  // questions want an answer each
  if (all.length) edit(() => all.forEach(n => decide(n)));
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
    sheetData = r.score; drawSheet();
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

// ---------- the tab as it is written
const sheet = new Score($("score"));
let sheetData = null;
const same = (a, b) => a.string === b.string && Math.abs(a.id - b.time) < 0.002;
function drawSheet() {
  if (!sheetData) return;
  const known = new Map(notes.map(n => [`${n.string}|${n.time.toFixed(3)}`, n]));
  for (const c of sheetData.bars.flat()) for (const w of c.notes || []) {
    if (c.tied) continue;
    const n = w.id === undefined ? null : known.get(`${w.string}|${w.id.toFixed(3)}`);
    w.mark = [n && !n.checked ? n.why ? "asked" : "unchecked" : "", n && n === picked ? "picked" : ""].filter(Boolean).join(" ") || undefined;
  }
  sheet.set(sheetData);
  $("page-empty").hidden = notes.length > 0; $("page-empty").textContent = "No notes yet.";
}
$("score").onclick = e => {
  const w = sheet.noteAt(e.clientX, e.clientY), n = w && w.id !== undefined && notes.find(n => same(w, n));
  if (n) pick(n);
};
/** Keep a row of the page in view. */
function inView(row) {
  const page = $("page");
  if (!row) return;
  const top = row.offsetTop, seen = top >= page.scrollTop && top + row.offsetHeight <= page.scrollTop + page.clientHeight;
  if (!seen) page.scrollTop = Math.max(top - 20, 0);
}

// ---------- filling in from a tab
let lastTab = null;  // {file, filename, tracks, track}, to try another track of the same file
function showFilled() {
  const asked = notes.filter(n => n.why).length;
  $("from-tab").hidden = !clip?.from_tab;
  const said = lastTab?.clip === open ? lastTab : null;
  $("from-tab-text").textContent = (asked ? `${asked} ${asked === 1 ? "place needs" : "places need"} a look: the tab and the recording differ there.` : "Nothing left to look at where the tab was played.")
    + (said?.agreed ? ` ${said.agreed} notes were checked for you.` : "") + (said?.warning ? " " + said.warning : "");
  $("next-question").hidden = !asked;
  $("track-box").hidden = !(said?.tracks.length > 1);
  if (said) { $("track").replaceChildren(...said.tracks.map((t, i) => el("option", {value: i, textContent: t}))); $("track").value = said.track; }
}
const encode = file => new Promise((done, failed) => {
  const reader = new FileReader();
  reader.onload = () => done(reader.result.slice(reader.result.indexOf(",") + 1)); reader.onerror = () => failed(new Error("that file could not be read"));
  reader.readAsDataURL(file);
});
async function fill(tab, track) {
  const name = open;
  await saving;
  const reply = await api("fill/" + encodeURIComponent(name), {file: tab.file, filename: tab.filename, track});
  lastTab = {...tab, ...reply, clip: name};
  if (name === open) await loadClip(name);
}
const tabReady = () => { $("tab-go").disabled = !$("tab-file").files.length && !$("tab-paste").value.trim(); };
$("know-tab").onclick = () => {
  $("tab-file").value = ""; $("tab-paste").value = ""; $("tab-error").textContent = ""; $("tab-chosen").textContent = "Choose a Guitar Pro file";
  video.pause(); tabReady(); $("tab-dialog").showModal();
};
$("tab-file").onchange = () => { $("tab-chosen").textContent = $("tab-file").files[0]?.name || "Choose a Guitar Pro file"; tabReady(); };
$("tab-paste").oninput = tabReady;
$("tab-dialog").onclose = () => setTimeout(() => document.activeElement?.blur());  // or the button it came from swallows the keys
$("tab-dialog").ondragover = e => { e.preventDefault(); e.stopPropagation(); };
$("tab-dialog").ondrop = e => { e.preventDefault(); e.stopPropagation(); dragDepth = 0; document.body.classList.remove("dropping"); if (e.dataTransfer.files.length) { $("tab-file").files = e.dataTransfer.files; $("tab-file").onchange(); } };
$("tab-go").onclick = async () => {
  $("tab-go").disabled = true; $("tab-error").textContent = "";
  try {
    const file = $("tab-file").files[0] || new Blob([$("tab-paste").value]);
    await fill({file: await encode(file), filename: file.name || ""});
    $("tab-dialog").close();
  } catch (error) { $("tab-error").textContent = "Not filled in: " + error.message + "."; }
  tabReady();
};
$("track").onchange = async e => { e.target.blur(); try { await fill(lastTab, Number(e.target.value)); } catch (error) { setSaved(error.message, true); showFilled(); } };
$("next-question").onclick = () => { const n = following(picked ? notes.indexOf(picked) : -1); if (n) pick(n); };
$("unfill").onclick = async () => {
  if (!confirm("Take out everything the tab filled in? What you checked yourself stays.")) return;
  try { await saving; await api("unfill/" + encodeURIComponent(open), {}); lastTab = null; loadClip(open, true); } catch (error) { setSaved(error.message, true); }
};

// ---------- choosing notes and playing
function nearest(time) {
  return notes.reduce((best, n) => !best || Math.abs(n.time - time) < Math.abs(best.time - time) ? n : best, null);
}
function pick(n, play = true, seek = true) {
  picked = n || null;
  if (picked && seek) {
    if (play) hear(); else { snippet = null; video.pause(); video.currentTime = picked.time + 0.05; }
  }
  showPicked(); center(); inView(picked && sheet.rowOf(w => same(w, picked)));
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
video.onplay = video.onpause = () => { $("play").textContent = video.paused ? "Play" : "Pause"; $("big-play").classList.toggle("playing", !video.paused); $("big-play").setAttribute("aria-label", video.paused ? "Play" : "Pause"); };
$("big-play").onclick = e => { e.currentTarget.blur(); togglePlay(); };

let sound = null;
function pluck(m) {
  if (!sound) try { sound = new AudioContext(); } catch { return; }
  sound.resume();
  const now = sound.currentTime, gain = sound.createGain(), tone = sound.createOscillator();
  tone.type = "triangle"; tone.frequency.value = 440 * 2 ** ((m - 69) / 12);
  gain.gain.setValueAtTime(0.25, now); gain.gain.exponentialRampToValueAtTime(0.001, now + 0.6);
  tone.connect(gain).connect(sound.destination); tone.start(now); tone.stop(now + 0.6);
}

// ---------- techniques, coded as in techniques.py and written as on the page
const HOW = {"": "picked", s: "slid to", h: "hammered on", p: "pulled off", b1: "bent \u00bd", b2: "bent full", b3: "bent 1\u00bd",
  r1: "bent \u00bd and back down", r2: "bent full and back down", r3: "bent 1\u00bd and back down", n: "as a harmonic"};
const HARMONICS = [12, 19, 24];
const AMOUNT = {1: "\u00bd", 2: "full", 3: "1\u00bd"};
const bent = n => /^[br]/.test(n?.how || "");
for (const [how, text] of [["", "Picked"], ["h", "Hammer-on"], ["p", "Pull-off"], ["s", "Slide"], ["b", "Bend"], ["n", "Harmonic"]])
  $("how").append(el("button", {textContent: text, onclick: () => setHow(how === "b" ? (bent(picked) ? picked.how : "b2") : how)}));
for (const n of [1, 2, 3]) $("amount").append(el("button", {textContent: AMOUNT[n], onclick: () => setHow(picked.how[0] + n)}));
$("release").onchange = e => { setHow((e.target.checked ? "r" : "b") + picked.how[1]); e.target.blur(); };
/** Bends, slides, hammer-ons and pull-offs along the time line, as on the page. */
function signs() {
  const out = [];
  for (const n of notes) {
    if (!n.how || n.how === "n") continue;
    const x = n.time * zoom, y = rowY(n.string), start = from(n), left = start && start.fret !== n.fret ? start.time * zoom : null;
    if (n.how === "s") {
      const d = left !== null && start.fret > n.fret ? -5 : 5;
      out.push(`<path class="slide" d="M${left === null ? x - 22 : Math.min(left + 11, x - 14)} ${y + d}L${x - 11} ${y - d}"/>`);
    } else if (bent(n)) {
      const a = x + 11, b = a + 12, tip = TOP - 20;
      out.push(`<path class="bend" d="M${a} ${y - 3}Q${b} ${y - 3} ${b} ${tip + 6}"/><path class="tip" d="M${b} ${tip}l-3.5 7h7z"/><text class="amount" x="${b}" y="${tip - 4}">${AMOUNT[n.how[1]]}</text>`);
      if (n.how[0] === "r") out.push(`<path class="bend" d="M${b} ${tip}Q${b + 13} ${tip} ${b + 13} ${TOP - 8}"/><path class="tip" d="M${b + 13} ${TOP - 2}l-3.5 -7h7z"/>`);
    } else {
      const l = left === null ? x - 24 : left;
      out.push(`<path class="arc" d="M${l} ${y - 12}Q${(l + x) / 2} ${y - 22} ${x} ${y - 12}"/><text class="amount" x="${(l + x) / 2}" y="${y - 19}">${n.how.toUpperCase()}</text>`);
    }
  }
  return out.join("");
}

// ---------- the tab
function drawTab() {
  strip.style.width = clip.duration * zoom + "px";
  strip.replaceChildren(...STRINGS.map((_, s) => { const w = el("div", {className: "wire"}); w.style.top = rowY(s) + "px"; return w; }),
    ...beats.map((t, i) => { const b = el("div", {className: i % 4 ? "beat" : "beat bar"}); b.style.left = t * zoom + "px"; return b; }),
    ...notes.map(n => {
      const e = el("div", {className: "note", textContent: (n.how === "n" ? "\u25c7" : "") + n.fret, title: HOW[n.how || ""]});
      e.style.left = n.time * zoom + "px"; e.style.top = rowY(n.string) + "px";
      e.onpointerdown = ev => dragNote(ev, n, e);
      n.view = undefined; views.set(n, e);
      return e;
    }));
  const over = document.createElement("div");
  over.className = "signs score"; over.innerHTML = `<svg width="${clip.duration * zoom}" height="${HIGH}">${signs()}</svg>`;
  strip.append(over);
  colourNotes(); drawWave(); showFilled();
  const done = notes.filter(n => n.checked).length;
  $("count").textContent = `${done} of ${notes.length} notes checked`;
}
const views = new WeakMap();
function colourNotes() {
  for (const n of notes) {
    const list = views.get(n)?.classList;
    if (!list) continue;
    list.toggle("checked", n.checked); list.toggle("picked", n === picked);
    list.toggle("asked", !n.checked && Boolean(n.why));
  }
}
function drawWave() {
  if (!clip?.peaks) return;
  const w = tab.clientWidth, h = HIGH, ratio = devicePixelRatio || 1;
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
    edit(() => decide(n, {time: Math.round(time * 1000) / 1000, ...places(midi(n)).find(p => p.string === string)}));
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
  colourNotes(); drawSheet();
  for (const id of ["right", "false", "octave", "below", "replay"]) $(id).disabled = !picked;
  const how = picked?.how || "", others = alike(picked);
  [...$("how").children].forEach((b, i) => { b.disabled = !picked || i === 5 && !HARMONICS.includes(picked.fret); b.setAttribute("aria-pressed", Boolean(picked) && ["", "h", "p", "s", "b", "n"][i] === (bent(picked) ? "b" : how)); });
  $("bend-box").hidden = !bent(picked); $("release").checked = how[0] === "r";
  [...$("amount").children].forEach((b, i) => b.setAttribute("aria-pressed", bent(picked) && how[1] === String(i + 1)));
  $("alike").hidden = !others.length || !picked.checked;
  if (others.length) $("alike").textContent = `Do the same for ${others.length} more from fret ${from(picked).fret} to ${picked.fret}`;
  $("as-tab").hidden = !picked?.tab; $("right").textContent = picked?.tab ? "As it was heard" : picked?.why ? "Yes" : "Correct"; $("false").textContent = picked?.why && !picked.tab && picked.why !== "place" ? "No" : "Not a real note";
  $("undo").disabled = !past.length; $("redo").disabled = !future.length;
  for (const {string, fret, b} of cells) {
    const same = picked && TUNING[string] + fret === midi(picked);
    b.className = !picked ? "" : same && string === picked.string ? "here" : same ? "same" : "";
  }
  $("question").textContent = picked ? ask(picked) : "Click a note in the tab to check it.";
}
const onString = n => (n.fret ? `fret ${n.fret}` : "open") + ` on the ${n.string === 5 ? "high e" : n.string === 0 ? "low E" : STRINGS[n.string]} string`;
const played = n => `${onString(n)}, ${HOW[n.how || ""]}`;
function ask(n) {
  if (n.why === "unheard") return `The tab has ${played(n)}, here. I could not hear it. Did you play it?`;
  if (n.why === "extra") return `I heard ${played(n)}, but the tab does not have it. Did you play it?`;
  if (n.why === "differs") return `The tab has ${played(n.tab)}. It sounded like ${onString(n)}. Which was it?`;
  if (n.why === "place") return `The tab has ${played(n)}, but your hand looked further away. Did you play it there?`;
  return `${pitch(midi(n))}: ${played(n)}.` + (n.checked ? n.by === "tab" ? " Checked with the tab." : " Checked." : " Is that right?");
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
      if (now !== lastTime) { const row = sheet.cursor(now); if (!video.paused && !snippet) inView(row); }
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
  showOnly("editor"); working(false); $("from-tab").hidden = true;
  $("title").textContent = name; $("count").textContent = "";
  setSaved("");
  if (video.dataset.clip !== name) { video.src = "/api/video/" + encodeURIComponent(name); video.dataset.clip = name; }
  const length = () => { $("mark-time").max = Math.max(video.duration - 0.1, 0); $("mark-time").value = video.currentTime; };
  if (video.readyState) length(); else video.addEventListener("loadedmetadata", length, {once: true});
  askMark();
}
function stopMarking() {
  marking = null; working(true);
}
/** Show the parts for checking notes, or the ones for marking the neck. */
function working(on) {
  editor.classList.toggle("marking", !on); $("marking").hidden = on;
  for (const id of ["review", "panel", "page", "know-tab", "fix-neck"]) $(id).hidden = !on;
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
  Enter: correct, t: asTab, x: notReal, Delete: notReal, Backspace: notReal, o: () => addOctave(12), O: () => addOctave(-12), a: addNote, r: hear, s: () => setRate(RATES[(RATES.indexOf(rate) + 1) % RATES.length]),
  h: () => toggleHow("h"), p: () => toggleHow("p"), l: () => toggleHow("s"), b: () => toggleHow("b2"), B: () => toggleHow("r2"),
  z: () => restore(past, future), Z: () => restore(future, past),
};
addEventListener("keydown", e => {
  if (!clip?.notes || marking || editor.hidden || e.altKey || document.querySelector("dialog[open]")) return;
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
