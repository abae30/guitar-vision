"use strict";
// The app: a list of recordings, one recording, and playing live.
{
const {spot, through, drawGrid, dot, fretX, boardWidth} = window.board;
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const enc = encodeURIComponent;
const saved = new Score($("tab")), live = new Score(el("div"), {live: true});
$("tab").after(live.host);
const again = new Score(el("div"), {live: true});  // a saved tab, written once more as the video plays
$("tab").after(again.host);
const picture = $("picture"), paper = $("paper"), video = $("video");

// The workshop shows this page on top of itself to record. It only records then, and says how it went.
const embedded = parent !== window && new URLSearchParams(location.search).has("record");
document.body.classList.toggle("embedded", embedded);
const report = clip => parent.postMessage({recorded: clip}, location.origin);  // null: nothing was recorded
let known = {recordings: []}, build = null, open = null, shown = null, peeking = false, running = false;

async function api(path, body) {
  const response = await fetch("/api/" + path, body === undefined ? {} : {method: "POST", body: JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "something went wrong");
  return data;
}
function ask(text, yes) {
  $("ask-text").textContent = text; $("ask-yes").textContent = yes; $("ask").returnValue = ""; $("ask").showModal();
  return new Promise(done => $("ask").addEventListener("close", () => done($("ask").returnValue === "yes"), {once: true}));
}
function say(text, bad = false) { $("state").textContent = text; $("state").className = bad ? "bad" : ""; }
const minutes = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
addEventListener("click", e => { if (e.target.closest(".menu button, .menu a")) e.target.closest(".menu").open = false; });
const ICON = Object.fromEntries(["play", "pause"].map(id => [id, $(id).innerHTML]));
const ringed = (button, on) => button.setAttribute("aria-pressed", Boolean(on));
addEventListener("pointerdown", e => { for (const menu of document.querySelectorAll(".menu[open]")) if (!menu.contains(e.target)) menu.open = false; });

// ---------- recordings
async function refresh() {
  try { known = await api("recordings"); } catch { return say("Guitar Vision has stopped. Open it again.", true); }
  build ??= known.build;
  if (known.build !== build && !running) return location.reload();
  $("outdated").hidden = !known.outdated;
  if (!$("home").hidden) drawList();
  if (open && !running) await follow();
}
(async function poll() {
  if (!running) await refresh();
  const busy = known.recordings.some(r => r.finishing || r.job?.stage);
  setTimeout(poll, busy ? 700 : 3000);
})();

let renaming = null, listed = "";
function drawList() {
  if (renaming) return;
  const text = JSON.stringify(known.recordings);
  if (text === listed) return;  // leave the focus where it is
  listed = text;
  $("none").hidden = known.recordings.length > 0;
  $("list").replaceChildren(...known.recordings.map(r => {
    const when = new Date(r.recorded).toLocaleString(undefined, {day: "numeric", month: "short", hour: "numeric", minute: "2-digit"});
    const about = r.job?.stage ? `${r.job.stage}...` : r.ready ? r.chords.slice(0, 8).join("  ") : "Not analysed yet. Open it in the workshop.";
    const row = el("li", {},
      el("button", {className: "open", onclick: () => r.ready ? go(r.name) : location.assign("/workshop#" + enc(r.name))},
        el("b", {textContent: r.name}), el("span", {className: "side", textContent: minutes(r.length)}),
        el("span", {className: r.ready && !r.job ? "chords" : "", textContent: about}), el("span", {className: "side", textContent: when})),
      el("details", {className: "menu"}, el("summary", {innerHTML: $("bar").querySelector("summary").innerHTML, ariaLabel: `More for ${r.name}`}), el("div", {},
        ...r.video && !r.finishing ? [el("a", {textContent: "Download video", href: "/api/download/" + enc(r.name), download: ""})] : [],
        el("button", {textContent: "Rename", onclick: () => renameRow(row, r.name)}),
        el("button", {className: "danger", textContent: "Remove", onclick: () => remove(r.name)}))));
    return row;
  }));
}
function renameRow(row, name) {
  const input = el("input", {value: name, maxLength: 80});
  input.setAttribute("aria-label", "New name"); renaming = name;
  let over = false;
  const finish = async keep => {
    if (over) return;
    over = true;
    const to = input.value.trim();
    if (keep && to && to !== name) try { await api("rename/" + enc(name), {to}); } catch (error) { await ask(`Not renamed: ${error.message}.`, "OK"); }
    renaming = null; listed = ""; refresh();
  };
  input.onkeydown = e => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); };
  input.onblur = () => finish(true);
  row.replaceChildren(input); input.focus(); input.select();
}
async function remove(name) {
  if (!await ask(`Remove \u201c${name}\u201d? Its files move to the \u201cremoved\u201d folder in the project, so you can get them back.`, "Remove")) return;
  try { if (open === name) { video.removeAttribute("src"); video.load(); } await api("remove/" + enc(name), {}); if (open) go(null); else refresh(); }
  catch (error) { if (open) say(error.message, true); else ask(`Not removed: ${error.message}.`, "OK"); }
}

// ---------- where we are
const go = name => { location.hash = name ? enc(name) : ""; };
function route() {
  if (running) return;
  open = decodeURIComponent(location.hash.slice(1)) || null; shown = null; peeking = false;
  stopFixing(); traced = null; requested = false; drawOverlay(); hush(); video.pause(); video.removeAttribute("src"); delete video.dataset.name; video.load();
  $("home").hidden = Boolean(open); $("desk").hidden = !open; $("download").hidden = true;
  if (!open) { document.title = "Guitar Vision"; listed = ""; drawList(); return refresh(); }
  layout(false); say(""); saved.set({columns: []}); saved.cursor(undefined); rewrite(); again.set({columns: []}); again.cursor(undefined); following = true; paper.scrollTop = 0; $("empty").hidden = true;
  load();
}
addEventListener("hashchange", route);
function layout(playing, name) {
  document.title = playing ? "Recording" : open;
  $("home").hidden = true; $("desk").hidden = false;
  $("controls").hidden = !playing; $("player").hidden = playing; $("saved-tools").hidden = playing; $("back").hidden = playing; $("changes").hidden = true;
  picture.hidden = !playing; video.hidden = playing; $("mirror-box").hidden = !playing; live.host.hidden = !playing; showTab(playing);
  $("name").disabled = playing; $("name").textContent = playing ? name : open; nameForm(false); $("side-text").textContent = ""; $("latest").hidden = true; $("count-in").hidden = true;
}
$("back").onclick = () => go(null);

// ---------- one recording
let version = null;
async function load() {
  const name = open;
  let data;
  try { data = await api(`tab/${enc(name)}${peeking ? "" : "?new=1"}`); } catch (error) { if (name === open) say(error.message, true); return; }
  if (name !== open || running) return;
  if (!data.ready) return location.replace("/workshop#" + enc(name));
  shown = data; version = known.version; hush(); saved.set(data.score); arrange(data.score); rewrite(); showAt(video.currentTime);
  $("empty").hidden = data.notes > 0; $("empty").textContent = "No notes were heard in this recording.";
  $("with-bars").setAttribute("aria-pressed", data.beat === "bars"); $("without-bars").setAttribute("aria-pressed", data.beat === "free");
  $("tempo-box").hidden = data.beat !== "bars"; $("tempo").value = data.set ? Math.round(data.set) : data.tempo;
  $("check").hidden = !data.live; $("go-back").hidden = !data.earlier; $("workshop").href = "/workshop#" + enc(name);
  const c = data.changes, count = c && c.added + c.moved + c.gone;
  $("changes").hidden = !c;
  if (c) {
    const parts = [[c.added, "added"], [c.moved, "changed"], [c.gone, "removed"]].filter(p => p[0]).map(p => p.join(" "));
    $("changes-text").textContent = count ? `The second look differs in ${count} ${count === 1 ? "note" : "notes"}: ${parts.join(", ")}.` : "The second look found exactly the same notes.";
    $("legend").hidden = !count || peeking; $("peek").hidden = $("reject").hidden = !count; $("accept").textContent = count ? "Use the new tab" : "OK";
    $("peek").setAttribute("aria-pressed", peeking);
  }
  follow();
}
/** Keep up with what is still being worked on for the open recording. */
async function follow() {
  const r = known.recordings.find(r => r.name === open);
  if (!r) return;
  if (shown && version !== known.version && !r.job) return load();
  const job = r.job, checking = Boolean(job?.stage);
  if (!fix || job?.error) say(job?.error || (checking ? `${requested && !r.traced ? "Getting the fret lines ready" : "Double-checking"}: ${job.stage.toLowerCase()}${job.fraction ? ` ${Math.round(job.fraction * 100)}%` : ""}` : ""), Boolean(job?.error));
  $("check").disabled = checking || r.finishing || !r.video || Boolean(shown?.changes);
  const ready = r.video && !r.finishing;
  if (growing && ready) await trace(r);
  $("download").hidden = !ready; $("download").href = "/api/download/" + enc(open);
  $("play").disabled = $("scrub").disabled = !ready; $("fix").disabled = !ready || checking;
  if (!fix) $("side-text").textContent = ready ? (growing && requested && !r.traced && !job ? "The neck could not be found, so there are no lines to show. Press \u201cFix fret lines\u201d." : "") : r.finishing ? "Finishing the video. The tab is ready." : "This recording has no video.";
  if (ready && video.dataset.name !== open) { video.dataset.name = open; video.src = "/api/video/" + enc(open); }
}
async function act(path, body = {}) { try { await api(`${path}/${enc(open)}`, body); peeking = false; await refresh(); await load(); } catch (error) { say(error.message, true); } }
$("with-bars").onclick = () => act("beat", {beat: "bars"}); $("without-bars").onclick = () => act("beat", {beat: "free"});
$("tempo").onchange = e => act("beat", {beat: "bars", tempo: Number(e.target.value) || null});
$("check").onclick = () => act("check"); $("accept").onclick = () => act("check-keep"); $("reject").onclick = () => act("check-drop"); $("go-back").onclick = () => act("go-back");
$("peek").onclick = () => { peeking = !peeking; load(); };
$("remove").onclick = () => remove(open);
function nameForm(on) {
  $("name-form").hidden = !on; $("name").hidden = on;
  if (on) { $("new-name").value = open; $("new-name").focus(); $("new-name").select(); }
}
async function rename() {
  if ($("name-form").hidden) return;
  const to = $("new-name").value.trim(), old = open;
  nameForm(false);
  if (!to || to === old) return;
  try { const reply = await api("rename/" + enc(old), {to}); history.replaceState(null, "", "#" + enc(reply.name)); route(); }
  catch (error) { say("Not renamed: " + error.message, true); }
}
$("name").onclick = () => nameForm(true); $("new-name").onblur = rename;
$("name-form").onsubmit = e => { e.preventDefault(); rename(); };
$("new-name").onkeydown = e => { if (e.key === "Escape") nameForm(false); };

// ---------- the divider
function setSide(share) {
  share = Math.min(Math.max(share, 0.12), 0.75);
  document.documentElement.style.setProperty("--side", `${(share * 100).toFixed(1)}%`); localStorage.setItem("side", share);
  $("divider").setAttribute("aria-valuenow", Math.round(share * 100));
}
setSide(Number(localStorage.getItem("side")) || 0.38);
$("divider").onpointerdown = e => { $("divider").setPointerCapture(e.pointerId); $("divider").classList.add("moving"); e.preventDefault(); };
$("divider").onpointermove = e => { if ($("divider").classList.contains("moving")) { const box = $("split").getBoundingClientRect(); setSide((e.clientX - box.left) / box.width); } };
$("divider").onpointerup = $("divider").onpointercancel = () => $("divider").classList.remove("moving");
$("divider").onkeydown = e => { const by = {ArrowLeft: -0.04, ArrowRight: 0.04}[e.key]; if (by) { setSide(Number(localStorage.getItem("side")) + by); e.preventDefault(); } };

// ---------- hearing a recording
let notes = [], clicks = [], hearTab = localStorage.getItem("hear") === "tab", smooth = 0, smoothAt = 0, sent = 0;
/** What to pluck and when, and the beats, from the tab on the page. */
function arrange(score) {
  const found = score.columns || score.bars.flat().filter(c => c.time !== undefined);
  notes = found.flatMap(c => c.notes.filter(n => n.mark !== "gone").map(n => ({...n, time: c.time})));
  const next = new Map();
  for (const n of notes.toReversed()) { n.length = (next.get(n.string) ?? n.time + 1.5) - n.time; next.set(n.string, n.time); }
  clicks = score.bars && score.beats?.length ? Array.from({length: score.bars.length * 4}, (_, i) => ({time: saved.timeOf(i * 4), first: i % 4 === 0})) : [];
  $("click-saved").hidden = !clicks.length;
}
function hush() { sound.silence(); sent = null; }
function hearing() {
  video.muted = hearTab;
  $("hear-tab").setAttribute("aria-pressed", hearTab); $("hear-video").setAttribute("aria-pressed", !hearTab);
}
for (const [id, value] of [["hear-tab", true], ["hear-video", false]]) $(id).onclick = () => { hearTab = value; localStorage.setItem("hear", value ? "tab" : "video"); hush(); hearing(); };
hearing();
$("click-saved").onclick = e => { ringed($("click-saved"), $("click-saved").getAttribute("aria-pressed") !== "true"); hush(); };
async function toggle() {
  if (running || fix || $("play").disabled) return;
  sound.wake();
  if (!video.paused) return video.pause();
  if (video.ended) video.currentTime = 0;
  following = true;
  try { await video.play(); } catch (error) { if (error.name !== "AbortError") say("The video could not be played.", true); }
}
$("play").onclick = video.onclick = toggle;
video.onplay = video.onpause = () => {
  $("play").innerHTML = video.paused ? ICON.play : ICON.pause; $("play").setAttribute("aria-label", video.paused ? "Play" : "Pause");
  smooth = video.currentTime; smoothAt = performance.now(); hush();
  if (!video.paused) requestAnimationFrame(playback); else showAt(video.currentTime);
};
video.onloadedmetadata = () => { $("scrub").max = video.duration; $("length").textContent = minutes(video.duration); showAt(video.currentTime); };
video.onseeked = () => { smooth = video.currentTime; smoothAt = performance.now(); hush(); if (fix && !running) refreshFix(); else showAt(smooth); };
$("scrub").oninput = e => { following = true; video.currentTime = Number(e.target.value); showAt(Number(e.target.value)); };
function showAt(time) {
  if (running) return;
  $("scrub").value = time; $("at").textContent = minutes(time);
  if (growing) grow(time);
  drawOverlay(time);
  inView((growing ? again : saved).cursor(time));
}

// ---------- the tab, whole or as it was played
let growing = localStorage.getItem("shows") === "growing", written = -1;
const rewrite = () => { written = -1; };
function showTab(playing) {
  $("tab").hidden = playing || growing; again.host.hidden = playing || !growing;
  $("show-growing").setAttribute("aria-pressed", growing); $("show-whole").setAttribute("aria-pressed", !growing);
  if (!playing) $("mirror-box").hidden = !growing;
}
/** Write what has been played by this moment, the way it appeared while recording. */
function grow(time) {
  if (!shown?.score) return;
  const {bars, columns, tempo, beats} = shown.score, played = (c, bar) => (c.time ?? saved.timeOf(bar * 16 + c.step)) <= time + 0.03;
  const part = columns ? columns.filter(c => played(c)) : bars.map((cells, i) => cells.filter(c => played(c, i)));
  while (!columns && part.length && !part.at(-1).length) part.pop();
  const all = columns ? part : part.flat(), count = all.length;
  const fresh = time - 2, amber = all.filter(c => c.time >= fresh).length;  // the newest are amber, as while recording
  if (count === written && amber === ambered) return;
  if (count < written || written < 0) again.ahead = 0;  // went back: drop the bars that were ahead
  written = count; ambered = amber;
  again.set(columns ? {columns: part, fresh} : {bars: part, tempo, beats, fresh});
}
// ---------- the lines and dots on the video, as while recording
const overlay = $("overlay");
let traced = null, requested = false, ambered = 0;
/** Fetch where the neck and hand were in every picture, working it out first if nobody has. */
async function trace(r) {
  const name = open;
  try {
    if (!r.traced) {
      if (!requested && !r.job) { requested = true; await api("process/" + enc(name), {}); await refresh(); }
    } else if (traced?.name !== name || traced.version !== known.version) {
      traced = {name, version: known.version};
      const found = await api("frames/" + enc(name));
      if (traced?.name === name) { Object.assign(traced, found); drawOverlay(video.currentTime); }
    }
  } catch (error) { say(error.message, true); }
}
function drawOverlay(time = video.currentTime) {
  const on = growing && !running && !fix && traced?.name === open && Boolean(traced?.neck) && video.videoWidth > 0;
  overlay.hidden = !on;
  video.style.transform = growing && !running && mirrored() ? "scaleX(-1)" : "";
  if (!on) return;
  overlay.height = Math.round(overlay.width * video.videoHeight / video.videoWidth);  // also wipes it
  const i = Math.min(Math.max(Math.round(time * traced.fps), 0), traced.neck.length - 1), k = overlay.width / traced.width;
  const neck = traced.neck[i];
  if (!neck || neck.every((v, n) => v === (n % 4 ? 0 : 1))) return;  // not found yet at this moment
  const c = overlay.getContext("2d"), u = overlay.width / (overlay.clientWidth || overlay.width);
  const h = flip(neck.map((v, n) => n < 6 ? v * k : v)), fingers = traced.fingers[i];
  drawGrid(c, h, u);
  c.lineWidth = 2.5 * u;
  if (fingers) for (let f = 0; f < 8; f += 2) dot(c, through(h, [fingers[f], fingers[f + 1]]), 6 * u, null, "#ff9f0a");
  for (const n of notes) if (time >= n.time && time - n.time < Math.min(n.length + 0.25, 0.8)) dot(c, through(h, spot(n)), 12 * u, "#c8281b", "#fff", n.fret);
}
for (const [id, value] of [["show-growing", true], ["show-whole", false]]) $(id).onclick = () => {
  growing = value; localStorage.setItem("shows", value ? "growing" : "whole"); rewrite(); showTab(false);
  following = true; row = null; paper.scrollTop = 0;
  listed = ""; const r = known.recordings.find(r => r.name === open);
  if (r) follow();
  requestAnimationFrame(() => showAt(video.currentTime));  // once it has been drawn at its width
};
function playback() {
  if (video.paused || running) return;
  requestAnimationFrame(playback);
  // The video says where it is only now and then, so the time in between is filled in.
  const now = performance.now();
  smooth += (now - smoothAt) / 1000 * video.playbackRate; smoothAt = now;
  const off = video.currentTime - smooth;
  if (Math.abs(off) > 0.12) { smooth = video.currentTime; hush(); } else smooth += off * 0.1;
  showAt(smooth);
  const from = sent ?? smooth - 0.03, to = smooth + 0.15;
  if (hearTab) for (const n of notes) if (n.time >= from && n.time < to) sound.pluck(n.time - smooth, n, n.length);
  if ($("click-saved").getAttribute("aria-pressed") === "true") for (const c of clicks) if (c.time >= from && c.time < to) sound.beat(c.time - smooth, c.first);
  sent = to;
}
$("tab").onclick = again.host.onclick = e => { const at = (growing ? again : saved).timeAt(e.clientX, e.clientY); if (at !== undefined && !$("play").disabled) { following = true; video.currentTime = at; showAt(at); } };
addEventListener("keydown", e => {
  if (e.key !== " " || running || $("desk").hidden || document.querySelector("dialog[open]") || e.target.closest("input:not([type=range]), select, button, summary, a")) return;
  e.preventDefault(); toggle();
});

/** Keep the row the line is on in view, unless the person is looking elsewhere. */
let following = true, row = null;
function inView(e) {
  if (!e) return;
  const top = e.offsetTop + e.offsetParent.offsetTop, moved = e !== row;
  row = e;
  const seen = top >= paper.scrollTop - 10 && top + e.offsetHeight <= paper.scrollTop + paper.clientHeight;
  if (following && !seen) paper.scrollTo({top: Math.max(top - 14, 0), behavior: moved ? "smooth" : "auto"});
  $("latest").hidden = following || seen;
}
for (const kind of ["wheel", "touchmove"]) paper.addEventListener(kind, () => { following = false; }, {passive: true});
$("latest").onclick = () => { following = true; const e = row; row = null; inView(e); };

// ---------- before playing
function setupSay(text, bad = false) { $("setup-text").textContent = text; $("setup-text").className = bad ? "bad" : ""; }
const pace = () => Math.min(Math.max(Math.round(Number($("pace").value)) || 90, 30), 300);
function showPace() {
  const on = $("with-tempo").checked;
  $("pace-box").hidden = $("tempo-text").hidden = !on;
  $("tempo-text").textContent = "You get a four-beat count-in, then the tab is written in 4/4 bars. Keep the metronome quieter than your guitar.";
}
$("with-tempo").checked = localStorage.getItem("beat") === "tempo"; $("pace").value = localStorage.getItem("pace") || 90;
$("with-tempo").onchange = showPace; showPace();
$("pace").onchange = () => { $("pace").value = pace(); };
$("slower").onclick = () => { $("pace").value = Math.max(pace() - 2, 30); }; $("faster").onclick = () => { $("pace").value = Math.min(pace() + 2, 300); };
$("try").onclick = () => { sound.wake(); sound.silence(); for (let i = 0; i < 4; i++) sound.beat(0.15 + i * 60 / pace(), i === 0); };
$("pace").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("start").click(); } };
// A recording cannot start without a name of its own.
let connected = false, first = false;
const taken = name => known.recordings.some(r => r.name.toLowerCase() === name.toLowerCase());
function checkName() {
  const name = $("take-name").value.trim(), wrong = !name ? "" : taken(name) ? `There is already a recording called \u201c${name}\u201d.`
    : /^[A-Za-z0-9][A-Za-z0-9 _.-]*$/.test(name) ? "" : "Use letters, numbers, spaces, - _ and . in the name, starting with a letter or number.";
  $("start").disabled = !connected || !name || Boolean(wrong);
  if (wrong || $("setup-text").dataset.about === "name") { setupSay(wrong, Boolean(wrong)); $("setup-text").dataset.about = wrong ? "name" : ""; }
}
$("take-name").oninput = checkName;
$("take-name").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("start").click(); } };
async function setup(problem) {
  if (!problem) $("take-name").value = "";
  $("setup").returnValue = ""; $("setup").showModal(); $("take-name").focus(); connected = false; $("start").disabled = true; $("setup-text").dataset.about = "";
  setupSay(problem || "Looking for cameras...", Boolean(problem));
  try {
    const found = await api("live/devices");
    for (const [id, names] of [["camera", found.cameras], ["microphone", found.microphones]]) {
      const last = localStorage.getItem("live-" + id) || localStorage.getItem({camera: "live-camera", microphone: "live-mic"}[id]);
      $(id).replaceChildren(...names.map(name => el("option", {value: name, textContent: name, selected: name === last})));
    }
    first = found.first;
    for (let waiting = found.waiting; waiting.text; waiting = await api("live/waiting")) {  // long only the first time ever
      setupSay(waiting.error ? `${waiting.error}. Check the internet connection, then open this again.` : waiting.text, Boolean(waiting.error));
      if (waiting.error || !$("setup").open) return;
      await new Promise(done => setTimeout(done, 700));
    }
    if (!problem) setupSay("");
    connected = found.cameras.length > 0 && found.microphones.length > 0;
    if (problem) return checkName();
    if (!connected) setupSay("No camera or microphone was found.", true);
    else setupSay(found.cameras.some(name => name.includes("iPhone")) ? "" : "Your iPhone is not showing up. Unlock it, keep it near the Mac with Wi-Fi and Bluetooth on, then open this again.");
    checkName();
  } catch (error) { setupSay(error.message, true); }
}
$("record").onclick = () => setup();
$("start").addEventListener("click", () => sound.wake());
$("setup").onclose = async () => {
  if ($("setup").returnValue !== "start") { if (embedded) report(null); return; }
  const name = $("take-name").value.trim(), camera = $("camera").value, microphone = $("microphone").value, tempo = $("with-tempo").checked ? pace() : null;
  localStorage.setItem("live-camera", camera); localStorage.setItem("live-microphone", microphone);
  localStorage.setItem("beat", tempo ? "tempo" : "free"); localStorage.setItem("pace", pace());
  try { await api("live/start", {camera, microphone, tempo, name, analyse: embedded}); } catch (error) { return setup(error.message); }
  play(tempo, name);
};

// ---------- playing
let info = {}, score = [], recent = [], clock = null, quietSince = 0, clicked = -Infinity;
const STATES = {starting: "Turning on the camera...", finding: "Looking for the neck...", saving: "Saving..."};

async function play(tempo, name) {
  running = true; info = {state: "starting"}; score = []; recent = []; clock = null; following = true; row = null; clicked = -Infinity; quietSince = performance.now();
  $("outdated").hidden = true; layout(true, name); stopFixing(); live.ahead = 0; live.cursor(undefined); live.set(tempo ? {bars: [], tempo, beats: []} : {columns: []}); paper.scrollTop = 0;
  $("pause").disabled = $("fix").disabled = true; $("stop").disabled = false; $("clock").textContent = "0:00"; $("click").hidden = !tempo; ringed($("click"), localStorage.getItem("clicking") !== "no");
  $("empty").hidden = false; $("empty").textContent = "Your tab appears here as you play.";
  const c = picture.getContext("2d"); c.fillStyle = "#000"; c.fillRect(0, 0, picture.width, picture.height);
  requestAnimationFrame(tick); const clicking = setInterval(clickAlong, 50);
  try { await watch(); } catch (error) { console.error(error); info = {state: "failed", error: "The connection to the app was lost."}; }
  running = false; clearInterval(clicking); sound.silence(); stopFixing();
  if (embedded && info.state !== "failed") return report(info.state === "saved" ? info.clip : null);
  if (info.state === "saved") {
    if (decodeURIComponent(location.hash.slice(1)) === info.clip) route(); else go(info.clip);
    return;
  }
  history.replaceState(null, "", "#"); route();
  if (info.state === "failed") setup(info.error || "The recording stopped.");
}
async function finish(keep) {
  $("pause").disabled = $("stop").disabled = true; sound.silence(); stopFixing();
  try { await api("live/stop", {keep}); } catch (error) { say(error.message, true); }
}
$("stop").onclick = () => finish(true);
$("discard").onclick = async () => { if (await ask("Throw this take away? Nothing of it is saved.", "Throw away") && running) finish(false); };
$("pause").onclick = async () => { $("pause").disabled = true; try { await api(info.paused ? "live/resume" : "live/pause", {}); } catch (error) { say(error.message, true); } };

// The stream is: length of the JSON, length of the picture, JSON, picture, and again.
async function watch() {
  const reader = (await fetch("/api/live/stream")).body.getReader();
  let waiting = [], have = 0;
  async function take(size) {
    while (have < size) {
      const {done, value} = await reader.read();
      if (done) return null;
      waiting.push(value); have += value.length;
    }
    const all = new Uint8Array(size);
    let at = 0;
    while (at < size) {
      const piece = waiting[0], part = piece.subarray(0, size - at);
      all.set(part, at); at += part.length;
      if (part.length === piece.length) waiting.shift(); else waiting[0] = piece.subarray(part.length);
    }
    have -= size;
    return all;
  }
  for (;;) {
    const head = await take(8);
    if (!head) return;
    const sizes = new DataView(head.buffer), text = await take(sizes.getUint32(0)), jpeg = await take(sizes.getUint32(4));
    if (!text || !jpeg) return;
    info = JSON.parse(new TextDecoder().decode(text));
    // The message that took the shortest way tells best how the two clocks relate.
    if (info.now) clock = Math.min(clock ?? Infinity, performance.now() / 1000 - info.now);
    if (info.score) write(info.score);
    if (info.recent) recent = info.recent;
    status();
    if (!jpeg.length || fix) continue;
    const image = await createImageBitmap(new Blob([jpeg], {type: "image/jpeg"}));
    drawPicture(image, info); image.close();
  }
}
function write({kind, from, new: fresh, fresh: since, tempo, beats}) {
  score = [...score.slice(0, from), ...fresh];
  live.set({[kind]: score, tempo, beats, fresh: since});
  $("empty").hidden = score.length > 0;
}

function status() {
  const quiet = performance.now() - quietSince > 6000;
  if (info.level > 0.02 || info.paused) quietSince = performance.now();
  $("level").value = info.level || 0;
  $("clock").textContent = minutes(info.length || 0);
  if (!$("stop").disabled) {
    $("pause").disabled = info.state !== "playing" || info.resuming || Boolean(fix);
    if ($("pause").dataset.shows !== String(info.paused)) {
      $("pause").dataset.shows = info.paused; $("pause").innerHTML = info.paused ? ICON.play : ICON.pause;
      $("pause").title = info.paused ? "Resume" : "Pause"; $("pause").setAttribute("aria-label", $("pause").title);
    }
  }
  if (info.width) $("fix").disabled = false;
  $("fix").classList.toggle("main", first && info.state === "finding");
  if (fix) return;
  const lost = info.state === "playing" && !info.neck && info.width;
  say(info.error || (info.state === "playing" && info.paused && !info.resuming ? "Paused. Nothing you play now is kept" : lost ? "Lost the neck. Hold it still for a moment..." : STATES[info.state] || ""), Boolean(info.error));
  $("side-text").textContent = info.state === "finding" && first ? "The app has not seen your guitar yet. Hold it as you will play, with the whole neck and the headstock in the picture, and press \u201cFix fret lines\u201d. It remembers it from then on."
    : info.state === "finding" ? "Show the whole neck and the headstock. If this takes long, press \u201cFix fret lines\u201d."
    : info.state === "playing" && quiet && !info.paused ? "I can hardly hear anything. Turn the amp up, or start again with another microphone." : "";
}
const beatIsOn = () => info.beat?.bar != null && clock !== null && info.state === "playing" && (!info.paused || info.resuming);
const beatNow = () => (performance.now() / 1000 - clock - info.beat.bar) * info.beat.tempo / 60;
$("click").onclick = () => { const on = $("click").getAttribute("aria-pressed") !== "true"; ringed($("click"), on); localStorage.setItem("clicking", on ? "yes" : "no"); if (!on) sound.silence(); };
/** Beats are handed to the sound card a little early, so that they come out on time. */
function clickAlong() {
  if (!running || !beatIsOn()) return;
  const now = beatNow(), pace = 60 / info.beat.tempo;
  for (let n = Math.max(Math.ceil(now), -4); (n - now) * pace < 0.2; n++) {
    const at = info.beat.bar + n * pace;
    if (at <= clicked + pace / 2) continue;
    clicked = at;
    if ($("click").getAttribute("aria-pressed") === "true") sound.beat((n - now) * pace, ((n % 4) + 4) % 4 === 0);
  }
}
function tick() {
  if (!running) return;
  requestAnimationFrame(tick);
  const on = beatIsOn(), at = on ? beatNow() : 0, number = Math.floor(at), lit = on && at - number < 0.3;
  $("click").classList.toggle("beat", lit && number % 4 !== 0); $("click").classList.toggle("first", lit && number % 4 === 0);
  const counting = on && number < 0 && number >= -4;
  $("count-in").hidden = !counting;
  if (counting && $("count-in").textContent !== String(number + 5)) $("count-in").textContent = number + 5;
  // Where the line is: the time played so far, without the pauses.
  if (clock === null || info.state !== "playing") return;
  let time = info.paused && !info.resuming ? info.now - info.gone : performance.now() / 1000 - clock - info.gone;
  if (info.beat) { if (info.beat.at === undefined) return; if (!info.paused || info.resuming) time = Math.max(time, info.beat.at); }
  inView(live.cursor(time));
}

// ---------- the picture
const mirrored = () => $("mirror").checked;
$("mirror").checked = localStorage.getItem("live-mirror") !== "no";
$("mirror").onchange = () => { localStorage.setItem("live-mirror", mirrored() ? "yes" : "no"); if (!running) drawOverlay(); };
const flip = h => mirrored() ? [0, 1, 2].map(i => picture.width * h[6 + i] - h[i]).concat(h.slice(3)) : h;
const unit = () => picture.width / (picture.clientWidth || picture.width);
function drawImage(image) {
  const c = picture.getContext("2d");
  c.save();
  if (mirrored()) { c.translate(picture.width, 0); c.scale(-1, 1); }
  c.drawImage(image, 0, 0, picture.width, picture.height);
  c.restore();
  return c;
}
function drawPicture(image, now) {
  const c = drawImage(image), u = unit();
  if (!now.neck) return;
  const h = flip(now.neck);
  drawGrid(c, h, u);
  c.lineWidth = 2.5 * u;
  if (now.fingers) for (let k = 0; k < 8; k += 2) dot(c, through(h, [now.fingers[k], now.fingers[k + 1]]), 6 * u, null, "#ff9f0a");
  if (!now.paused) for (const n of recent) if (now.at - n.time < Math.min(n.duration + 0.25, 0.8)) dot(c, through(h, spot(n)), 12 * u, "#c8281b", "#fff", n.fret);
}

// ---------- showing it where the frets are
// The four dots are the ends of two fret wires. Everything else follows from them.
let fix = null;
for (const id of ["fret-a", "fret-b"]) for (let n = 0; n <= 24; n++) $(id).append(el("option", {value: n, textContent: n || "0 (nut)"}));
const chosen = () => [Number($("fret-a").value), Number($("fret-b").value)];
const corner = (fret, side) => [fretX(fret), side * boardWidth(fretX(fret)) / 2];
const corners = () => { const [a, b] = chosen(); return [[a, -1], [a, 1], [b, -1], [b, 1]].map(([fret, side]) => ({fret, side, board: corner(fret, side)})); };

/** The view of the board that puts four of its points on four points of the picture. */
function solve(board, points) {
  const m = board.flatMap(([x, y], i) => { const [u, v] = points[i]; return [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]]; });
  for (let i = 0; i < 8; i++) {
    let best = i;
    for (let k = i; k < 8; k++) if (Math.abs(m[k][i]) > Math.abs(m[best][i])) best = k;
    [m[i], m[best]] = [m[best], m[i]];
    if (Math.abs(m[i][i]) < 1e-9) return null;
    for (let k = 0; k < 8; k++) if (k !== i) { const f = m[k][i] / m[i][i]; for (let j = i; j < 9; j++) m[k][j] -= f * m[i][j]; }
  }
  return [...m.map((line, i) => line[8] / line[i]), 1];
}
const fixedView = () => solve(corners().map(c => c.board), fix.points);
const inside = ([x, y]) => x > 0 && y > 0 && x < picture.width && y < picture.height;
function placeDots(h) {
  $("fret-a").value = 1; $("fret-b").value = 12; fix.view = h;
  // Use the highest usual fret whose ends can be seen.
  if (h) for (const b of [12, 9, 7, 5]) { $("fret-b").value = b; fix.points = corners().map(c => through(h, c.board)); if (fix.points.every(inside)) return; }
  $("fret-b").value = 12; fix.points = [[1000, 250], [1000, 310], [540, 330], [540, 405]]; fix.view = fixedView();
}
function drawFix() {
  if (!fix?.image || !fix.points.length) return;
  const c = picture.getContext("2d"), u = unit(), h = fixedView();
  c.drawImage(fix.image, 0, 0, picture.width, picture.height);
  if (h) {
    drawGrid(c, h, u * 1.2);
    c.strokeStyle = "#ff9f0a"; c.lineWidth = 2.5 * u; c.beginPath();
    for (const k of [0, 2]) { c.moveTo(...fix.points[k]); c.lineTo(...fix.points[k + 1]); }
    c.stroke();
  }
  c.lineWidth = 2 * u;
  for (const p of fix.points) { dot(c, p, 8 * u, "#ff9f0a55", "#fff"); dot(c, p, 1.6 * u, "#fff"); }
  if (fix.held?.length === 1) {  // a closer look at the dot under the finger
    const [x, y] = fix.held[0], size = 62 * u, at = [x < picture.width / 2 ? picture.width - size - 12 * u : size + 12 * u, size + 12 * u], zoom = 3.5;
    c.save(); c.beginPath(); c.arc(...at, size, 0, 7); c.clip();
    c.drawImage(fix.image, at[0] - x * zoom, at[1] - y * zoom, picture.width * zoom, picture.height * zoom);
    c.strokeStyle = "#ff9f0a"; c.lineWidth = 1.5 * u; c.beginPath(); c.moveTo(at[0] - size, at[1]); c.lineTo(at[0] + size, at[1]); c.moveTo(at[0], at[1] - size); c.lineTo(at[0], at[1] + size); c.stroke(); c.restore();
    c.lineWidth = 2 * u; c.strokeStyle = "#fff"; c.beginPath(); c.arc(...at, size, 0, 7); c.stroke();
  }
}
async function copyOf(source) { const c = el("canvas", {width: picture.width, height: picture.height}); c.getContext("2d").drawImage(source, 0, 0, c.width, c.height); return c; }
async function refreshFix() { if (!fix || running) return; const mine = fix, image = await copyOf(video); if (fix === mine) { fix.image = image; fix.time = video.currentTime; drawFix(); } }
$("fix").onclick = async () => {
  if (fix) return;
  try {
    if (running) {
      // Nobody plays while doing this.
      if (info.state === "playing" && !info.paused) { sound.silence(); await api("live/pause", {}); }
      const reply = await fetch("/api/live/freeze", {method: "POST", body: "{}"});
      if (!reply.ok) throw new Error((await reply.json()).error);
      const image = await createImageBitmap(await reply.blob());
      fix = {live: true, image: null, points: [], held: null, mirrored: mirrored()};
      drawImage(image); fix.image = await copyOf(picture); image.close();
      const neck = JSON.parse(reply.headers.get("X-Neck")); placeDots(neck && flip(neck));
    } else {
      video.pause();
      const now = await api("neck/" + enc(open));
      fix = {live: false, image: null, points: [], held: null, time: video.currentTime};
      if (now.neck && Math.abs(video.currentTime - now.time) > 0.02) {
        const there = new Promise(done => { video.addEventListener("seeked", done, {once: true}); setTimeout(done, 3000); });
        video.currentTime = now.time; await there;
      }
      if (!fix) return;
      placeDots(now.neck); await refreshFix();
    }
  } catch (error) { fix = null; return say(error.message, true); }
  overlay.hidden = true;
  $("side").classList.add("fixing"); $("fixing").hidden = false; $("side-tools").hidden = true; $("side-text").textContent = "";
  picture.hidden = false; video.hidden = true;
  if (Number(localStorage.getItem("side")) < 0.55) { fix.side = localStorage.getItem("side"); setSide(0.58); }
  say(running ? (info.state === "playing" ? "Paused while you fix the lines" : "Show the app where your frets are") : "You can move to another moment below if your hand is in the way"); requestAnimationFrame(drawFix);
};
function stopFixing() {
  if (!fix) return;
  if (fix.side) setSide(Number(fix.side));
  fix = null; $("side").classList.remove("fixing"); $("fixing").hidden = true; $("side-tools").hidden = false;
  if (!running) { picture.hidden = true; video.hidden = false; say(""); drawOverlay(); }
}
$("fix-cancel").onclick = stopFixing;
$("fix-save").onclick = async () => {
  const [a, b] = chosen(), mine = fix;
  if (a === b) return say("Choose two different frets.", true);
  const marks = corners().map((c, i) => ({fret: c.fret, side: c.side < 0 ? "low" : "high", x: mine.mirrored ? picture.width - fix.points[i][0] : fix.points[i][0], y: fix.points[i][1]}));
  try {
    if (mine.live) { await api("live/mark", {marks}); stopFixing(); $("side-text").textContent = ""; }
    else { await api("neck/" + enc(open), {marks, width: picture.width, time: mine.time}); stopFixing(); await refresh(); }
  } catch (error) { say(error.message, true); }
};
$("fret-a").onchange = $("fret-b").onchange = () => {  // the lines stay, the dots move to the other fret
  if (!fix || chosen()[0] === chosen()[1]) return;
  const h = fix.view;
  if (h) fix.points = corners().map(c => through(h, c.board));
  drawFix();
};
const onPicture = ev => { const box = picture.getBoundingClientRect(); return [(ev.clientX - box.left) * picture.width / box.width, (ev.clientY - box.top) * picture.height / box.height]; };
picture.onpointerdown = ev => {
  if (!fix) return;
  const at = onPicture(ev), far = p => Math.hypot(p[0] - at[0], p[1] - at[1]), near = [...fix.points].sort((p, q) => far(p) - far(q))[0];
  fix.held = far(near) < 20 * unit() ? [near] : fix.points; fix.from = at; picture.setPointerCapture(ev.pointerId); drawFix();
};
picture.onpointermove = ev => {
  if (!fix?.held) return;
  const at = onPicture(ev);
  for (const p of fix.held) { p[0] += at[0] - fix.from[0]; p[1] += at[1] - fix.from[1]; }
  fix.from = at; drawFix();
};
picture.onpointerup = picture.onpointercancel = () => { if (fix) { fix.held = null; fix.view = fixedView(); drawFix(); } };
new ResizeObserver(() => { if (fix) requestAnimationFrame(drawFix); }).observe(picture);
addEventListener("beforeunload", e => { if (running) e.preventDefault(); });
route();
if (embedded) refresh().then(() => setup());
}
