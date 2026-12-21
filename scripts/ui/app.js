"use strict";
// Krillion solver page. Solver output is only ever written with textContent (never innerHTML).

const TIER_POINTS = Object.freeze({plankton: 10, tooclever: 15, schooler: 30, rare: 60, deepcut: 85, krillion: 100});
const BAR_TIERS = Object.freeze(["common", "rare", "deepcut", "krillion"]);
const ROUNDS = 7;
const $ = (id) => document.getElementById(id);

let mode = "daily";
let ready = false;
let dailyRounds = [];          // [{id, points}] finished or open rounds
let puffer = Object.freeze({prompt: "", order: "safe", used: Object.freeze([]), rows: Object.freeze([])});

// ---------- helpers ----------
function el(tag, props = {}, kids = []) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "text") n.textContent = v;
    else if (k === "cls") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids) if (c) n.appendChild(c);
  return n;
}

function showError(msg) {
  const e = $("error");
  e.textContent = msg || "";
  e.hidden = !msg;
}

const CODE_KEY = "krillion-access-code";
let codePrompt = null;   // pending promise while the access-code box is open

function storedCode() {
  try { return sessionStorage.getItem(CODE_KEY); } catch (err) { return null; }
}

function askCode(wrong) {
  if (!codePrompt) {
    codePrompt = new Promise((resolve) => {
      const form = $("code-form");
      form.hidden = false;
      $("code-box").value = "";
      form.addEventListener("submit", (ev) => {
        ev.preventDefault();
        const v = $("code-box").value.trim();
        if (!v) return;
        try { sessionStorage.setItem(CODE_KEY, v); } catch (err) { /* private mode; code kept for this call only */ }
        form.hidden = true;
        codePrompt = null;
        resolve(v);
      }, {once: true});
    });
  }
  $("code-note").textContent = wrong ? "That code was not accepted." : "";
  $("code-box").focus();
  return codePrompt;
}

async function api(path, body) {
  let code = storedCode();
  for (let attempt = 0; ; attempt++) {
    const headers = body === undefined ? {} : {"Content-Type": "application/json"};
    if (code) headers["X-Access-Code"] = code;
    const opts = body === undefined ? {headers} : {method: "POST", headers, body: JSON.stringify(body)};
    let res;
    try {
      res = await fetch(path, opts);
    } catch (err) {
      throw new Error("The local server is not reachable. Is server.py still running?");
    }
    if (res.status === 401) { code = await askCode(attempt > 0 || Boolean(code)); continue; }
    let env;
    try { env = await res.json(); } catch (err) { throw new Error(`Unexpected reply from the server (${res.status}).`); }
    if (!env.ok) throw new Error(env.error || "The request failed.");
    return env.data;
  }
}

const pct = (x) => (x == null ? "–" : `${Math.round(100 * x)}%`);

function tierBar(probs) {
  const bar = el("span", {cls: "tiers", title: BAR_TIERS.map((t) => `${t} ${pct(probs[t])}`).join(", ")});
  for (const t of BAR_TIERS) {
    const w = Math.max(0, Math.min(100, 100 * (probs[t] || 0)));
    const seg = el("i", {cls: `t-${t}`});
    seg.style.width = `${w.toFixed(1)}%`;  // CSSOM, allowed by the page's CSP (inline style attributes are not)
    bar.appendChild(seg);
  }
  return bar;
}

function infoLine(info) {
  const parts = [];
  const nb = info.neighbours && info.neighbours[0];
  parts.push(`Confidence ${info.confidence}` + (nb ? ` (nearest past prompt ${nb.similarity}: "${nb.text}")` : ""));
  if (info.rules && info.rules.length) parts.push(`Rule: ${info.rules.join("; ")} (${info.n_rule_pass} pass)`);
  if (info.fact_query) parts.push(`Fact query: ${info.fact_query}, ${info.fact_terms} terms` + (info.closed_set ? ", closed set" : ""));
  parts.push(`${info.n_candidates} candidates`);
  const low = String(info.confidence).startsWith("low");
  return el("p", {cls: low ? "info low" : "info", text: parts.join(" · ")});
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); } catch (err) { /* clipboard may be blocked; not fatal */ }
}

// ---------- status ----------
async function pollStatus() {
  try {
    const s = await api("/api/status");
    ready = s.state === "ready";
    $("status").textContent = s.state === "ready" ? `Solver ready (loaded in ${s.seconds}s)` :
      s.state === "failed" ? "Solver failed to load (see the server log)" : `Solver loading… ${s.seconds}s`;
    if (s.state === "loading") setTimeout(pollStatus, 1500);
  } catch (err) {
    $("status").textContent = "Server not reachable";
    setTimeout(pollStatus, 3000);
  }
}

// ---------- Daily Dive ----------
function updateTotal() {
  const total = dailyRounds.reduce((a, r) => a + (r.points || 0), 0);
  const done = dailyRounds.filter((r) => r.points !== null).length;
  $("total").textContent = String(total);
  $("rounds").textContent = `(${done} of ${ROUNDS} rounds scored${dailyRounds.length > ROUNDS ? ", more than 7 asked" : ""})`;
}

function rowView(r, st, cls) {
  const acts = el("span", {cls: "acts"});
  if (!st.done && cls !== "gone") {
    acts.appendChild(el("button", {type: "button", text: "rejected", title: "Rejected: re-plan the next try",
      onclick: () => rejectAnswer(st, r.answer)}));
    const sel = el("select", {"aria-label": `accepted tier for ${r.answer}`});
    sel.appendChild(el("option", {value: "", text: "accepted as…"}));
    for (const t of Object.keys(TIER_POINTS)) sel.appendChild(el("option", {value: t, text: `${t} (${TIER_POINTS[t]})`}));
    sel.addEventListener("change", () => sel.value && acceptAnswer(st, r.answer, sel.value));
    acts.appendChild(sel);
  }
  return el("tr", {cls: cls || ""}, [
    el("td", {cls: "ans", text: r.answer}),
    el("td", {cls: "num", text: r.expected_points == null ? "–" : r.expected_points.toFixed(1)}),
    el("td", {cls: "num", text: pct(r.p_accept)}),
    el("td", {}, [tierBar(r.tier_probs || {})]),
    el("td", {cls: "num mut", text: r.source}),
    el("td", {}, [acts]),
  ]);
}

function renderRound(st) {
  const card = st.card;
  card.replaceChildren();
  card.appendChild(el("h2", {text: `Round ${st.n}: ${st.prompt}`}));
  card.appendChild(infoLine(st.info));
  const head = el("tr", {}, ["Try", "E[pts]", "P(acc)", "Tier split", "Source", ""].map((h) => el("th", {text: h})));
  const tbody = el("tbody");
  for (const a of st.rejected) tbody.appendChild(rowView(st.rowOf[a] || {answer: a, tier_probs: {}}, st, "gone"));
  st.queue.forEach((r, i) => tbody.appendChild(rowView(r, st, i === 0 && !st.done ? "next" : "")));
  card.appendChild(el("table", {}, [el("thead", {}, [head]), tbody]));
  const tail = st.points !== null ? `Accepted "${st.accepted}" as ${st.tier}: +${st.points} points` :
    st.done ? "No tries left: 0 points" : `Solver ${st.ms} ms${st.cached ? " (cached)" : ""}. Next try is highlighted.`;
  card.appendChild(el("p", {cls: "result", text: tail}));
}

async function askDaily(prompt) {
  const item = el("li");
  const card = el("div", {cls: "card", text: "Thinking…"});
  item.append(el("div", {cls: "msg", text: prompt}), card);
  $("daily-log").appendChild(item);
  item.scrollIntoView({block: "end"});
  const id = dailyRounds.length;
  dailyRounds = [...dailyRounds, {id, points: null}];
  updateTotal();
  try {
    const d = await api("/api/rank", {prompt, mode: "daily"});
    const rowOf = Object.fromEntries(d.rows.map((r) => [r.answer, r]));
    const st = {id, n: id + 1, card, prompt: d.prompt, info: d.info, session: d.session, rowOf,
      queue: d.rows, rejected: [], done: false, points: null, ms: d.ms, cached: d.cached};
    renderRound(st);
  } catch (err) {
    card.textContent = err.message;
  }
}

async function rejectAnswer(st, answer) {
  showError("");
  try {
    const d = await api("/api/replan", {session: st.session, rejected: answer});
    if (d.next) st.rowOf[d.next.answer] = st.rowOf[d.next.answer] || d.next;
    Object.assign(st, {rejected: d.rejected, done: d.done, ms: d.ms, cached: false,
      queue: d.next ? [d.next, ...d.rest] : []});
    renderRound(st);
  } catch (err) {
    showError(err.message);
  }
}

function acceptAnswer(st, answer, tier) {
  const points = TIER_POINTS[tier] || 0;
  Object.assign(st, {done: true, accepted: answer, tier, points});
  dailyRounds = dailyRounds.map((r) => (r.id === st.id ? {...r, points} : r));
  updateTotal();
  renderRound(st);
}

async function loadToday() {
  showError("");
  try {
    const d = await api("/api/today");
    if (!d.prompts.length) throw new Error("Today's game returned no prompts; paste them instead.");
    for (const p of d.prompts) await askDaily(p.text);
  } catch (err) {
    showError(err.message);
  }
}

// ---------- Puffer Party ----------
let pufferSeq = 0;       // id of the latest rank request; older replies are dropped
let pufferBusy = false;  // a refresh is in flight: marking an answer used is ignored meanwhile

async function refreshPuffer() {
  if (!puffer.prompt) return;
  const t0 = performance.now();
  const seq = ++pufferSeq;
  pufferBusy = true;
  try {
    const d = await api("/api/rank", {prompt: puffer.prompt, mode: "puffer", used: puffer.used, order: puffer.order});
    if (seq !== pufferSeq) return;
    puffer = Object.freeze({...puffer, rows: Object.freeze(d.rows), info: d.info});
    $("puffer-time").textContent = `${Math.round(performance.now() - t0)} ms round trip` +
      (d.cached ? " (cached)" : ` (solver ${d.solver_seconds}s)`);
    renderPuffer();
  } catch (err) {
    if (seq === pufferSeq) showError(err.message);
  } finally {
    if (seq === pufferSeq) pufferBusy = false;
  }
}

function renderPuffer() {
  const card = $("puffer-card");
  card.replaceChildren(el("h2", {text: puffer.prompt}));
  if (puffer.info) card.appendChild(infoLine(puffer.info));
  const list = el("ol");
  puffer.rows.forEach((r, i) => {
    const btn = el("button", {type: "button", title: "Copy and mark used", onclick: () => markUsed(r.answer)}, [
      el("span", {cls: "k", text: i < 9 ? String(i + 1) : ""}),
      el("span", {cls: "a", text: r.answer}),
      el("span", {cls: "p", text: `${pct(r.p_accept)} · ${r.points_if_accepted} pts if ok`}),
    ]);
    list.appendChild(el("li", {}, [btn]));
  });
  card.appendChild(list);
  if (puffer.used.length) card.appendChild(el("p", {cls: "info", text: `Used: ${puffer.used.join(", ")}`}));
}

async function markUsed(answer) {
  if (pufferBusy) return;
  await copyText(answer);
  puffer = Object.freeze({...puffer, used: Object.freeze([...puffer.used, answer])});
  await refreshPuffer();
  $("prompt").focus();
}

function askPuffer(prompt) {
  puffer = Object.freeze({...puffer, prompt, used: Object.freeze([]), rows: Object.freeze([]), info: null});
  pufferBusy = true;
  $("puffer-card").replaceChildren(el("p", {text: "Thinking…"}));
  return refreshPuffer();
}

function setOrder(order) {
  puffer = Object.freeze({...puffer, order});
  $("ord-safe").setAttribute("aria-checked", String(order === "safe"));
  $("ord-rare").setAttribute("aria-checked", String(order === "rare"));
  refreshPuffer();
}

// ---------- wiring ----------
function setMode(m) {
  mode = m;
  $("daily").hidden = m !== "daily";
  $("puffer").hidden = m !== "puffer";
  $("mode-daily").setAttribute("aria-selected", String(m === "daily"));
  $("mode-puffer").setAttribute("aria-selected", String(m === "puffer"));
  $("prompt").focus();
}

async function submitPrompt(ev) {
  ev.preventDefault();
  showError("");
  const box = $("prompt");
  const lines = box.value.split("\n").map((s) => s.trim()).filter(Boolean);
  if (!lines.length) return;
  if (!ready) { showError("The solver is still loading; try again in a moment."); return; }
  const tooLong = lines.find((l) => l.length > 300);
  if (tooLong) { showError("Each prompt must be 300 characters or fewer."); return; }
  box.value = "";
  if (mode === "daily") { for (const l of lines) await askDaily(l); } else { await askPuffer(lines[0]); }
  box.focus();
}

function onKey(ev) {
  if (ev.target.id === "prompt" && ev.key === "Enter" && !ev.shiftKey) { submitPrompt(ev); return; }
  if (mode !== "puffer" || ev.ctrlKey || ev.altKey || ev.metaKey) return;
  if (ev.target.id === "prompt" && $("prompt").value) return;
  if (ev.target.id === "used-box") return;
  const k = Number(ev.key);
  if (k >= 1 && k <= 9 && puffer.rows[k - 1]) { ev.preventDefault(); markUsed(puffer.rows[k - 1].answer); }
}

$("ask").addEventListener("submit", submitPrompt);
$("mode-daily").addEventListener("click", () => setMode("daily"));
$("mode-puffer").addEventListener("click", () => setMode("puffer"));
$("load-today").addEventListener("click", loadToday);
$("ord-safe").addEventListener("click", () => setOrder("safe"));
$("ord-rare").addEventListener("click", () => setOrder("rare"));
$("used-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const box = $("used-box");
  const v = box.value.trim().slice(0, 120);
  box.value = "";
  if (!v) return;
  puffer = Object.freeze({...puffer, used: Object.freeze([...puffer.used, v])});
  await refreshPuffer();
  box.focus();
});
document.addEventListener("keydown", onKey);
updateTotal();
pollStatus();
$("prompt").focus();
