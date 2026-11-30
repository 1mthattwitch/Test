const $ = (id) => document.getElementById(id);
const api = async (url, opt) => {
  const r = await fetch(url, opt);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const folders = JSON.parse(localStorage.getItem("pf_folders") || "[]");
const sliders = ["yaw","pitch","roll","gaze_yaw","gaze_pitch","body_yaw","body_roll","tol","minface","webn","vw","vtop"];
const unit = { tol: "°", minface: " px", webn: "", vw: "", vtop: "" };
sliders.forEach((id) => {
  const upd = () => ($("o_" + id).textContent = $(id).value + (id in unit ? unit[id] : "°"));
  $(id).addEventListener("input", upd); upd();
});

function renderFolders() {
  localStorage.setItem("pf_folders", JSON.stringify(folders));
  $("folders").innerHTML = "";
  folders.forEach((f, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button>×</button>`;
    li.firstChild.textContent = f;
    li.lastChild.onclick = () => { folders.splice(i, 1); renderFolders(); };
    $("folders").append(li);
  });
}
$("addfolder").onclick = () => { const v = $("folder").value.trim().replace(/^"|"$/g, ""); if (v && !folders.includes(v)) folders.push(v); $("folder").value = ""; renderFolders(); };
renderFolders();
$("browse").onclick = async () => {
  try { const r = await post("/api/pick-folder", {}); if (r.folder && !folders.includes(r.folder)) { folders.push(r.folder); renderFolders(); } }
  catch (e) { alert(e.message); }
};

// reference upload
$("drop").onclick = () => $("file").click();
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => { e.preventDefault(); $("drop").classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); };
$("file").onchange = () => $("file").files[0] && upload($("file").files[0]);
function setSlider(id, v) { $(id).value = Math.round(v); $(id).dispatchEvent(new Event("input")); }
let refInfo = null;   // {bbox, w, h, pose}: the estimate for the reference photo
async function upload(file) {
  $("refmsg").textContent = "Analysing…";
  $("refimg").src = URL.createObjectURL(file); $("refimg").hidden = false; refInfo = null;
  const fd = new FormData(); fd.append("file", file);
  try {
    const { features: f } = await api("/api/reference", { method: "POST", body: fd });
    if (!f.faces.length) { $("refmsg").textContent = "No face found in that image. Pose the model by hand instead."; return; }
    const a = f.faces[0];
    const pose = { yaw: a.yaw, pitch: a.pitch, roll: a.roll, gaze_yaw: a.gaze_yaw, gaze_pitch: a.gaze_pitch,
                   body_yaw: f.body ? f.body.yaw : 0, body_roll: f.body ? f.body.roll : 0 };
    refInfo = { bbox: a.bbox, w: f.width, h: f.height, pose };
    refPose = pose; applyPose(pose); scheduleRescore();
    $("refmsg").textContent = `We read: turn ${a.yaw.toFixed(0)}°, nod ${a.pitch.toFixed(0)}°, tilt ${a.roll.toFixed(0)}°. Check it against the model and correct it if it looks wrong.`;
    if ($("refimg").complete) drawRefAxes();
  } catch (e) { $("refmsg").textContent = e.message; }
}
$("refimg").addEventListener("load", () => drawRefAxes());
function drawRefAxes() {
  const cv = $("refaxes"), img = $("refimg");
  cv.width = img.clientWidth; cv.height = img.clientHeight;
  const ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height);
  if (!refInfo || !$("axeson").checked || img.hidden) return;
  const sc = img.clientWidth / refInfo.w, [x, y, w, h] = refInfo.bbox;
  PoseViewer.drawAxes(ctx, (x + w / 2) * sc, (y + h / 2) * sc, Math.max(22, w * sc * 0.7), refInfo.pose);
}

// indexing
let poll;
$("index").onclick = async () => {
  if (!folders.length) return alert("Add a folder first");
  try { await post("/api/index", { folders }); } catch (e) { return alert(e.message); }
  $("prog").hidden = false; $("cancel").hidden = false;
  poll = setInterval(async () => {
    const p = await api("/api/index/progress");
    $("prog").max = p.total || 1; $("prog").value = p.done;
    $("progtxt").textContent = ` ${p.done}/${p.total}` + (p.error ? " error: " + p.error : "");
    if (!p.running) { clearInterval(poll); $("prog").hidden = true; $("cancel").hidden = true; }
  }, 700);
};
$("cancel").onclick = () => post("/api/index/cancel", {});

// local models (running Ollama + models found on disk)
const GB = (b) => (b / 2 ** 30).toFixed(1) + " GB";
async function loadModels() {
  const sel = $("vlmmodel"); const prev = sel.value; sel.innerHTML = "";
  const lm = await api("/api/local-models").catch(() => ({ models: [] }));
  const add = (group, label, val) => { let g = [...sel.querySelectorAll("optgroup")].find((x) => x.label === group); if (!g) { g = document.createElement("optgroup"); g.label = group; sel.append(g); } g.append(new Option(label, JSON.stringify(val))); };
  const seen = new Set();
  (lm.models || []).filter((m) => m.kind === "ollama").forEach((m) => { seen.add(m.name); add(m.vision ? "★ Ollama - can see images" : "Ollama - text only (won't work)", `${m.name}  (${GB(m.size_bytes)})`, { source: "ollama", model: m.name, store: m.extra.store }); });
  (window.runningModels || []).filter((n) => !seen.has(n)).forEach((n) => add("Ollama - running now", n, { source: "ollama", model: n }));
  (lm.models || []).filter((m) => m.kind === "gguf" && m.vision).forEach((m) => add("★ GGUF with vision (needs llama-server)", `${m.name}  (${GB(m.size_bytes)})`, { source: "gguf", gguf: m.path, mmproj: m.extra.mmproj }));
  const n = sel.querySelectorAll("option").length;
  $("vlm").disabled = n === 0;
  if (!n) $("vlmmsg").textContent = "No vision models found yet. Click Scan drives, or install Ollama and run: ollama pull gemma3:4b";
  else $("vlmmsg").textContent = "";
  if (prev) sel.value = prev;
  $("scanmsg").textContent = lm.finished ? `Scanned ${(lm.roots || []).join(", ")}: ${(lm.models || []).length} items found` + (lm.other_checkpoints ? `, ${lm.other_checkpoints} other checkpoints (not used)` : "") : "Not scanned yet";
}
$("scanmodels").onclick = async () => {
  try { await post("/api/local-models/scan", { roots: [] }); } catch (e) { return alert(e.message); }
  $("scanmsg").textContent = "Scanning…";
  const t = setInterval(async () => { const d = await api("/api/local-models"); if (!d.scanning) { clearInterval(t); loadModels(); } }, 1500);
};

// ---------------------------------------------------------------- search engines
function buildEngines(src) {
  const saved = JSON.parse(localStorage.getItem("pf_engines") || "null");
  const box = $("engines"); box.innerHTML = "";
  Object.entries(src).forEach(([name, e]) => {
    const l = document.createElement("label");
    l.title = e.available ? (e.experimental ? "Experimental: depends on the site's page format" : "") : e.reason;
    l.innerHTML = `<input type="checkbox" value="${name}"><i class="dot" id="dot_${name}"></i><span></span>`;
    l.querySelector("span").textContent = e.label.replace(/ \(.*\)$/, "");
    if (e.experimental) l.querySelector("span").insertAdjacentHTML("afterend", '<span class="exp">beta</span>');
    const cb = l.querySelector("input");
    cb.disabled = !e.available; l.classList.toggle("off", !e.available);
    cb.checked = e.available && (saved ? saved.includes(name) : e.default);
    cb.onchange = saveEngines; box.append(l);
  });
  $("engmsg").textContent = "";
}
const engineBoxes = () => [...document.querySelectorAll("#engines input")];
function saveEngines() { localStorage.setItem("pf_engines", JSON.stringify(engineBoxes().filter((c) => c.checked).map((c) => c.value))); }
$("engall").onclick = () => { engineBoxes().forEach((c) => { if (!c.disabled && !c.closest("label").querySelector(".exp")) c.checked = true; }); saveEngines(); };
$("engnone").onclick = () => { engineBoxes().forEach((c) => (c.checked = false)); saveEngines(); };
$("engtest").onclick = async () => {
  $("engmsg").textContent = "testing…"; $("engtest").disabled = true;
  try {
    const r = await post("/api/engines/test", {});
    Object.entries(r).forEach(([name, v]) => { const d = $("dot_" + name); if (d) { d.className = "dot " + (v.ok ? "ok" : "bad"); d.parentElement.title = v.ok ? `works (${v.ms} ms)` : v.error; } });
    const ok = Object.values(r).filter((v) => v.ok).length;
    $("engmsg").textContent = `${ok}/${Object.keys(r).length} working (hover a dot for details)`;
  } catch (e) { $("engmsg").textContent = e.message; }
  $("engtest").disabled = false;
};

// status
(async () => {
  try {
    const s = await api("/api/status");
    buildEngines(s.sources);
    if (!s.identity.available) { $("same").disabled = true; $("samemsg").textContent = "(needs insightface)"; }
    window.runningModels = s.vlm.models; window.defaultModel = s.vlm.default;
    await loadModels();
    s.folders.forEach((f) => !folders.includes(f) && folders.push(f)); renderFolders();
  } catch {}
})();

// ---------------------------------------------------------------- pose model (3D) + live re-ranking
const POSE = ["yaw", "pitch", "roll", "gaze_yaw", "gaze_pitch", "body_yaw", "body_roll"];
const viewer = PoseViewer.create($("pose3d"));
let syncing = false, refPose = null, fixing = null, savedTarget = null;
const readPose = () => Object.fromEntries(POSE.map((k) => [k, parseFloat($(k).value)]));
function writeSliders(p) {
  syncing = true;
  POSE.forEach((k) => { if (p[k] != null) { $(k).value = Math.round(p[k]); $("o_" + k).textContent = Math.round(p[k]) + "°"; } });
  syncing = false;
}
function applyPose(p) { writeSliders(p); viewer.setPose(p, true); }
viewer.onChange((p) => { writeSliders(p); scheduleRescore(); });
POSE.forEach((k) => $(k).addEventListener("input", () => { if (syncing) return; viewer.setPose(readPose(), true); scheduleRescore(); }));
Object.keys(PoseViewer.PRESETS).forEach((n) => $("preset").add(new Option(n, n)));
$("preset").onchange = () => { viewer.preset($("preset").value); };
document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => viewer.view(b.dataset.view)));
$("mirrorpose").onclick = () => viewer.mirror();
$("resetpose").onclick = () => { applyPose(refPose || PoseViewer.ZERO); scheduleRescore(); };
$("axeson").onchange = () => { drawRefAxes(); cards.forEach(drawCardAxes); };
["use_roll", "mirror", "c_head", "c_gaze", "c_body", "tol", "minface", "w_head", "w_gaze", "w_body"].forEach((id) => $(id).addEventListener("input", () => scheduleRescore()));

function criteria() {
  const on = (id) => $(id).checked;
  const n = (id) => parseFloat($(id).value);
  return {
    yaw: n("yaw"), pitch: n("pitch"), roll: n("roll"), gaze_yaw: n("gaze_yaw"), gaze_pitch: n("gaze_pitch"),
    body_yaw: n("body_yaw"), body_roll: n("body_roll"), use_roll: on("use_roll"),
    w_head: on("c_head") ? n("w_head") : 0, w_gaze: on("c_gaze") ? n("w_gaze") : 0, w_body: on("c_body") ? n("w_body") : 0,
    tolerance: n("tol"), allow_mirror: on("mirror"), min_face_px: n("minface"),
  };
}

// ---------------------------------------------------------------- results grid
const cards = new Map();   // path -> element, reused when the order changes
let lastRows = [], rescoreTimer = null, rescoreSeq = 0;
const sign = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(0) + "°";
const base = (p) => p.split(/[\\/]/).pop();
const cardPose = (r) => ({ yaw: r.yaw, pitch: r.pitch, roll: r.roll, gaze_yaw: r.gaze_yaw, gaze_pitch: r.gaze_pitch, body_yaw: r.body_yaw ?? 0, body_roll: r.body_roll ?? 0 });

function makeCard() {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<div class="thumb"><img loading="lazy"><canvas></canvas></div>
    <div class="meta"><span class="score"></span><div class="bar"><i></i></div><span class="tags"></span>
    <span class="angles"></span><span class="delta"></span><span class="hint2"></span><span class="size"></span><span class="web"></span><span class="cap"></span></div>
    <div class="acts"><button data-a="open">Open</button><button data-a="reveal">Show file</button><button data-a="export">Export</button><button data-a="launch" title="Open in your default app (e.g. Photoshop)">Open in app</button><button data-a="copy">Copy path</button><button data-a="studio" class="accent" title="Straighten, flip, crop, colour-match and export this photo">Adjust</button><button data-a="fix" title="The estimated pose looks wrong? Correct it with the 3D model">Fix pose</button></div>`;
  const q = () => encodeURIComponent(el._row.path);
  const img = el.querySelector("img");
  img.addEventListener("load", () => drawCardAxes(el));
  img.onclick = () => window.open("/api/image?path=" + q());
  el.querySelector("[data-a=open]").onclick = () => window.open("/api/image?path=" + q());
  el.querySelector("[data-a=reveal]").onclick = () => post("/api/reveal", { path: el._row.path });
  el.querySelector("[data-a=export]").onclick = async (e) => { const x = await post("/api/export", { paths: [el._row.path] }); e.target.textContent = "Saved ✓"; e.target.title = x.folder; };
  el.querySelector("[data-a=launch]").onclick = () => post("/api/open", { path: el._row.path }).catch((e) => alert(e.message));
  el.querySelector("[data-a=copy]").onclick = async (e) => { try { await navigator.clipboard.writeText(el._row.path); e.target.textContent = "Copied ✓"; } catch { prompt("Path", el._row.path); } };
  el.querySelector("[data-a=studio]").onclick = () => Studio.open(el._row);
  el.querySelector("[data-a=fix]").onclick = () => (el._row.manual && !fixing ? clearFix(el._row) : startFix(el._row));
  el.addEventListener("mouseenter", () => !fixing && viewer.setGhost(cardPose(el._row)));
  el.addEventListener("mouseleave", () => viewer.setGhost(null));
  return el;
}

function fillCard(el, r) {
  el._row = r;
  el.classList.toggle("mir", !!r.mirrored);
  el.classList.toggle("fixing", !!fixing && fixing.path === r.path);
  const src = "/api/thumb?path=" + encodeURIComponent(r.path);
  const img = el.querySelector("img"); if (img.getAttribute("src") !== src) img.src = src;
  el.querySelector(".score").textContent = `${Math.round(r.score * 100)}% match`;
  el.querySelector(".bar i").style.width = Math.round(r.score * 100) + "%";
  const tag = (cls, t, tip) => `<span class="tag ${cls}" title="${tip || ""}">${t}</span> `;
  el.querySelector(".tags").innerHTML =
    (r.mirrored ? tag("", "flip in Photoshop", "Matches once flipped horizontally") : "") +
    (r.approx ? tag("approx", "approx. profile", "Estimated from the body outline; face not found") : "") +
    (r.manual ? tag("manual", "your pose", "You corrected this photo's pose") : "") +
    (r.face_px < 200 ? tag("low", "low-res face", "Face under 200 px wide") : "") +
    (r.reliability < 0.6 ? tag("warn", "angle uncertain", "Small face: the estimate may be off by 10+ degrees") : "");
  el.querySelector(".angles").textContent = `turn ${sign(r.yaw)} · nod ${sign(r.pitch)} · tilt ${sign(r.roll)}`;
  const d = r.detail || {}, parts = [];
  if (d.dyaw != null) parts.push(`turn off by <b>${sign(d.dyaw)}</b>`);
  if (d.dpitch != null) parts.push(`nod off by <b>${sign(d.dpitch)}</b>`);
  el.querySelector(".delta").innerHTML = parts.join(" · ");
  const rot = d.rotate;
  el.querySelector(".hint2").textContent = !$("use_roll").checked && rot != null && Math.abs(rot) >= 3 ? `↻ rotate ${Math.abs(rot).toFixed(0)}° ${rot > 0 ? "clockwise" : "counter-clockwise"} to match the tilt` : "";
  el.querySelector(".size").textContent = `${r.width}×${r.height}, face ${r.face_px}px`;
  el.querySelector(".cap").textContent = r.vlm ? r.vlm.caption || "" : "";
  const w = el.querySelector(".web"); w.textContent = "";
  if (r.web) {
    const bits = [(r.web.engines || [r.web.engine]).join(" + "), r.web.license, r.web.creator && "by " + r.web.creator].filter(Boolean).join(" · ");
    w.append(document.createTextNode("🌐 " + bits + " "));
    if (/^https?:/.test(r.web.page || "")) { const a = document.createElement("a"); a.href = r.web.page; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = "source page"; w.append(a); }
  }
  el.querySelector("[data-a=fix]").textContent = r.manual && !fixing ? "Clear fix" : "Fix pose";
  drawCardAxes(el);
}

function drawCardAxes(el) {
  const r = el._row, img = el.querySelector("img"), cv = el.querySelector("canvas");
  if (!r || !img) return;
  cv.width = img.clientWidth; cv.height = img.clientHeight;
  const ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height);
  if (!$("axeson").checked || !cv.width || r.approx) return;
  // thumbnails are shown with object-fit: cover, so map original pixel coordinates through the same crop
  const s = Math.max(cv.width / r.width, cv.height / r.height);
  const ox = (cv.width - r.width * s) / 2, oy = (cv.height - r.height * s) / 2;
  const [x, y, w, h] = r.bbox;
  PoseViewer.drawAxes(ctx, ox + (x + w / 2) * s, oy + (y + h / 2) * s, Math.max(20, w * s * 0.7), cardPose(r));
}

function renderRows(rows) {
  const keep = new Set(rows.map((r) => r.path));
  cards.forEach((el, p) => { if (!keep.has(p)) { el.remove(); cards.delete(p); } });
  rows.forEach((r) => { let el = cards.get(r.path); if (!el) { el = makeCard(); cards.set(r.path, el); } fillCard(el, r); $("grid").append(el); });
}

// ---------------------------------------------------------------- search + live re-rank
$("go").onclick = async () => {
  // web engines only run when there is a query; with the box empty this is a folder-only search
  const use_web = $("query").value.trim() ? engineBoxes().filter((c) => c.checked).map((c) => c.value) : [];
  if (!use_web.length && !folders.length) return alert("Add a photo folder, or type a web search query and tick at least one engine.");
  $("go").disabled = true; $("go").textContent = "Searching…"; $("notes").innerHTML = ""; $("grid").innerHTML = ""; cards.clear(); lastRows = [];
  try {
    const r = await post("/api/search", {
      criteria: criteria(), folders, use_web, query: $("query").value, web_count: +$("webn").value,
      same_person: $("same").checked,
      vlm: { enabled: $("vlm").checked, ...(($("vlmmodel").value && JSON.parse($("vlmmodel").value)) || {}), target: $("target").value, weight: +$("vw").value, top_n: +$("vtop").value },
    });
    note(r.notes);
    if (!r.results.length) note([`No matches among ${r.searched} analysed images.`]);
    lastRows = r.results; renderRows(lastRows);
  } catch (e) { alert(e.message); }
  $("go").disabled = false; $("go").textContent = "Search";
};
function note(list) { list.forEach((t) => { const p = document.createElement("p"); p.textContent = t; $("notes").append(p); }); }

function scheduleRescore() {
  if (fixing || !lastRows.length) return;
  clearTimeout(rescoreTimer); rescoreTimer = setTimeout(rescore, 150);
}
async function rescore() {
  const seq = ++rescoreSeq;
  try {
    const r = await post("/api/rescore", { criteria: criteria(), paths: lastRows.map((x) => x.path) });
    if (seq !== rescoreSeq) return;   // a newer pose edit is already on its way
    const old = new Map(lastRows.map((x) => [x.path, x]));
    r.results.forEach((n) => { const o = old.get(n.path); if (o) { n.origin = o.origin; if (o.vlm) n.vlm = o.vlm; if (o.web) n.web = o.web; } });
    lastRows = r.results; renderRows(lastRows);
  } catch (e) { /* keep the current grid if the server is busy */ }
}

// ---------------------------------------------------------------- "this photo's pose is wrong": correct it with the model
function startFix(r) {
  fixing = r; savedTarget = readPose();
  $("fixname").textContent = "Correcting the pose of " + base(r.path);
  $("fixbar").hidden = false; viewer.setGhost(null); applyPose(cardPose(r));
  $("posepanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  cards.forEach((el) => el.classList.toggle("fixing", el._row.path === r.path));
}
function endFix() {
  fixing = null; $("fixbar").hidden = true; applyPose(savedTarget || PoseViewer.ZERO);
  cards.forEach((el) => el.classList.remove("fixing")); rescore();
}
$("fixsave").onclick = async () => {
  try { await post("/api/override", { path: fixing.path, pose: viewer.pose }); } catch (e) { return alert(e.message); }
  endFix();
};
$("fixcancel").onclick = endFix;
async function clearFix(r) { await api("/api/override?path=" + encodeURIComponent(r.path), { method: "DELETE" }); rescore(); }
