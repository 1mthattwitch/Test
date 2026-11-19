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

// reference upload
$("drop").onclick = () => $("file").click();
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => { e.preventDefault(); $("drop").classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); };
$("file").onchange = () => $("file").files[0] && upload($("file").files[0]);
function setSlider(id, v) { $(id).value = Math.round(v); $(id).dispatchEvent(new Event("input")); }
async function upload(file) {
  $("refmsg").textContent = "Analysing…";
  $("refimg").src = URL.createObjectURL(file); $("refimg").hidden = false;
  const fd = new FormData(); fd.append("file", file);
  try {
    const { features: f } = await api("/api/reference", { method: "POST", body: fd });
    if (!f.faces.length) { $("refmsg").textContent = "No face found in that image. Set angles by hand."; return; }
    const a = f.faces[0];
    setSlider("yaw", a.yaw); setSlider("pitch", a.pitch); setSlider("roll", a.roll);
    setSlider("gaze_yaw", a.gaze_yaw); setSlider("gaze_pitch", a.gaze_pitch);
    if (f.body) { setSlider("body_yaw", f.body.yaw); setSlider("body_roll", f.body.roll); }
    $("refmsg").textContent = `Read: yaw ${a.yaw.toFixed(0)}°, pitch ${a.pitch.toFixed(0)}°, roll ${a.roll.toFixed(0)}°. Adjust sliders if needed.`;
  } catch (e) { $("refmsg").textContent = e.message; }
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

// status
(async () => {
  try {
    const s = await api("/api/status");
    if (!s.sources.google.available) { $("s_google").disabled = true; $("googlemsg").textContent = "(add API key in config.toml)"; }
    if (!s.sources.duckduckgo.available) $("s_ddg").disabled = true;
    if (!s.identity.available) { $("same").disabled = true; $("samemsg").textContent = "(needs insightface)"; }
    const sel = $("vlmmodel");
    if (!s.vlm.models.length) {
      $("vlm").disabled = true;
      $("vlmmsg").textContent = "No local model server found. Install Ollama, then e.g. `ollama pull qwen2.5vl:7b` (or gemma3:4b / moondream on weaker PCs).";
    }
    s.vlm.models.forEach((m) => sel.add(new Option(m, m)));
    if (s.vlm.default) sel.value = s.vlm.default;
    s.folders.forEach((f) => !folders.includes(f) && folders.push(f)); renderFolders();
  } catch {}
})();

function criteria() {
  const on = (id) => $(id).checked;
  const n = (id) => parseFloat($(id).value);
  return {
    yaw: n("yaw"), pitch: n("pitch"), roll: n("roll"), gaze_yaw: n("gaze_yaw"), gaze_pitch: n("gaze_pitch"),
    body_yaw: n("body_yaw"), body_roll: n("body_roll"),
    w_head: on("c_head") ? n("w_head") : 0, w_gaze: on("c_gaze") ? n("w_gaze") : 0, w_body: on("c_body") ? n("w_body") : 0,
    tolerance: n("tol"), allow_mirror: on("mirror"), min_face_px: n("minface"),
  };
}

$("go").onclick = async () => {
  const use_web = [$("s_ddg").checked && "duckduckgo", $("s_google").checked && "google"].filter(Boolean);
  if (use_web.length && !$("query").value.trim()) return alert("Type a web search query");
  $("go").disabled = true; $("go").textContent = "Searching…"; $("notes").innerHTML = ""; $("grid").innerHTML = "";
  try {
    const r = await post("/api/search", {
      criteria: criteria(), folders, use_web, query: $("query").value, web_count: +$("webn").value,
      same_person: $("same").checked,
      vlm: { enabled: $("vlm").checked, model: $("vlmmodel").value, target: $("target").value, weight: +$("vw").value, top_n: +$("vtop").value },
    });
    r.notes.forEach((t) => { const p = document.createElement("p"); p.textContent = t; $("notes").append(p); });
    if (!r.results.length) { const p = document.createElement("p"); p.textContent = `No matches among ${r.searched} analysed images.`; $("notes").append(p); }
    r.results.forEach(card);
  } catch (e) { alert(e.message); }
  $("go").disabled = false; $("go").textContent = "Search";
};

function card(r) {
  const q = encodeURIComponent(r.path);
  const el = document.createElement("div");
  el.className = "card" + (r.mirrored ? " mir" : "");
  const low = r.face_px < 200;
  el.innerHTML = `<img loading="lazy" src="/api/thumb?path=${q}">
    <div class="meta"><span class="score">${Math.round(r.score * 100)}% match</span>
    <span>${r.mirrored ? '<span class="tag">flip in Photoshop</span> ' : ""}${low ? '<span class="tag low">low-res face</span>' : ""}</span>
    <span>yaw ${r.yaw.toFixed(0)}° pitch ${r.pitch.toFixed(0)}° roll ${r.roll.toFixed(0)}°</span>
    <span>${r.width}×${r.height}, face ${r.face_px}px</span>
    ${r.vlm ? `<span class="cap"></span>` : ""}</div>
    <div class="acts"><button data-a="open">Open</button><button data-a="reveal">Show file</button><button data-a="export">Export</button></div>`;
  if (r.vlm) el.querySelector(".cap").textContent = r.vlm.caption || "";
  el.querySelector("img").onclick = () => window.open("/api/image?path=" + q);
  el.querySelector('[data-a=open]').onclick = () => window.open("/api/image?path=" + q);
  el.querySelector('[data-a=reveal]').onclick = () => post("/api/reveal", { path: r.path });
  el.querySelector('[data-a=export]').onclick = async (e) => { const x = await post("/api/export", { paths: [r.path] }); e.target.textContent = "Saved ✓"; e.target.title = x.folder; };
  $("grid").append(el);
}
