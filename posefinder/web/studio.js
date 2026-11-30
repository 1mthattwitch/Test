/* Photo studio: non-destructive adjustments rendered by the server. The original file is never changed;
 * the "recipe" (a small JSON object) is saved per photo, previews are re-rendered as sliders move,
 * and Save writes a new file into the exports folder. */
const Studio = (() => {
  const $s = (id) => document.getElementById(id);
  const ADJ = [["exposure", "Exposure", -2, 2, 0.05], ["contrast", "Contrast", -100, 100, 1], ["saturation", "Saturation", -100, 100, 1],
    ["warmth", "Warmth", -100, 100, 1], ["tint", "Tint", -100, 100, 1], ["highlights", "Highlights", -100, 100, 1],
    ["shadows", "Shadows", -100, 100, 1], ["sharpen", "Sharpen", 0, 100, 1]];
  const ASPECTS = [["original", "Original"], ["1:1", "1:1 square (Instagram profile)"], ["4:5", "4:5 portrait"], ["9:16", "9:16 story"], ["16:9", "16:9 wide"], ["3:2", "3:2"], ["2:3", "2:3"]];
  const SIZES = [["", "Original size"], ["320", "320 px (avatar)"], ["640", "640 px"], ["1080", "1080 px (Instagram)"], ["2048", "2048 px"]];
  let row = null, info = null, align = null, built = false, seq = 0, timer = null, saveTimer = null, url = null;
  const ctl = {};

  function slider(parent, id, label, min, max, step, val) {
    const d = document.createElement("div"); d.className = "sl";
    d.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${val}"><output></output>`;
    const inp = d.querySelector("input"), out = d.querySelector("output");
    const show = () => { let t = (+inp.value).toFixed(step < 1 ? (step < 0.01 ? 3 : 2) : 0); if (t.includes(".")) t = t.replace(/0+$/, "").replace(/\.$/, ""); out.textContent = t; };
    inp.addEventListener("input", () => { show(); changed(); }); show();
    inp.reset = () => { inp.value = val; show(); }; inp.refresh = show;
    parent.append(d); ctl[id] = inp; return inp;
  }
  function select(parent, id, label, opts, val) {
    const d = document.createElement("div"); d.className = "sl";
    d.innerHTML = `<span>${label}</span><select style="grid-column:2/4"></select>`;
    const sel = d.querySelector("select"); opts.forEach(([v, t]) => sel.add(new Option(t, v))); sel.value = val;
    sel.onchange = changed; parent.append(d); ctl[id] = sel; return sel;
  }
  function check(parent, id, label) {
    const l = document.createElement("label"); l.className = "row"; l.innerHTML = `<input type="checkbox"> ${label}`;
    const c = l.querySelector("input"); c.onchange = changed; parent.append(l); ctl[id] = c; return c;
  }
  function button(parent, label, fn, cls, title) {
    const b = document.createElement("button"); b.textContent = label; if (cls) b.className = cls; if (title) b.title = title; b.onclick = fn; parent.append(b); return b;
  }
  function section(title) {
    const h = document.createElement("h3"); h.textContent = title; const box = document.createElement("div"); box.style.display = "contents";
    $s("st_tools").append(h, box); return box;
  }

  function build() {
    const t = $s("st_tools"); t.innerHTML = "";
    let g = section("Match to your reference");
    ctl.match = button(g, "★ Auto-match to reference", automatch, "accent", "Flips if needed, then scales, rotates and moves the photo so the eyes sit exactly where they are in your reference photo");
    slider(g, "colour", "Colour match", 0, 1, 0.05, 0);
    slider(g, "dx", "Nudge ←→", -0.3, 0.3, 0.002, 0); slider(g, "dy", "Nudge ↑↓", -0.3, 0.3, 0.002, 0);
    slider(g, "ns", "Nudge size", 0.7, 1.4, 0.005, 1); slider(g, "nr", "Nudge turn", -20, 20, 0.1, 0);
    select(g, "fill", "Empty edges", [["blur", "Blurred background"], ["edge", "Stretch edge"], ["crop", "Zoom to fill (straighten only)"]], "crop");
    ctl.unalign = button(g, "Remove alignment", () => { align = null; sync(); changed(); });
    g = section("Straighten and flip");
    check(g, "flip", "Flip horizontally");
    slider(g, "rotate", "Rotate ↻", -45, 45, 0.1, 0);
    ctl.hint = button(g, "Apply tilt hint", () => { ctl.rotate.value = row.detail && row.detail.rotate != null ? row.detail.rotate : 0; ctl.rotate.refresh(); changed(); }, "", "Rotate by the amount the result card suggested to match your reference's head tilt");
    g = section("Frame");
    select(g, "aspect", "Aspect", ASPECTS, "original");
    slider(g, "zoom", "Zoom", 1, 4, 0.05, 1); slider(g, "cx", "Pan ←→", 0, 1, 0.01, 0.5); slider(g, "cy", "Pan ↑↓", 0, 1, 0.01, 0.5);
    slider(g, "head", "Head size %", 0, 90, 1, 0);
    const tip = document.createElement("small"); tip.className = "hint"; tip.textContent = "Head size % frames the face automatically (0 = off). Try 45 with 1:1 for a profile picture."; g.append(tip);
    g = section("Light and colour");
    ADJ.forEach(([k, l, a, b, s]) => slider(g, k, l, a, b, s, 0));
    g = section("Output");
    select(g, "size", "Long side", SIZES, ""); select(g, "up", "Upscale", [["1", "None"], ["2", "2× (smooth)"], ["4", "4× (smooth)"]], "1");
    select(g, "fmt", "Format", [["jpg", "JPG"], ["png", "PNG"], ["webp", "WebP"]], "jpg");
    check(g, "circle", "Round profile picture (transparent corners, PNG)");
    g = section("");
    const row2 = document.createElement("div"); row2.className = "grid2"; g.append(row2);
    ctl.save = button(row2, "Save to exports", () => save(false), "accent");
    button(row2, "Save + open in app", () => save(true), "", "Opens the saved file in your default image app (e.g. Photoshop)");
    button(row2, "Copy path", copyPath); button(row2, "Reset all", reset);
    built = true;
  }

  function recipe() {
    const v = (k) => parseFloat(ctl[k].value);
    const r = {};
    if (align) { r.align = align; r.nudge = { dx: v("dx"), dy: v("dy"), scale: v("ns"), rot: v("nr") }; r.fill = ctl.fill.value === "crop" ? "blur" : ctl.fill.value; }
    else {
      if (ctl.flip.checked) r.flip = true;
      if (v("rotate")) r.rotate = v("rotate");
      r.fill = ctl.fill.value;
      const c = { aspect: ctl.aspect.value, zoom: v("zoom"), cx: v("cx"), cy: v("cy") };
      if (v("head") > 0) c.head_pct = v("head");
      r.crop = c;
    }
    if (v("colour") > 0) r.color_match = { strength: v("colour") };
    const adj = {}; ADJ.forEach(([k]) => { if (v(k)) adj[k] = v(k); }); if (Object.keys(adj).length) r.adjust = adj;
    if (ctl.circle.checked) r.avatar = "circle";
    r.output = { size: ctl.size.value ? +ctl.size.value : null, upscale: +ctl.up.value, format: ctl.circle.checked ? "png" : ctl.fmt.value, quality: 95 };
    return r;
  }

  function apply(r) {   // recipe -> controls
    align = r.align || null;
    const set = (k, v) => { ctl[k].value = v; ctl[k].refresh && ctl[k].refresh(); };
    const n = r.nudge || {}, c = r.crop || {}, a = r.adjust || {};
    set("dx", n.dx || 0); set("dy", n.dy || 0); set("ns", n.scale || 1); set("nr", n.rot || 0);
    set("colour", (r.color_match || {}).strength || 0);
    ctl.flip.checked = !!r.flip; set("rotate", r.rotate || 0); set("fill", r.fill || (align ? "blur" : "crop"));
    set("aspect", c.aspect || "original"); set("zoom", c.zoom || 1); set("cx", c.cx ?? 0.5); set("cy", c.cy ?? 0.5); set("head", c.head_pct || 0);
    ADJ.forEach(([k]) => set(k, a[k] || 0));
    const o = r.output || {};
    set("size", o.size ? String(o.size) : ""); set("up", String(o.upscale || 1)); set("fmt", o.format === "png" || o.format === "webp" ? o.format : "jpg");
    ctl.circle.checked = r.avatar === "circle";
    sync();
  }

  function sync() {   // grey out what does not apply while the photo is aligned to the reference
    const aligned = !!align;
    ["flip", "rotate", "hint", "aspect", "zoom", "cx", "cy", "head"].forEach((k) => ctl[k].closest(".sl, label, button") && ctl[k].closest(".sl, label, button").classList.toggle("off", aligned));
    ["dx", "dy", "ns", "nr", "unalign"].forEach((k) => (ctl[k].closest(".sl") || ctl[k]).classList.toggle("off", !aligned));
    ctl.match.textContent = aligned ? "★ Re-run auto-match" : "★ Auto-match to reference";
    const hint = row && row.detail && row.detail.rotate;
    ctl.hint.textContent = hint != null && Math.abs(hint) >= 1 ? `Apply tilt hint (↻ ${hint > 0 ? "+" : ""}${hint.toFixed(0)}°)` : "Apply tilt hint";
    $s("st_ref").hidden = !(aligned && info && info.ref_path && $s("st_onion").checked);
    $s("st_info").textContent = aligned ? "Aligned to your reference: the canvas is the reference's size. Use the nudge sliders to fine-tune." :
      (info && info.has_reference ? "Tip: ★ Auto-match places this face exactly where it is in your reference photo." : "Upload a reference photo to enable auto-match.");
  }

  const changed = () => { sync(); clearTimeout(timer); timer = setTimeout(preview, 110); clearTimeout(saveTimer); saveTimer = setTimeout(persist, 800); };
  const persist = () => row && post("/api/studio/recipe", { path: row.path, recipe: recipe() }).catch(() => {});

  async function preview() {
    const mine = ++seq;
    try {
      const r = await fetch("/api/studio/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: row.path, recipe: recipe(), max_side: 900, face_index: row.face_index || 0 }) });
      if (mine !== seq) return;
      if (!r.ok) { $s("st_msg").textContent = (await r.json().catch(() => ({}))).detail || "Preview failed"; return; }
      $s("st_msg").textContent = "";
      const blob = await r.blob(); const u = URL.createObjectURL(blob);
      const img = $s("st_prev"); img.onload = placeRef; img.src = u; if (url) URL.revokeObjectURL(url); url = u;
    } catch (e) { $s("st_msg").textContent = e.message; }
  }
  function placeRef() {   // keep the see-through reference exactly over the preview
    const p = $s("st_prev"), q = $s("st_ref");
    q.style.width = p.clientWidth + "px"; q.style.height = p.clientHeight + "px"; q.style.opacity = $s("st_onion_op").value / 100;
  }

  async function automatch() {
    try {
      const r = await post("/api/studio/automatch", { path: row.path, mirrored: !!row.mirrored, color_strength: parseFloat(ctl.colour.value) || 0, face_index: row.face_index || 0 });
      const { flip, rotate, crop, ...keep } = recipe();   // framing tools do not apply once the photo is placed on the reference canvas
      apply({ ...keep, ...r.recipe, color_match: r.recipe.color_match || keep.color_match });
      $s("st_msg").textContent = (row.mirrored ? "Flipped, then aligned. " : "Aligned. ") + `Photo scaled ×${r.scale.toFixed(2)}.`;
      $s("st_onion").checked = true; changed();
    } catch (e) { $s("st_msg").textContent = e.message; alert(e.message); }
  }

  let lastSaved = null;
  async function save(openAfter) {
    ctl.save.disabled = true;
    try {
      const r = await post("/api/studio/export", { path: row.path, recipe: recipe(), face_index: row.face_index || 0 });
      lastSaved = r.path; $s("st_msg").textContent = `Saved ${r.width}×${r.height}: ${r.path}`;
      if (openAfter) await post("/api/open", { path: r.path });
    } catch (e) { $s("st_msg").textContent = e.message; alert(e.message); }
    ctl.save.disabled = false;
  }
  async function copyPath() {
    const p = lastSaved || row.path;
    try { await navigator.clipboard.writeText(p); $s("st_msg").textContent = "Copied: " + p; } catch { prompt("Path", p); }
  }
  function reset() { align = null; apply({}); fetch("/api/studio/recipe?path=" + encodeURIComponent(row.path), { method: "DELETE" }); changed(); }

  async function open(r) {
    if (!built) build();
    row = r; align = null; lastSaved = null;
    $s("st_title").textContent = "Adjust: " + r.path.split(/[\\/]/).pop();
    $s("studio").hidden = false; $s("st_msg").textContent = "Loading…";
    try { info = await post("/api/studio/open", { path: r.path, face_index: r.face_index || 0 }); } catch (e) { $s("st_msg").textContent = e.message; return; }
    apply(info.recipe || {});
    if (info.ref_path) $s("st_ref").src = "/api/image?path=" + encodeURIComponent(info.ref_path);
    $s("st_msg").textContent = ""; sync(); preview();
  }
  function close() { $s("studio").hidden = true; persist(); }

  $s("st_close").onclick = close;
  $s("studio").addEventListener("mousedown", (e) => { if (e.target.id === "studio") close(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$s("studio").hidden) close(); });
  $s("st_onion").onchange = () => { sync(); placeRef(); };
  $s("st_onion_op").oninput = placeRef;
  $s("st_before").onmousedown = () => { $s("st_prev").dataset.keep = $s("st_prev").src; $s("st_prev").src = "/api/thumb?path=" + encodeURIComponent(row.path) + "&size=900"; };
  const unhold = () => { if ($s("st_prev").dataset.keep) { $s("st_prev").src = $s("st_prev").dataset.keep; delete $s("st_prev").dataset.keep; } };
  $s("st_before").onmouseup = unhold; $s("st_before").onmouseleave = unhold;
  return { open, close, recipe: () => recipe() };
})();
