/* Pose viewer / editor: a mannequin (head, neck, torso, arms) that shows the pose we estimated and can be posed by hand.
 * Angle convention (same as the rest of the app): yaw > 0 = turned toward the viewer's right, pitch > 0 = looking up,
 * roll > 0 = tilted clockwise, body_yaw > 0 = torso turned toward the right, body_roll > 0 = right shoulder dropped.
 * The default camera looks at the mannequin from the front, exactly like a photo of it.
 */
(function () {
  const D2R = Math.PI / 180;
  const KEYS = ["yaw", "pitch", "roll", "gaze_yaw", "gaze_pitch", "body_yaw", "body_roll"];
  const LIM = { yaw: [-95, 95], pitch: [-65, 65], roll: [-60, 60], gaze_yaw: [-100, 100], gaze_pitch: [-70, 70], body_yaw: [-90, 90], body_roll: [-45, 45] };
  const clamp = (k, v) => Math.min(LIM[k][1], Math.max(LIM[k][0], v));
  const ZERO = { yaw: 0, pitch: 0, roll: 0, gaze_yaw: 0, gaze_pitch: 0, body_yaw: 0, body_roll: 0 };
  const PRESETS = {
    "Front": {},
    "Three-quarter left": { yaw: -35, gaze_yaw: -35, body_yaw: -15 },
    "Three-quarter right": { yaw: 35, gaze_yaw: 35, body_yaw: 15 },
    "Profile left": { yaw: -75, gaze_yaw: -75, body_yaw: -30 },
    "Profile right": { yaw: 75, gaze_yaw: 75, body_yaw: 30 },
    "Looking up": { pitch: 25, gaze_pitch: 25 },
    "Looking down": { pitch: -25, gaze_pitch: -25 },
    "Over the shoulder (left)": { yaw: -55, gaze_yaw: -55, body_yaw: 35 },
    "Over the shoulder (right)": { yaw: 55, gaze_yaw: 55, body_yaw: -35 },
    "Head tilt": { roll: 15 },
  };

  /** Unit axes of a head with this pose, as {right, up, fwd} in screen-ish coordinates (x right, y up, z toward viewer). */
  function headAxes(p) {
    const e = new THREE.Euler(-p.pitch * D2R, p.yaw * D2R, -p.roll * D2R, "YXZ");
    const v = (x, y, z) => new THREE.Vector3(x, y, z).applyEuler(e);
    return { right: v(1, 0, 0), up: v(0, 1, 0), fwd: v(0, 0, 1) };
  }

  /** Draw the head's three axes on a 2D canvas at (cx, cy); `size` is the axis length in pixels. */
  function drawAxes(ctx, cx, cy, size, pose) {
    const a = headAxes(pose);
    const line = (v, color, w, head) => {
      const x = cx + v.x * size, y = cy - v.y * size;
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
      if (head) { ctx.beginPath(); ctx.arc(x, y, w * 1.6, 0, 7); ctx.fill(); }
    };
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.7)"; ctx.shadowBlur = 3;
    // draw the axis pointing away from the viewer first so nearer ones overlap it
    [[a.right, "#ff4d4d", 2], [a.up, "#37d67a", 2], [a.fwd, "#4da3ff", 3.5]].sort((p, q) => p[0].z - q[0].z)
      .forEach(([v, c, w]) => line(v, c, w, c === "#4da3ff"));
    ctx.restore();
  }

  function create(canvas, opts = {}) {
    const state = { ...ZERO };
    let ghost = null, camAz = 0, camEl = 4, dirty = true, listeners = [], mode = null, drag = null, renderer = null;
    const api = {
      supported: true, KEYS, PRESETS, LIM, drawAxes, headAxes,
      get pose() { return { ...state }; },
      onChange(fn) { listeners.push(fn); },
    };
    const emit = () => listeners.forEach((fn) => fn({ ...state }));

    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    } catch (e) { api.supported = false; }
    if (!api.supported) return fallback2D(canvas, api, state, emit);

    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(28, 1, 1, 400);
    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const sun = new THREE.DirectionalLight(0xffffff, 0.9); sun.position.set(25, 40, 60); scene.add(sun);
    scene.add(new THREE.HemisphereLight(0xbfd8ff, 0x556070, 0.35));

    // ---------------- figure (built twice: solid, and a wireframe "ghost" for comparing another pose)
    function figure(isGhost) {
      const M = (hex, extra) => isGhost
        ? new THREE.MeshBasicMaterial({ color: 0xffb020, wireframe: true, transparent: true, opacity: 0.85 })
        : new THREE.MeshStandardMaterial(Object.assign({ color: hex, roughness: 0.75, metalness: 0 }, extra || {}));
      const root = new THREE.Group();
      const pick = { head: [], torso: [], gaze: null };
      const add = (parent, geo, mat, x, y, z, list) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); parent.add(m); if (list) list.push(m); return m; };

      // torso (pivot at the base of the neck)
      const torso = new THREE.Group(); torso.position.set(0, -8, 0); root.add(torso);
      const shirt = 0x4a6fa5, skin = 0xe0b896;
      const chest = add(torso, new THREE.CylinderGeometry(13, 11, 34, 28), M(shirt), 0, -19, 0, pick.torso); chest.scale.z = 0.58;
      const shoulders = add(torso, new THREE.CapsuleGeometry(4.6, 28, 6, 14), M(shirt), 0, -3.5, 0, pick.torso); shoulders.rotation.z = Math.PI / 2;
      add(torso, new THREE.CylinderGeometry(3.4, 3.8, 9, 16), M(skin), 0, 4.2, 0, pick.torso);              // neck
      [-1, 1].forEach((s) => {                                                                              // arms
        const arm = add(torso, new THREE.CapsuleGeometry(3.3, 24, 6, 12), M(shirt), s * 17.5, -17, 0, pick.torso);
        arm.rotation.z = s * 0.06;
      });
      add(torso, new THREE.BoxGeometry(0.6, 30, 0.4), M(0xdfe8f5), 0, -19, 7.7, pick.torso);                 // front seam: shows which way the chest faces
      const chestArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -14, 8.5), 14, 0x3ddc84, 3, 2); torso.add(chestArrow);

      // head (pivot at the top of the neck; rotates independently of the torso)
      const head = new THREE.Group(); head.position.set(0, -4.5, 0); root.add(head);
      const hh = new THREE.Group(); hh.position.set(0, 9.2, 0); head.add(hh);
      const skull = add(hh, new THREE.SphereGeometry(9, 32, 24), M(skin), 0, 0, 0, pick.head); skull.scale.set(0.9, 1.18, 1.02);
      add(hh, new THREE.SphereGeometry(9.3, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.46), M(0x3b2a20), 0, 0.6, -0.8, pick.head).scale.set(0.92, 1.18, 1.05); // hair cap marks the back/top
      add(hh, new THREE.ConeGeometry(1.7, 4.2, 14), M(0xd2a582), 0, -1.0, 9.6, pick.head).rotation.x = Math.PI / 2 + 0.25;   // nose
      add(hh, new THREE.BoxGeometry(4.4, 0.45, 0.5), M(0xa05a50), 0, -5.2, 8.1, pick.head);                                // mouth
      [-1, 1].forEach((s) => {
        add(hh, new THREE.SphereGeometry(1.6, 12, 10), M(skin), s * 8.4, -0.4, -0.5, pick.head).scale.set(0.5, 1.2, 0.9);    // ears
        add(hh, new THREE.BoxGeometry(3.4, 0.5, 0.6), M(0x3b2a20), s * 3.3, 3.4, 8.2, pick.head);                           // brows
      });
      const eyes = [];
      [-1, 1].forEach((s) => {
        const eye = new THREE.Group(); eye.position.set(s * 3.3, 1.4, 7.4); hh.add(eye); eyes.push(eye);
        add(eye, new THREE.SphereGeometry(1.35, 14, 12), isGhost ? M() : new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3 }), 0, 0, 0, pick.head);
        add(eye, new THREE.SphereGeometry(0.62, 10, 8), isGhost ? M() : new THREE.MeshStandardMaterial({ color: 0x1b2a3a }), 0, 0, 1.0);
      });
      const faceArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -0.5, 10), 15, 0xff9f1c, 3.4, 2.4); hh.add(faceArrow);

      // gaze: arrow from between the eyes in the *absolute* gaze direction, with a draggable tip
      const gazeArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 28, 0x35c9ff, 4, 2.6); root.add(gazeArrow);
      if (!isGhost) { pick.gaze = new THREE.Mesh(new THREE.SphereGeometry(2.2, 12, 10), new THREE.MeshBasicMaterial({ color: 0x35c9ff })); root.add(pick.gaze); }
      return { root, torso, head, hh, eyes, gazeArrow, pick };
    }
    const fig = figure(false), gh = figure(true);
    gh.root.visible = false; scene.add(fig.root); scene.add(gh.root);
    function pose(f, p) {
      f.torso.rotation.set(0, p.body_yaw * D2R, -p.body_roll * D2R, "YXZ");
      f.head.rotation.set(-p.pitch * D2R, p.yaw * D2R, -p.roll * D2R, "YXZ");
      // eyes rotate inside the head by (gaze - head), so the pupils point where the gaze arrow points
      f.eyes.forEach((e) => e.rotation.set(-(p.gaze_pitch - p.pitch) * D2R, (p.gaze_yaw - p.yaw) * D2R, 0, "YXZ"));
      const g = new THREE.Vector3(Math.sin(p.gaze_yaw * D2R) * Math.cos(p.gaze_pitch * D2R), Math.sin(p.gaze_pitch * D2R), Math.cos(p.gaze_yaw * D2R) * Math.cos(p.gaze_pitch * D2R)).normalize();
      // between the eyes, carried by the head's rotation about its neck pivot
      const origin = new THREE.Vector3(0, 9.2 + 1.4, 7.4).applyEuler(f.head.rotation).add(new THREE.Vector3(0, -4.5, 0));
      f.gazeArrow.position.copy(origin); f.gazeArrow.setDirection(g);
      if (f.pick.gaze) f.pick.gaze.position.copy(origin).addScaledVector(g, 28);
    }

    function place() {
      const d = 118, tgt = new THREE.Vector3(0, -9, 0), az = camAz * D2R, el = camEl * D2R;
      cam.position.set(tgt.x + d * Math.sin(az) * Math.cos(el), tgt.y + d * Math.sin(el), tgt.z + d * Math.cos(az) * Math.cos(el));
      cam.lookAt(tgt);
    }
    function resize() {
      const w = canvas.clientWidth || 300, h = canvas.clientHeight || 260;
      renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); dirty = true;
    }
    new ResizeObserver(resize).observe(canvas); resize();
    function frame() { if (dirty) { place(); pose(fig, state); if (ghost) pose(gh, ghost); gh.root.visible = !!ghost; renderer.render(scene, cam); dirty = false; } requestAnimationFrame(frame); }
    requestAnimationFrame(frame);

    // ---------------- interaction
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
    function hit(ev) {
      const r = canvas.getBoundingClientRect();
      ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -(((ev.clientY - r.top) / r.height) * 2 - 1));
      ray.setFromCamera(ndc, cam);
      const test = (list) => ray.intersectObjects(list, false).length > 0;
      if (fig.pick.gaze && test([fig.pick.gaze])) return "gaze";
      if (test(fig.pick.head)) return "head";
      if (test(fig.pick.torso)) return "torso";
      return "orbit";
    }
    function set(k, v) { state[k] = clamp(k, v); }
    canvas.style.touchAction = "none";
    canvas.addEventListener("pointerdown", (ev) => { canvas.setPointerCapture(ev.pointerId); mode = hit(ev); drag = { x: ev.clientX, y: ev.clientY }; });
    canvas.addEventListener("pointermove", (ev) => {
      if (!drag) { const h = hit(ev); canvas.style.cursor = h === "orbit" ? "grab" : "pointer"; return; }
      const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y; drag = { x: ev.clientX, y: ev.clientY };
      const fine = ev.ctrlKey ? 0.25 : 0.6;
      if (mode === "head") {
        if (ev.shiftKey) set("roll", state.roll + dx * fine);
        else { set("yaw", state.yaw + dx * fine); set("pitch", state.pitch - dy * fine); }
        if (opts.gazeFollowsHead !== false) { set("gaze_yaw", state.gaze_yaw + (ev.shiftKey ? 0 : dx * fine)); set("gaze_pitch", state.gaze_pitch + (ev.shiftKey ? 0 : -dy * fine)); }
      } else if (mode === "torso") {
        if (ev.shiftKey) set("body_roll", state.body_roll + dx * fine); else set("body_yaw", state.body_yaw + dx * fine);
      } else if (mode === "gaze") {
        set("gaze_yaw", state.gaze_yaw + dx * fine); set("gaze_pitch", state.gaze_pitch - dy * fine);
      } else { camAz = Math.max(-80, Math.min(80, camAz - dx * 0.5)); camEl = Math.max(-40, Math.min(70, camEl + dy * 0.4)); dirty = true; return; }
      dirty = true; emit();
    });
    const end = () => { drag = null; mode = null; };
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("wheel", (ev) => { ev.preventDefault(); const h = hit(ev); set(h === "torso" ? "body_roll" : "roll", (h === "torso" ? state.body_roll : state.roll) + Math.sign(ev.deltaY) * -3); dirty = true; emit(); }, { passive: false });
    canvas.addEventListener("dblclick", () => { camAz = 0; camEl = 4; dirty = true; });

    Object.assign(api, {
      setPose(p, silent) { KEYS.forEach((k) => { if (p && p[k] != null && !Number.isNaN(p[k])) state[k] = clamp(k, +p[k]); }); dirty = true; if (!silent) emit(); },
      setGhost(p) { ghost = p ? { ...ZERO, ...p } : null; dirty = true; },
      view(name) { ({ photo: [0, 4], side: [-80, 4], top: [0, 70] })[name].forEach((v, i) => (i ? (camEl = v) : (camAz = v))); dirty = true; },
      preset(name) { const p = PRESETS[name]; if (p) { Object.assign(state, ZERO, p); dirty = true; emit(); } },
      mirror() { ["yaw", "roll", "gaze_yaw", "body_yaw", "body_roll"].forEach((k) => (state[k] = -state[k])); dirty = true; emit(); },
      snapshot() { renderer.render(scene, cam); return canvas.toDataURL(); },
    });
    return api;
  }

  // Minimal 2D stand-in used when WebGL is unavailable: same drag controls, flatter picture.
  function fallback2D(canvas, api, state, emit) {
    const ctx = canvas.getContext("2d"); let ghost = null;
    function draw() {
      const w = (canvas.width = canvas.clientWidth || 300), h = (canvas.height = canvas.clientHeight || 260);
      ctx.clearRect(0, 0, w, h); const cx = w / 2, cy = h * 0.4, s = h / 5;
      const shape = (p, stroke, fill) => {
        ctx.save(); ctx.strokeStyle = stroke; ctx.fillStyle = fill; ctx.lineWidth = 2;
        ctx.translate(cx, cy + s * 2.1); ctx.rotate(-p.body_roll * D2R);
        ctx.beginPath(); ctx.ellipse(0, s * 0.9, s * 1.9 * Math.max(0.3, Math.cos(p.body_yaw * D2R)), s * 1.2, 0, 0, 7); ctx.fill(); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.translate(cx, cy); ctx.rotate(p.roll * D2R);
        ctx.beginPath(); ctx.ellipse(0, 0, s * 0.8 * Math.max(0.35, Math.cos(p.yaw * D2R)), s * 1.05, 0, 0, 7); ctx.fill(); ctx.stroke();
        ctx.beginPath(); ctx.arc(s * 0.8 * Math.sin(p.yaw * D2R), -s * 0.35 * Math.sin(p.pitch * D2R) + s * 0.1, s * 0.13, 0, 7); ctx.stroke(); ctx.restore();
      };
      shape(state, "#9fb3d1", "rgba(224,184,150,.9)"); if (ghost) shape({ ...ZERO, ...ghost }, "#ffb020", "rgba(0,0,0,0)");
      drawAxes(ctx, cx, cy, s * 1.3, state);
    }
    let mode = null, last = null;
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); const r = canvas.getBoundingClientRect(); mode = e.clientY - r.top < r.height * 0.55 ? "head" : "torso"; last = e; });
    canvas.addEventListener("pointermove", (e) => {
      if (!last) return; const dx = e.clientX - last.clientX, dy = e.clientY - last.clientY; last = e;
      const set = (k, v) => (state[k] = clamp(k, v));
      if (mode === "head") { if (e.shiftKey) set("roll", state.roll + dx * 0.6); else { set("yaw", state.yaw + dx * 0.6); set("pitch", state.pitch - dy * 0.6); } }
      else if (e.shiftKey) set("body_roll", state.body_roll + dx * 0.6); else set("body_yaw", state.body_yaw + dx * 0.6);
      draw(); emit();
    });
    canvas.addEventListener("pointerup", () => (last = null));
    Object.assign(api, {
      setPose(p, silent) { KEYS.forEach((k) => { if (p && p[k] != null && !Number.isNaN(p[k])) state[k] = clamp(k, +p[k]); }); draw(); if (!silent) emit(); },
      setGhost(p) { ghost = p; draw(); }, view() {}, snapshot() { return canvas.toDataURL(); },
      preset(name) { const p = PRESETS[name]; if (p) { Object.assign(state, ZERO, p); draw(); emit(); } },
      mirror() { ["yaw", "roll", "gaze_yaw", "body_yaw", "body_roll"].forEach((k) => (state[k] = -state[k])); draw(); emit(); },
    });
    draw(); return api;
  }

  window.PoseViewer = { create, headAxes, drawAxes, PRESETS, KEYS, ZERO };
})();
