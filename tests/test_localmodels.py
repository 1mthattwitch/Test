import json
import os

from posefinder.analysis import localmodels as lm


def write(p, content=b"x"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(content)


def manifest(store, rel, layers):
    write(os.path.join(store, "manifests", *rel.split("/")),
          json.dumps({"layers": [{"mediaType": m, "size": s} for m, s in layers], "config": {"size": 10}}).encode())


def build(tmp_path):
    r = str(tmp_path / "L")
    store = os.path.join(r, "AI", "ollama", "models")
    os.makedirs(os.path.join(store, "blobs"))
    manifest(store, "registry.ollama.ai/library/qwen2.5vl/7b", [("application/vnd.ollama.image.model", 6000), ("application/vnd.ollama.image.projector", 800)])
    manifest(store, "registry.ollama.ai/library/llama3.1/8b", [("application/vnd.ollama.image.model", 5000)])
    manifest(store, "registry.ollama.ai/library/moondream/latest", [("application/vnd.ollama.image.model", 900)])
    manifest(store, "registry.ollama.ai/someuser/custom-model/q4", [("application/vnd.ollama.image.model", 3000)])
    write(os.path.join(store, "blobs", "sha256-abc.gguf"))  # blob names must not be scanned as loose GGUFs
    g = os.path.join(r, "gguf")
    write(os.path.join(g, "gemma-3-4b-it-Q4_K_M.gguf"), b"x" * 10)
    write(os.path.join(g, "mmproj-gemma-3-4b-it-F16.gguf"))
    write(os.path.join(g, "mistral-7b-Q5.gguf"))
    write(os.path.join(r, "bin", "llama-server.exe"))
    ins = os.path.join(r, "ComfyUI", "models", "insightface", "models", "buffalo_l")
    write(os.path.join(ins, "det_10g.onnx"))
    write(os.path.join(r, "ComfyUI", "models", "checkpoints", "sdxl.safetensors"), b"x" * (51 * 2**20))
    write(os.path.join(r, "$RECYCLE.BIN", "junk.gguf"))
    write(os.path.join(r, ".hidden", "junk2.gguf"))
    return r, store, ins


def test_scan_finds_everything(tmp_path):
    r, store, ins = build(tmp_path)
    res = lm.scan([r])
    by = {(m.kind, m.name): m for m in res.models}
    q = by[("ollama", "qwen2.5vl:7b")]
    assert q.vision and q.extra["projector"] and q.extra["store"] == store and q.size_bytes == 6810
    assert by[("ollama", "moondream:latest")].vision            # known vision family, even without a projector layer
    assert not by[("ollama", "llama3.1:8b")].vision
    assert ("ollama", "someuser/custom-model:q4") in by
    g = by[("gguf", "gemma-3-4b-it-Q4_K_M")]
    assert g.vision and g.extra["mmproj"].endswith("mmproj-gemma-3-4b-it-F16.gguf")
    assert not by[("gguf", "mistral-7b-Q5")].vision               # must not borrow gemma's projector
    assert ("llama-server", "llama-server") in by
    i = by[("insightface", "buffalo_l")]
    assert i.extra["root"].endswith(os.path.join("ComfyUI", "models", "insightface")) and i.path == ins
    assert res.other_checkpoints == 1
    names = [m.name for m in res.models]
    assert "junk" not in names and "junk2" not in names and not any("sha256" in n for n in names)
    # vision-capable first among usable models
    usable = [m for m in res.models if m.kind in ("ollama", "gguf")]
    assert usable[0].vision


def test_gguf_pairing_is_conservative(tmp_path):
    d = str(tmp_path / "m")
    write(os.path.join(d, "a-7b.gguf")); write(os.path.join(d, "b-9b.gguf"))
    write(os.path.join(d, "mmproj-a-7b-f16.gguf")); write(os.path.join(d, "mmproj-b-9b-f16.gguf"))
    res = {m.name: m for m in lm.scan([d]).models}
    assert res["a-7b"].extra["mmproj"].endswith("mmproj-a-7b-f16.gguf")
    assert res["b-9b"].extra["mmproj"].endswith("mmproj-b-9b-f16.gguf")


def test_depth_budget_and_missing_roots(tmp_path):
    deep = tmp_path / "d"
    p = deep
    for i in range(10):
        p = p / f"l{i}"
    write(str(p / "deep.gguf"))
    assert not [m for m in lm.scan([str(deep)], max_depth=3).models]
    assert lm.scan([str(tmp_path / "nope")]).models == []
    assert lm.scan([str(deep)], budget_s=-1).truncated


def test_cache_and_background_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "CACHE_FILE", tmp_path / "c.json")
    r, *_ = build(tmp_path)
    assert lm.cached()["models"] == [] and not lm.cached()["scanning"]
    assert lm.start_scan([r])
    import time
    for _ in range(100):
        if not lm.cached()["scanning"]:
            break
        time.sleep(0.05)
    d = lm.cached()
    assert any(m["name"] == "qwen2.5vl:7b" for m in d["models"]) and d["finished"] > 0


def test_ensure_ollama_reports_missing(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda *_: None)
    assert "not installed" in lm.ensure_ollama(None, base_url="http://127.0.0.1:9", wait_s=1)


def test_lone_model_gets_lone_projector(tmp_path):
    d = str(tmp_path / "one")
    write(os.path.join(d, "weird-name.gguf")); write(os.path.join(d, "mmproj-other.gguf"))
    assert lm.scan([d]).models[0].vision
