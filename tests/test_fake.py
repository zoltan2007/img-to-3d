# -*- coding: utf-8 -*-
"""不用顯卡的測試：背景程式通訊、顯卡調度、作品庫、提示詞，
以及第二輪的列印前整理（修補／削平／報告）、縮圖算圖、閒置自動停機、圖片前處理、量測紀錄，
第三輪的設定檔、「自動」選模型、Telegram（假伺服器，不會真的傳）、開機腳本（假的 /workspace）、
顯卡架構檢查、切成兩半、列印分析、繞數修補、多張／文字的檢查。

  python img-to-3d/tests/test_fake.py

要有 numpy、trimesh、Pillow、gradio、opencv、scipy、scikit-image、pymeshlab、pymeshfix、manifold3d
（跟 app.py --fake 一樣的環境）；libigl 選用（沒有就跳過那一半，會印出來）。
不載任何模型，不連 Telegram、不連 RunPod。
"""
import json
import os
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
POD = os.path.join(os.path.dirname(HERE), "pod")
sys.path.insert(0, POD)

import numpy as np                 # noqa: E402
from PIL import Image              # noqa: E402

import gallery_store as store      # noqa: E402
import gpu_arbiter as gpu          # noqa: E402

TMP = tempfile.mkdtemp(prefix="img3d-test-")


def rgba_png(path, alpha=True):
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    arr = np.zeros((256, 256), np.uint8)
    arr[64:192, 80:176] = 255
    if alpha:
        im.putalpha(Image.fromarray(arr))
    else:
        im = im.convert("RGBA")
    im.save(path)
    return path


def worker(name, script, env=None):
    return gpu.Worker(name, [sys.executable, os.path.join(POD, script), "--fake"],
                      os.path.join(TMP, "worker-%s.log" % name), env=env, cwd=POD)


# ───────────────────────── 背景程式 ─────────────────────────

def test_trellis_worker_roundtrip():
    w = worker("trellis", "worker_trellis.py")
    w.start()
    try:
        assert w.call("ping")["pong"] is True
        assert w.call("load")["ok"] is True and w.loaded
        prog = []
        img = rgba_png(os.path.join(TMP, "cut.png"))
        out = os.path.join(TMP, "raw.ply")
        r = w.call("run", on_progress=lambda p, d: prog.append((p, d)), image=img, seed=1,
                   pipeline_type="512", remesh=True, target_faces=1000, out=out)
        assert r["ok"] and r["res"] == 512 and os.path.exists(out), r
        assert len(prog) >= 2, prog
        import trimesh
        m = trimesh.load(out, process=False)
        assert m.is_watertight
        # 跟真的窄帶重建一樣：外殼＋一張反向的內層殼（A3）
        assert len(m.split(only_watertight=False)) == 2, "重建外殼要有內外兩張殼"
        r = w.call("run", image=img, seed=1, pipeline_type="1024_cascade", remesh=False, out=out)
        assert r["res"] == 1024
        opened = trimesh.load(out, process=False)
        assert not opened.is_watertight, "remesh=False 應該少一面"
        import app
        assert not app.to_printable(opened, 80).is_watertight, "大洞補不起來，介面要顯示「封閉：否」"
    finally:
        w.stop()
    assert not w.alive()


def test_worker_rejects_opaque_image():
    w = worker("trellis", "worker_trellis.py")
    w.start()
    try:
        img = rgba_png(os.path.join(TMP, "opaque.png"), alpha=False)
        try:
            w.call("run", image=img, seed=1, out=os.path.join(TMP, "x.ply"))
            raise AssertionError("應該要失敗")
        except gpu.WorkerError as e:
            assert not e.died and not e.oom and "不透明" in str(e), e
        assert w.alive(), "錯誤之後 worker 要還活著"
        assert w.call("ping")["ok"]
    finally:
        w.stop()


def test_worker_oom():
    w = worker("trellis", "worker_trellis.py", env={"IMG3D_FAKE_OOM": "1"})
    w.start()
    try:
        try:
            w.call("run", image=rgba_png(os.path.join(TMP, "c2.png")), seed=1, out=os.path.join(TMP, "y.ply"))
            raise AssertionError("應該要 OOM")
        except gpu.WorkerError as e:
            assert e.oom and not e.died, e
    finally:
        w.stop()


def test_worker_oom_restarts_through_arbiter():
    """第四輪 A8：OOM 之後背景程式要重開一次（子模型可能卡在顯卡上），之後正常。"""
    arb = gpu.Arbiter(fake=True, log=lambda *a: None)
    w = worker("trellis", "worker_trellis.py", env={"IMG3D_FAKE_OOM": "1"})
    arb.register_worker("trellis", w)
    img = rgba_png(os.path.join(TMP, "oom2.png"))
    try:
        with arb.use("trellis") as ww:
            try:
                ww.call("run", image=img, seed=1, out=os.path.join(TMP, "oom2.ply"))
                raise AssertionError("應該要 OOM")
            except gpu.WorkerError as e:
                assert e.oom
        assert w.poisoned and w.alive()
        w.env = {}                                      # 「修好」之後
        arb.events.clear()
        with arb.use("trellis") as ww:
            r = ww.call("run", image=img, seed=1, pipeline_type="512", out=os.path.join(TMP, "oom2.ply"))
        ev = list(arb.events)
        assert ev[:2] == [("restart", "trellis"), ("start", "trellis")], ev
        assert r["ok"] and not w.poisoned
        arb.events.clear()
        with arb.use("trellis"):
            pass
        assert ("restart", "trellis") not in arb.events, "沒有 OOM 就不要重開"
    finally:
        w.stop()


def test_worker_crash_and_restart():
    w = worker("trellis", "worker_trellis.py", env={"IMG3D_FAKE_CRASH": "1"})
    w.start()
    try:
        w.call("run", image=rgba_png(os.path.join(TMP, "c3.png")), seed=1, out=os.path.join(TMP, "z.ply"))
        raise AssertionError("應該要當掉")
    except gpu.WorkerError as e:
        assert e.died, e
        assert "假裝當掉" in e.log_tail, e.log_tail
    assert not w.alive()
    w.start()     # 再當一次：錯誤訊息只能有這次啟動的紀錄
    try:
        w.call("run", image=rgba_png(os.path.join(TMP, "c3.png")), seed=1, out=os.path.join(TMP, "z.ply"))
    except gpu.WorkerError as e:
        assert e.log_tail.count("假裝當掉") == 1, e.log_tail
    w.env = {}   # 修好之後重開要能用
    w.ensure_loaded()
    r = w.call("run", image=rgba_png(os.path.join(TMP, "c4.png")), seed=1, out=os.path.join(TMP, "z.ply"))
    assert r["ok"]
    w.stop()


def test_t2i_worker():
    w = worker("t2i", "worker_t2i.py")
    w.start()
    try:
        out_dir = os.path.join(TMP, "t2i")
        r = w.call("run", prompt="一隻戴安全帽的柴犬", seed=5, n=3, width=256, height=256, out_dir=out_dir)
        assert r["seeds"] == [5, 6, 7], r
        assert len(r["files"]) == 3 and all(os.path.exists(f) for f in r["files"])
        assert Image.open(r["files"][0]).size == (256, 256)
    finally:
        w.stop()


def test_protocol_survives_stdout_noise():
    """套件往 stdout（含 fd 1）亂印東西，通訊還是要正常。"""
    script = os.path.join(TMP, "noisy_worker.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(
            "import sys\nsys.path.insert(0, %r)\nimport workerlib\nimport os\n"
            "print('[SPARSE] Conv backend: noise')\nos.write(1, b'raw fd1 noise\\n')\n"
            "def run(req, progress):\n"
            "    print('more noise')\n    os.write(1, b'{\"id\": 999, \"ok\": true}\\n')\n"
            "    progress(0.5, 'half')\n    return {'echo': req.get('x')}\n"
            "workerlib.serve({'run': run}, 'noisy')\n" % POD)
    w = gpu.Worker("noisy", [sys.executable, script], os.path.join(TMP, "worker-noisy.log"))
    w.start()
    try:
        assert w.call("run", x="中文")["echo"] == "中文"
        assert w.call("run", x=2)["echo"] == 2
    finally:
        w.stop()
    with open(os.path.join(TMP, "worker-noisy.log"), encoding="utf-8") as fh:
        log = fh.read()
    assert "raw fd1 noise" in log and "more noise" in log, log


# ───────────────────────── 顯卡調度 ─────────────────────────

def test_arbiter_one_tenant():
    arb = gpu.Arbiter(fake=True, log=lambda *a: None)
    pipes = {}

    def loader(k):
        def f():
            pipes[k] = gpu.FakePipe(k)
            return pipes[k]
        return f

    arb.register_inproc("a", loader("a"))
    arb.register_inproc("b", loader("b"))
    arb.register_worker("trellis", worker("trellis", "worker_trellis.py"))
    arb.register_worker("t2i", worker("t2i", "worker_t2i.py"))
    try:
        with arb.use("a") as p:
            assert p is pipes["a"] and arb.on_gpu == "a"
        with arb.use("b"):
            pass
        assert pipes["a"].device == "cpu" and arb.on_gpu == "b"
        assert ("to", "a", "cpu") in arb.events
        with arb.use("trellis") as w:
            assert w.alive() and w.loaded
            assert pipes["b"].device == "cpu" and arb.on_gpu is None
        with arb.use("t2i") as w2:
            assert w2.alive()
            assert not arb.workers["trellis"].alive(), "換 t2i 時要關掉 trellis"
        assert ("stop", "trellis") in arb.events
        with arb.use("a"):
            assert pipes["a"].device == "cuda"
            assert not arb.workers["t2i"].alive()
        # 錯誤時鎖要放掉
        try:
            with arb.use("b"):
                raise ValueError("boom")
        except ValueError:
            pass
        assert arb.lock.acquire(blocking=False)
        arb.lock.release()
    finally:
        arb.shutdown()


def test_reaper():
    arb = gpu.Arbiter(fake=True, log=lambda *a: None)
    arb.register_worker("t2i", worker("t2i", "worker_t2i.py"))
    try:
        with arb.use("t2i"):
            pass
        assert arb.reap_idle(3600) == []
        # 生成中（鎖被拿走）不能關
        arb.lock.acquire()
        import threading
        res = []
        t = threading.Thread(target=lambda: res.append(arb.reap_idle(0)))
        t.start()
        t.join()
        arb.lock.release()
        assert res == [[]], res
        time.sleep(0.05)
        assert arb.reap_idle(0) == ["t2i"]
        assert not arb.workers["t2i"].alive()
    finally:
        arb.shutdown()


def test_reaper_thread():
    """背景執行緒真的會在閒置後關掉 worker（app 裡用 IMG3D_WORKER_IDLE 秒，預設 600）。"""
    arb = gpu.Arbiter(fake=True, log=lambda *a: None)
    arb.register_worker("trellis", worker("trellis", "worker_trellis.py"))
    try:
        with arb.use("trellis") as w:
            assert w.alive()
        arb.start_reaper(idle_secs=1, every=1)
        for _ in range(50):
            if not w.alive():
                break
            time.sleep(0.1)
        assert not w.alive() and ("reap", "trellis") in arb.events
    finally:
        arb.shutdown()


# ───────────────────────── 作品庫 ─────────────────────────

def test_store_ids_and_safety():
    out = os.path.join(TMP, "outputs")
    os.makedirs(out)
    gid, d = store.new_id(out)
    assert store.ID_RE.match(gid), gid
    meta = store.base_meta(gid, "single", "hunyuan21")
    store.write_meta(d, meta)
    assert store.entry_dir(out, gid) == os.path.realpath(d)
    for bad in ("../outputs", "..", "20261117-153012-a3f/..", "/etc", gid + "/", "20261117-153012-zzz", None):
        assert store.entry_dir(out, bad) is None, bad
    assert not store.delete_entry(out, "../" + gid)
    assert [m["id"] for m in store.list_entries(out)] == [gid]
    assert store.list_entries(out, model="triposg") == []
    store.update_meta(out, gid, favorite=True)
    assert store.list_entries(out, favorites_only=True)[0]["favorite"] is True
    assert meta["created"].endswith("+08:00")
    assert store.delete_entry(out, gid) and not os.path.exists(d)


def test_migrate_flat():
    out = os.path.join(TMP, "old")
    os.makedirs(out)
    import trimesh
    m = trimesh.creation.box()
    m.export(os.path.join(out, "20261117-010203.glb"))
    m.export(os.path.join(out, "20261117-010203-80mm.stl"))
    Image.new("RGB", (50, 50), "red").save(os.path.join(out, "20261117-010203-input.png"))
    m.export(os.path.join(out, "20261117-020000.glb"))
    Image.new("RGB", (50, 50), "blue").save(os.path.join(out, "20261117-020000-input-front.png"))
    Image.new("RGB", (50, 50), "blue").save(os.path.join(out, "20261117-020000-input-back.png"))
    assert store.migrate_flat(out, log=lambda *a: None) == 2
    assert store.migrate_flat(out, log=lambda *a: None) == 0, "重跑不能再搬"
    e = {x["id"]: x for x in store.list_entries(out)}
    a, b = e["20261117-010203-000"], e["20261117-020000-000"]
    assert a["model"] == "triposg" and a["mode"] == "single"
    assert a["files"] == {"glb": "20261117-010203-000.glb", "stl": ["20261117-010203-000-80mm.stl"],
                          "thumb": "thumb.jpg"}, a["files"]
    assert a["created"] == "2026-11-17T09:02:03+08:00", a["created"]
    assert b["model"] == "hunyuan2mv" and b["mode"] == "multi" and sorted(b["views"]) == ["back", "front"]
    assert os.path.exists(os.path.join(out, "20261117-020000-000", "input-front.png"))
    assert [f for f in os.listdir(out) if os.path.isfile(os.path.join(out, f))] == []


# ───────────────────────── 提示詞 ─────────────────────────

def test_prompt():
    import app
    p = app.build_prompt("一隻柴犬。", "公仔／玩具")
    assert p.startswith("一隻柴犬。單一物體") and "純白色背景" in p and "公仔" in p, p
    e = app.build_prompt("a shiba dog", "低多邊形")
    assert e.startswith("a shiba dog. A studio product photo") and "Low-poly" in e, e


# ───────────────────────── 第二輪：列印前整理 ─────────────────────────

def _holey_sphere_with_floater():
    import trimesh
    m = trimesh.creation.icosphere(4)
    m.update_faces(m.triangles_center[:, 2] < 0.9)          # 頂端破一個大洞
    m.remove_unreferenced_vertices()
    fl = trimesh.creation.icosphere(1, radius=0.05)
    fl.apply_translation([3, 0, 0])                         # 漂浮碎塊
    dup = trimesh.Trimesh(m.vertices, np.vstack([m.faces, m.faces[:20]]), process=False)   # 20 個重複面
    return trimesh.util.concatenate([dup, fl])


def test_repair_known_defects():
    import printprep as pp
    bad = _holey_sphere_with_floater()
    assert not bad.is_watertight
    fixed, info = pp.repair(bad, log=lambda *a: None)
    assert fixed.is_watertight and info["watertight_after"] and not info["watertight_before"], info
    st = {s["stage"]: s for s in info["steps"]}
    assert st["clean"]["faces_removed"] == 20, st["clean"]
    assert st["floaters"]["dropped"] == 1, st["floaters"]
    assert "meshfix" in st and "error" not in st["meshfix"], st
    assert info["changed"]
    assert len(fixed.split(only_watertight=False)) == 1
    s = pp.repair_summary(info)
    assert "漂浮碎塊" in s and "MeshFix" in s, s


def _shells(m):
    return len(m.split(only_watertight=False))


def test_repair_drops_inner_shell():
    """第四輪 A3：TRELLIS.2 重建外殼的「內層殼」（反向、包在裡面）要被刪掉，不靠 union。"""
    import trimesh
    import printprep as pp
    outer = trimesh.creation.icosphere(3, 1.0)
    inner = trimesh.creation.icosphere(3, 0.97)
    inner.invert()
    double = trimesh.util.concatenate([outer, inner])
    for no_union in (False, True):
        saved = dict(pp._LIBS)
        if no_union:
            pp._LIBS["manifold3d"] = None          # 證明不靠 manifold3d 的合併
        try:
            fixed, info = pp.repair(double, log=lambda *a: None)
        finally:
            pp._LIBS.clear()
            pp._LIBS.update(saved)
        st = {x["stage"]: x for x in info["steps"]}
        assert st["cavities"]["dropped"] == 1, st["cavities"]
        assert _shells(fixed) == 1 and fixed.is_watertight
        assert abs(fixed.volume / outer.volume - 1) < 0.01, fixed.volume
        assert "union" not in st, "只剩一個殼，不用合併"
        assert info["changed"] and "刪掉 1 個內層殼" in pp.repair_summary(info)
    # 兩顆朝外的球並排：都留
    a = trimesh.creation.icosphere(2, 1.0)
    b = trimesh.creation.icosphere(2, 1.0)
    b.apply_translation([3, 0, 0])
    _m, ci = pp._cavities(trimesh.util.concatenate([a, b]))
    assert ci["dropped"] == 0 and ci["shells"] == 2, ci
    # 朝外的球包在朝外的球裡：方向一樣，留給 union
    c = trimesh.creation.icosphere(2, 0.5)
    _m, ci = pp._cavities(trimesh.util.concatenate([trimesh.creation.icosphere(2, 1.0), c]))
    assert ci["dropped"] == 0, ci
    # 一張平的開放面（體積 0）＋旁邊一顆反向小球：最外層不是實心 → 不做
    sheet = trimesh.Trimesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    small = trimesh.creation.icosphere(1, 0.1)
    small.invert()
    _m, ci = pp._cavities(trimesh.util.concatenate([sheet, small]))
    assert ci["dropped"] == 0 and "skipped" in ci, ci
    # 要刪的面積太多 → 不做
    in1, in2 = trimesh.creation.icosphere(3, 0.98), trimesh.creation.icosphere(3, 0.96)
    in1.invert()
    in2.invert()
    _m, ci = pp._cavities(trimesh.util.concatenate([trimesh.creation.icosphere(3, 1.0), in1, in2]))
    assert ci["dropped"] == 0 and "rejected" in ci, ci
    # 沒有面的孤立點不能被當成「最外層」
    lone = trimesh.Trimesh(np.vstack([double.vertices, [[50.0, 50.0, 50.0]]]), double.faces, process=False)
    _m, ci = pp._cavities(lone)
    assert ci["dropped"] == 1, ci
    # 公開版出錯不會丟例外
    _m, ci = pp.drop_cavities(None)
    assert "error" in ci


def test_trellis_goal_faces():
    """第四輪 A7：重建外殼時 GPU 簡化預算加倍；面數上限 0 也最多 200 萬面。"""
    import subprocess
    code = ("import worker_trellis as w, sys; "
            "sys.stderr.write(repr([w._goal_faces(50000, True), w._goal_faces(50000, False), "
            "w._goal_faces(0, True), w._goal_faces(0, False), w.MAX_FACES]))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=POD)
    assert r.stderr.strip().endswith("[100000, 50000, 2000000, 2000000, 2000000]"), r.stderr


def test_trellis_single_shell():
    """第四輪 A3：假 TRELLIS.2（重建外殼開）就算「自動修補」關掉，存出來也只有一個殼。"""
    app = _fake_app("trellis-shell")
    img = rgba_png(os.path.join(TMP, "ts.png"))
    rgba = Image.open(img).convert("RGBA")
    d, meta = app.new_entry("single", "trellis2")
    app.store_input(img, d, rgba)
    p = app.model_params("trellis2", 12, 7.5, 384, "512", True, 0, 3, "draft")
    app.generate_one("trellis2", d, meta, rgba, p, {"longest": 80, "repair": False, "render": False}, _noprog)
    m = store.read_meta(d)
    assert m["result"]["print"]["shells"] == 1, m["result"]["print"]
    assert m["metrics"]["cavities"]["dropped"] == 1, m["metrics"]
    assert "刪掉 1 個包在裡面的內層殼" in app.result_md(m)
    assert m["repair"] == {"off": True}


def test_repair_union_and_clean_mesh_untouched():
    import printprep as pp
    import trimesh
    a = trimesh.creation.icosphere(3)
    b = trimesh.creation.icosphere(3)
    b.apply_translation([0.8, 0, 0])
    fixed, info = pp.repair(trimesh.util.concatenate([a, b]), log=lambda *a: None)
    st = {s["stage"]: s for s in info["steps"]}
    assert st["union"]["shells_before"] == 2 and st["union"]["shells_after"] == 1, st
    assert fixed.is_watertight and pp.is_manifold(fixed)
    ok, info2 = pp.repair(trimesh.creation.icosphere(3), log=lambda *a: None)
    assert not info2["changed"] and pp.repair_summary(info2) == "不用修", info2


def test_repair_voxel_fallback_and_library_failure():
    import printprep as pp
    import trimesh
    saved = dict(pp._LIBS)
    try:
        pp._LIBS["pymeshfix"] = None                    # 沒有 MeshFix → 最後手段：體素重建
        m = trimesh.creation.icosphere(3)
        m.update_faces(m.triangles_center[:, 2] < 0.3)  # 很大的洞（trimesh 補不起來）
        m.remove_unreferenced_vertices()
        fixed, info = pp.repair(m, faces_cap=5000, log=lambda *a: None)
        st = {s["stage"]: s for s in info["steps"]}
        assert st["meshfix"]["skipped"], st
        assert "voxel" in st and "error" not in st["voxel"], st
        assert fixed.is_watertight, "體素重建一定封閉"
        assert st["voxel"]["reduced"] and len(fixed.faces) < 8000, st["voxel"]   # 7 萬面 → 簡化到約 5000（保留拓樸會多一點）
        # 一個套件壞掉（丟例外）不能讓整個修補失敗
        pp._LIBS["pymeshfix"] = saved.get("pymeshfix")
        orig = pp._meshfix
        pp._meshfix = lambda x: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            fixed2, info2 = pp.repair(m, voxel_fallback=False, log=lambda *a: None)
        finally:
            pp._meshfix = orig
        st2 = {s["stage"]: s for s in info2["steps"]}
        assert st2["meshfix"]["error"] == "boom", st2
        assert len(fixed2.faces) > 0 and not info2["watertight_after"]
        # 第三輪：球的上面 30%（z > 0.4）整個拿掉、沒有 MeshFix
        pp._LIBS["pymeshfix"] = None
        cup = trimesh.creation.icosphere(4)
        cup.update_faces(cup.triangles_center[:, 2] < 0.4)
        cup.remove_unreferenced_vertices()
        h = 0.6                                           # 拿掉的球冠高度
        below = 4 / 3 * np.pi - np.pi * h * h * (3 - h) / 3   # 平面以下的體積（完美重建的上限，約全球的 78%）
        if pp._lib("igl") is not None:
            fx, inf = pp.repair(cup, faces_cap=20000, log=lambda *a: None)
            vx = [x for x in inf["steps"] if x["stage"] == "voxel"][0]
            assert vx["method"] == "winding" and fx.is_watertight and "rejected" not in vx, vx
            assert fx.volume >= 0.95 * below, (fx.volume, below)     # 實心，不是薄殼
            assert "繞數" in pp.repair_summary(inf)
        else:
            print("      （這台沒有 libigl：跳過「繞數」那一半）")
        pp._LIBS["igl"] = None                            # 沒有 libigl → 舊的體素做法 → 只有一層薄殼
        fx2, inf2 = pp.repair(cup, faces_cap=20000, log=lambda *a: None)
        vx2 = [x for x in inf2["steps"] if x["stage"] == "voxel"][0]
        assert vx2["method"] == "voxel" and vx2.get("thin_shell"), vx2
        lines = "\n".join(pp.report_lines(pp.report(pp.to_printable(fx2, 50), thin=False), inf2))
        assert "用了最後手段重建外殼" in lines and "只重建出一層薄殼" in lines, lines
    finally:
        pp._LIBS.clear()
        pp._LIBS.update(saved)


def test_flat_base_and_report():
    import printprep as pp
    import trimesh
    m = trimesh.creation.icosphere(4)                    # 球：底部本來沒有平面
    info = {}
    pm = pp.to_printable(m, 80, 10, info)
    assert info["flat"]["how"] == "manifold3d", info
    assert pm.is_watertight and abs(max(pm.extents) - 80) < 1e-6
    assert abs(pm.bounds[0][2]) < 1e-9
    assert info["flat"]["base_mm2"] > 100, info          # 切出一個平底
    assert pp.base_area(pp.to_printable(m, 80)) < 1.0    # 沒削就幾乎沒有平底
    cube = trimesh.creation.box([1, 1, 1])
    rep = pp.report(pp.to_printable(cube, 20))
    assert rep["watertight"] and rep["manifold"] and rep["shells"] == 1, rep
    assert abs(rep["volume_cm3"] - 8.0) < 0.01, rep      # 20 mm 立方 = 8 cm³
    assert rep["bbox_mm"] == [20.0, 20.0, 20.0]
    assert rep["thin"]["below_frac"] == 0 and rep["thin"]["min_mm"] > 19, rep
    plate = trimesh.creation.box([40, 40, 0.5])          # 0.5 mm 薄板
    th = pp.thickness(plate)
    assert th["p5_mm"] < 0.6 and th["below_frac"] > 0.9, th
    lines = "\n".join(pp.report_lines(rep, None, {"pct": 5, "base_mm2": 100}))
    assert "8.0 cm³" in lines and "底部削平 5%" in lines, lines
    # 不封閉 → 體積算不準
    opened = trimesh.creation.box([1, 1, 1])
    opened.update_faces(opened.face_normals[:, 2] < 0.5)
    rep2 = pp.report(opened, thin=False)
    assert rep2["volume_cm3"] is None and not rep2["watertight"]


# ───────────────────────── 第二輪：縮圖算圖 ─────────────────────────

def test_render_depth_and_thumb():
    import render
    import trimesh
    front = trimesh.creation.box([1, 1, 0.2])
    front.apply_translation([0, 0, 1])                   # 靠近相機（+Z）
    back = trimesh.creation.box([2, 2, 0.2])
    back.apply_translation([0, 0, -1])
    both = trimesh.util.concatenate([front, back])
    v = both.vertices * 0.95                            # 後面的大方塊蓋滿整張，前面的只在中間
    size = 64
    sv = np.stack([size / 2 + v[:, 0] * size / 2, size / 2 - v[:, 1] * size / 2, v[:, 2]], axis=1)
    fid = render._raster(sv, both.faces, size)
    nf = len(front.faces)
    assert fid[size // 2, size // 2] < nf, "中間應該看到前面的方塊"
    assert fid[3, 3] >= nf, "角落只有後面的大方塊"
    out = os.path.join(TMP, "thumb.jpg")
    photo = Image.new("RGBA", (100, 100), (200, 50, 50, 255))
    render.model_thumb(trimesh.creation.icosphere(3), out, photo)
    im = np.asarray(Image.open(out))
    assert im.shape == (384, 384, 3)
    bg = np.array(render.BG)
    assert (np.abs(im.astype(int) - bg).sum(-1) > 30).mean() > 0.2, "要畫出東西"
    assert im[384 - 40, 40, 0] > 150 and im[384 - 40, 40, 1] < 120, "左下角是原圖（紅）"


# ───────────────────────── 第二輪：閒置自動停機 ─────────────────────────

class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_idle_guard():
    import idle_guard as ig
    clk = _Clock()
    st = ig.FakeStopper()
    busy = {"v": False}
    g = ig.IdleGuard(60, st, extend_secs=1800, busy_fn=lambda: busy["v"], log=lambda *a: None, clock=clk)
    assert g.state == "armed" and abs(g.remaining() - 60) < 1e-6
    clk.t += 30
    g.touch()
    assert abs(g.remaining() - 60) < 1e-6, "有操作就重新倒數"
    clk.t += 61
    busy["v"] = True                                     # 顯卡鎖被拿走 = 生成中
    assert not g.check() and st.calls == 0
    busy["v"] = False
    with g.job():
        clk.t += 500
        assert not g.check() and st.calls == 0, "生成中絕對不停"
    assert abs(g.remaining() - 60) < 1e-6, "生成結束重新倒數"
    g.extend()
    assert abs(g.remaining() - 1860) < 1e-6
    clk.t += 1861
    assert g.check() and st.calls == 1 and g.state == "stopped"
    try:
        with g.job():
            pass
        raise AssertionError("停機後不能再開始生成")
    except RuntimeError:
        pass
    assert not g.check() and st.calls == 1, "只停一次"
    # 停機失敗 → failed；延長 → 再試
    class Bad:
        def available(self):
            return True, "x"

        def stop(self):
            return False, "API 401"
    g2 = ig.IdleGuard(10, Bad(), log=lambda *a: None, clock=clk)
    clk.t += 11
    assert not g2.check() and g2.state == "failed" and "401" in g2.message
    g2.extend()
    assert g2.state == "armed"
    # 0 分鐘 = 關掉；不能停 = unavailable（不會當掉）
    assert ig.IdleGuard(0, st, clock=clk).state == "off"
    u = ig.IdleGuard(10, ig.RunpodStopper(pod_id=None, keys=[]), clock=clk, log=lambda *a: None)
    assert u.state == "unavailable" and "RUNPOD_POD_ID" in u.message
    clk.t += 100
    assert not u.check()


def test_runpod_stopper_commands():
    import idle_guard as ig
    rec = os.path.join(TMP, "rpc-args.txt")
    script = os.path.join(TMP, "runpodctl")
    with open(script, "w") as fh:     # 假的 runpodctl：新語法（pod stop）失敗，舊語法（stop pod）成功
        fh.write("#!/bin/sh\necho \"$@ key=$RUNPOD_API_KEY\" >> %s\n"
                 "[ \"$1\" = stop ] && exit 0\necho 'unknown command' >&2; exit 1\n" % rec)
    os.chmod(script, 0o755)
    s = ig.RunpodStopper(pod_id="abc123", keys=["podkey"], runpodctl=script, log=lambda *a: None)
    assert s.available()[0]
    ok, msg = s.stop()
    assert ok and "stop pod" in msg, msg
    with open(rec) as fh:
        lines = fh.read().splitlines()
    assert lines == ["pod stop abc123 key=podkey", "stop pod abc123 key=podkey"], lines
    # runpodctl 都失敗 → REST v2（/v2/pods/<id>/action，{"action": "stop"}）→ GraphQL。不會真的連 RunPod
    with open(script, "w") as fh:
        fh.write("#!/bin/sh\necho \"$@\" >> %s\nexit 1\n" % rec)
    calls = []

    def fake_http(url, key, body=None, graphql=False):
        calls.append((url, key, json.dumps(body)))
        if "graphql" in url:
            return True, '{"data": {"podStop": {"id": "abc123"}}}'
        return False, "HTTP 401"
    s4 = ig.RunpodStopper(pod_id="abc123", keys=["podkey", "userkey"], runpodctl=script, log=lambda *a: None)
    s4._http = fake_http
    ok, msg = s4.stop()
    assert ok and "GraphQL" in msg, msg
    assert calls[0] == ("https://api.runpod.io/v2/pods/abc123/action", "podkey", '{"action": "stop"}'), calls
    assert not any("rest.runpod.io" in c[0] or "/v1/" in c[0] for c in calls), calls
    calls.clear()
    s4._http = lambda url, key, body=None, graphql=False: (calls.append((url, key, json.dumps(body))) or (False, "x"))
    assert not s4.stop()[0] and len(calls) == 4, calls          # 兩把金鑰 × (REST v2, GraphQL)
    with open(rec) as fh:
        argv_all = fh.read()
    for bad in ("terminate", "delete", "remove"):
        assert bad not in argv_all.lower() and not any(bad in (c[0] + c[2]).lower() for c in calls), bad
    import inspect as ins
    assert "rest.runpod.io/v1" not in ins.getsource(ig.RunpodStopper.stop)
    # 自訂指令（測試替身）
    flag = os.path.join(TMP, "stopped.flag")
    s2 = ig.RunpodStopper(cmd="touch %s" % flag)
    assert s2.available()[0] and s2.stop()[0] and os.path.exists(flag)
    # 沒有金鑰、runpodctl 全失敗 → 回報失敗（不會丟例外）
    with open(script, "w") as fh:
        fh.write("#!/bin/sh\nexit 1\n")
    s3 = ig.RunpodStopper(pod_id="abc123", keys=[], runpodctl=script, log=lambda *a: None)
    ok, msg = s3.stop()
    assert not ok and "失敗" in msg
    # from_env：使用者的金鑰檔排在 Pod 自己的金鑰後面
    kf = os.path.join(TMP, "runpod_key.txt")
    with open(kf, "w") as fh:
        fh.write("userkey\n")
    old = {k: os.environ.get(k) for k in ("RUNPOD_POD_ID", "RUNPOD_API_KEY", "IMG3D_STOP_CMD")}
    try:
        os.environ.update(RUNPOD_POD_ID="p1", RUNPOD_API_KEY="podkey")
        os.environ.pop("IMG3D_STOP_CMD", None)
        e = ig.RunpodStopper.from_env(kf)
        assert e.pod_id == "p1" and e.keys[:2] == ["podkey", "userkey"], e.keys
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_activity_wrapper_keeps_signature():
    import inspect as ins
    import gradio as gr
    import app
    import idle_guard as ig
    clk = _Clock()
    app.GUARD = ig.IdleGuard(60, ig.FakeStopper(), clock=clk, log=lambda *a: None)
    try:
        def gen(a, progress=gr.Progress()):
            yield a
            yield a + 1

        def sel(ids, evt: gr.SelectData):
            return ids

        wg, ws = app._touching(gen), app._touching(sel)
        assert ins.isgeneratorfunction(wg) and not ins.isgeneratorfunction(ws)
        assert list(ins.signature(wg).parameters) == ["a", "progress"]
        from gradio import utils as gu
        assert gu.get_type_hints(ws)["evt"] is gr.SelectData
        clk.t += 50
        assert list(wg(1)) == [1, 2]
        assert abs(app.GUARD.remaining() - 60) < 1e-6, "操作後重新倒數"
    finally:
        app.GUARD = None


# ───────────────────────── 第二輪：圖片前處理 ─────────────────────────

def _img(path, size, shapes):
    from PIL import ImageDraw
    rng = np.random.default_rng(1)
    im = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(im)
    for kind, box, color in shapes:
        (d.ellipse if kind == "e" else d.rectangle)(box, fill=color)
    a = np.asarray(im).astype(np.int16)
    fg = a.min(axis=2, keepdims=True) < 235
    a = np.clip(a + rng.integers(-20, 20, a.shape) * fg, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(path)
    return path


def test_preprocess_checks_and_rescue():
    import preprocess as prep
    prep.configure(fake=True, log=lambda *a: None)
    prep._CACHE.clear()
    ok = _img(os.path.join(TMP, "ok.png"), (900, 900), [("e", (250, 200, 650, 750), (230, 180, 40))])
    two = _img(os.path.join(TMP, "two.png"), (900, 900),
               [("e", (120, 250, 520, 850), (200, 60, 60)), ("r", (600, 300, 899, 700), (60, 160, 90))])
    r = prep.raw(ok)
    rgba, ck, info = prep.apply(r)
    assert ck == [] and info["cutout_model"] == "BiRefNet（假）" and info["upscaled"] is None, (ck, info)
    r2 = prep.raw(two)
    _, ck2, _ = prep.apply(r2)
    assert {c["code"] for c in ck2} == {"border", "multi"}, ck2
    rgba3, ck3, info3 = prep.apply(r2, keep_largest=True, grow=-3)
    assert ck3 == [] and info3["keep_largest"], ck3
    a_full = (np.asarray(prep.apply(r2, keep_largest=True)[0])[..., 3] > 127).sum()
    a_shrunk = (np.asarray(rgba3)[..., 3] > 127).sum()
    assert a_shrunk < a_full, "往內縮要變小"
    assert prep.raw(two) is r2, "同一張圖要用快取"
    assert "✅" in prep.advice_md([], info) and "⚠️" in prep.advice_md(ck2, info)


def test_preprocess_closer_cut():
    """第九輪：主體只佔照片一半 → 從原始照片（不是縮小的那張）裁近再去背；佔滿的不動；裁近變差 → 用第一次的。"""
    import preprocess as prep
    prep.configure(fake=True, log=lambda *a: None)
    prep._CACHE.clear()
    p = _img(os.path.join(TMP, "far.png"), (4000, 4000), [("e", (1500, 1300, 2500, 2700), (60, 120, 220))])
    r = prep.raw(p)
    b = prep.bbox(r["mask"])
    assert r["close"] and r["close"]["from_px"] in range(695, 706) and abs(r["close"]["to_px"] - 1400) < 15, r["close"]
    assert abs((b[3] - b[1]) - 1400) < 15 and r["rgb"].size == r["mask"].shape[::-1], (b, r["rgb"].size)
    me = {}
    prep.checks(r["rgb"], r["mask"], r["src_size"], measures=me, close=r["close"])
    assert abs(me["subject_frac"] - 0.35) < 0.01, me                       # 佔多少照原本的照片算
    full = _img(os.path.join(TMP, "near.png"), (1000, 1000), [("e", (60, 60, 940, 940), (60, 120, 220))])
    assert prep.raw(full)["close"] is None
    was = prep.cut_alpha
    try:                                                                    # 第二次只看到一小塊
        prep.cut_alpha = lambda im: (np.pad(np.full((40, 40), 255, np.uint8), ((0, im.height - 40), (0, im.width - 40))), "x", "") \
            if im.width < 2000 else was(im)
        prep._CACHE.clear()
        r2 = prep.raw(p)
    finally:
        prep.cut_alpha = was
        prep._CACHE.clear()
    b2 = prep.bbox(r2["mask"])
    assert r2["close"] is None and r2["rgb"].size == (2000, 2000) and abs((b2[3] - b2[1]) - 700) < 10, (r2["close"], b2)


def test_preprocess_upscale_and_fallbacks():
    import preprocess as prep
    prep.configure(fake=True, log=lambda *a: None)
    small = _img(os.path.join(TMP, "small.png"), (1200, 1200), [("e", (520, 500, 700, 690), (60, 120, 220))])
    prep._CACHE.clear()
    r = prep.raw(small)
    up = r["upscaled"]
    assert up and up["factor"] == 4 and up["from_px"] < 200, up      # 主體 < 200 px → 放大 4 倍
    assert max(r["rgb"].size) >= 4 * up["from_px"]
    old = {k: os.environ.get(k) for k in ("IMG3D_FAKE_NO_ESRGAN", "IMG3D_FAKE_BIREFNET_FAIL")}
    try:
        os.environ["IMG3D_FAKE_NO_ESRGAN"] = "1"              # 沒裝放大模型 → 照原圖，不會失敗
        prep._CACHE.clear()
        r2 = prep.raw(small)
        assert r2["upscaled"] is None
        _, ck, _ = prep.apply(r2)
        assert "small" in {c["code"] for c in ck}, ck
        os.environ["IMG3D_FAKE_BIREFNET_FAIL"] = "1"          # BiRefNet 壞掉 → 退回 RMBG-1.4
        prep._CACHE.clear()
        r3 = prep.raw(small)
        assert r3["model"] == "RMBG-1.4（假）" and "BiRefNet 失敗" in r3["note"], r3["model"]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        prep._CACHE.clear()


# ───────────────────────── 第二輪：存檔、量測紀錄、候選、評分 ─────────────────────────

def test_prep_waits_for_gpu():
    """第四輪 A6：生成中（顯卡鎖被拿走）上傳照片，去背要等那個模型呼叫做完，不能搶顯示記憶體。"""
    import threading
    import preprocess as prep
    app = _fake_app("gate")
    assert prep.CFG["gate"] is app.ARB.lock
    p1 = _img(os.path.join(TMP, "gate1.png"), (400, 300), [("e", (120, 60, 280, 240), (200, 40, 40))])
    held = threading.Event()

    def hold():
        with app.ARB.lock:
            held.set()
            time.sleep(1.0)

    th = threading.Thread(target=hold)
    th.start()
    held.wait(5)
    t0 = time.time()
    cut, md = app.prep_preview(p1, False, 0, True)
    th.join()
    assert time.time() - t0 >= 0.8 and cut is not None, md
    first = dict([v for k, v in prep._CACHE.items() if k[0] == p1][0])
    assert first["waited"] >= 0.8, first["waited"]
    r = prep.raw(p1, True)                      # 快取：這次沒有用到顯卡
    assert r["waited"] == 0.0
    # 鎖是空的：幾乎不用等
    p2 = _img(os.path.join(TMP, "gate2.png"), (400, 300), [("e", (100, 50, 300, 250), (40, 40, 200))])
    prep.raw(p2, True)
    second = [v for k, v in prep._CACHE.items() if k[0] == p2][0]
    assert second["waited"] < 0.2, second["waited"]
    # 等超過 2 秒才在檢查結果提一句
    _rgba, ck, info = prep.apply(dict(first, waited=3.4))
    assert "等了 3 秒" in prep.advice_md(ck, info)
    assert "等了" not in prep.advice_md(ck, prep.apply(first)[2] | {"waited": 0.9})


def test_cutout_padding_keeps_alpha_valid():
    """第四輪 A14：主體塞滿整張圖（幾乎沒有全透明）→ 存 cutout.png 前四周補透明邊，TripoSG 才會用我們的去背。"""
    app = _fake_app("pad")
    full = Image.new("RGBA", (200, 100), (10, 120, 200, 255))
    full.paste((250, 20, 20, 255), (20, 20, 60, 60))
    src = os.path.join(TMP, "pad-src.png")
    full.save(src)
    d, _meta = app.new_entry("single", "triposg")
    saved = app.store_input(src, d, full)
    on_disk = Image.open(os.path.join(d, "cutout.png")).convert("RGBA")
    a = np.asarray(on_disk)[..., 3]
    assert (a == 0).mean() >= 0.03 and on_disk.size == (240, 140), on_disk.size
    box = on_disk.getchannel("A").getbbox()
    assert np.array_equal(np.asarray(on_disk.crop(box)), np.asarray(full)), "主體內容不能變"
    assert saved.size == on_disk.size
    ok = Image.open(rgba_png(os.path.join(TMP, "pad-ok.png")))
    assert app.pad_alpha(ok) is ok, "本來就有透明背景的不用補"


def test_refuses_open_bind():
    """第四輪 A12：沒有密碼又不是只聽本機 → 不啟動（結束代碼 2）。"""
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "IMG3D_PASSWORD"}
    env.update(IMG3D_REQUIRE_PASSWORD="1", OUT_DIR=os.path.join(TMP, "nopw", "outputs"),
               IMG3D_LOG_DIR=os.path.join(TMP, "nopw"))
    r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--host", "0.0.0.0", "--port", "7999"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 2 and "沒有設密碼" in r.stdout, (r.returncode, r.stdout[-500:], r.stderr[-500:])
    # --refine 不開網頁，不能被密碼檢查擋住（2026-11-30 實機：在 Pod 上一跑就「沒有設密碼，不啟動」）。
    # 作品編號是亂給的 → 走到二次精修本身才失敗（代碼 1），不是代碼 2
    r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--host", "0.0.0.0", "--refine",
                        "20000101-000000-abc"], capture_output=True, text=True, env=env, timeout=120)
    assert "沒有設密碼" not in r.stdout and r.returncode == 1 and "二次精修失敗" in r.stdout, \
        (r.returncode, r.stdout[-500:], r.stderr[-500:])


def test_write_outputs_meta_and_candidates():
    import app
    out = os.path.join(TMP, "out2")
    os.makedirs(out)
    gid, d = store.new_id(out)
    meta = store.base_meta(gid, "single", "triposg")
    meta["params"] = {"seed": 1, "faces": 0, "preset": "draft"}
    meta["prep"] = {"cutout_model": "BiRefNet", "secs": 0.5}
    Image.new("RGBA", (64, 64), (200, 50, 50, 255)).save(os.path.join(d, "cutout.png"))
    view, files = app.write_outputs(d, meta, _holey_sphere_with_floater(),
                                    {"longest": 60, "repair": True, "flat": 5}, 3.0,
                                    {"faces_raw": 9999, "stages": {"load": 1.0, "generate": 2.0},
                                     "vram_peak_gb": 7.5})
    m = store.read_meta(d)
    names = sorted(os.path.basename(f) for f in files)
    assert names == sorted([gid + ".glb", gid + "-60mm.stl", gid + "-raw.glb"]), names
    assert m["files"]["raw"] == gid + "-raw.glb" and m["thumb_kind"] == "render"
    assert m["repair"]["watertight_after"] and m["result"]["watertight"]
    assert m["result"]["print"]["shells"] == 1 and m["result"]["print"]["volume_cm3"] > 0
    assert m["result"]["flat"]["pct"] == 5
    mt = m["metrics"]
    for k in ("load", "generate", "repair", "export", "report", "render"):
        assert k in mt["stages_s"], mt
    assert mt["vram_peak_gb"] == 7.5 and mt["faces_raw"] == 9999 and mt["preset"] == "draft"
    assert mt["watertight_before"] is False and mt["watertight_after"] is True
    assert "floaters" in mt["repair_steps"] and "meshfix" in mt["repair_steps"], mt["repair_steps"]
    assert m["stl_reports"]["60"]["watertight"]
    md = app.result_md(m)
    assert "草稿" in md and "（修補後）" in md and "底部削平 5%" in md, md
    # 候選：收藏的不刪；評分統計
    gid2, d2 = store.new_id(out)
    m2 = store.base_meta(gid2, "single", "triposg")
    m2.update(candidate=True, favorite=True, rating=2)
    store.write_meta(d2, m2)
    store.update_meta(out, gid, candidate=True, rating=4)
    assert store.candidate_ids(out) == [gid]
    summ = store.rating_summary(store.list_entries(out))
    assert summ[("TripoSG", "draft")] == (4.0, 1) and summ[("TripoSG", "fine")] == (2.0, 1), summ
    assert store.delete_candidates(out) == 1
    assert [x["id"] for x in store.list_entries(out)] == [gid2]


# ───────────────────────── 第三輪：共用 ─────────────────────────

def _env(**kv):
    """暫時設環境變數（None = 刪掉）。回傳還原用的 dict。"""
    old = {k: os.environ.get(k) for k in kv}
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    return old


def _restore(old):
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _fake_app(name):
    """app 模組設成假模式、輸出到暫存資料夾（不啟動網頁）。回傳 app。"""
    import app
    import notify
    import preprocess as prep
    root = os.path.join(TMP, name)
    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    app.FAKE = True
    app.FAKE_SECS = 0.05
    app.OUT_DIR = os.path.join(root, "outputs")
    app.LOG_DIR = root
    app.PREFS_PATH = os.path.join(root, "prefs.json")
    app._PREFS_CACHE.update(mtime=None, data=None)
    app._AUTO_CACHE.update(t=0.0, v=None)
    app.NOTE = notify.Notifier("", "")
    app.GUARD = None
    app.PLATFORM = None
    app.detect_models()
    prep.configure(fake=True, log=lambda *a: None)
    prep._CACHE.clear()
    if app.ARB is None:
        app.setup_arbiter()
    return app


def _noprog(*a, **k):
    return None


# ───────────────────────── 第三輪：設定檔、自動選模型 ─────────────────────────

def test_prefs_roundtrip():
    import prefs
    p = os.path.join(TMP, "prefs", "prefs.json")
    d = prefs.load(p, log=lambda *a: None)
    assert d["ui"]["model"] == "auto" and d["ui"]["preset"] == "draft" and d["ui"]["count"] == 4, d
    assert d["build_mm"] == [256, 256, 256] and d["telegram"]["min_secs"] == 45
    out = prefs.save(p, {"ui": {"count": 2}, "price_usd_hr": 0.69}, log=lambda *a: None)
    assert out["ui"]["count"] == 2 and out["ui"]["model"] == "auto" and out["price_usd_hr"] == 0.69, out
    out = prefs.save(p, {"ui": {"size_mm": 120}}, log=lambda *a: None)
    assert out["ui"]["count"] == 2 and out["ui"]["size_mm"] == 120, "要合併，不是蓋掉"
    with open(p, encoding="utf-8") as fh:
        raw = json.load(fh)
    assert "checks" not in raw, "只存改過的，預設值不寫進檔案"
    assert not [f for f in os.listdir(os.path.dirname(p)) if f.endswith(".tmp")], "暫存檔要改名掉"
    with open(p, "w") as fh:
        fh.write("{壞掉")
    msgs = []
    d = prefs.load(p, log=msgs.append)
    assert d["ui"]["count"] == 4 and len(msgs) == 1, (d, msgs)
    prefs.load(p, log=msgs.append)
    assert len(msgs) == 1, "壞掉只記一次"
    out = prefs.save(p, {"ui": {"preset": "fine"}}, log=lambda *a: None)
    assert out["ui"]["preset"] == "fine" and prefs.load(p)["ui"]["preset"] == "fine"


def test_preferred_model_and_typical_secs():
    order = ["triposg", "hunyuan21", "trellis2"]
    avail = ["triposg", "hunyuan21", "trellis2"]

    def e(model, rating=None, picked=False, mode="single", total=None, preset="draft"):
        m = {"model": model, "mode": mode, "params": {"preset": preset}}
        if rating:
            m["rating"] = rating
        if picked:
            m["picked"] = True
        if total is not None:
            m["metrics"] = {"total_s": total}
        return m
    assert store.preferred_model([], avail, order) == ("triposg", "還沒有評分，先用最快的")
    # 規則 2：保留 ≥ 2 件的最多
    ents = [e("hunyuan21", picked=True), e("hunyuan21", picked=True), e("trellis2", picked=True)]
    assert store.preferred_model(ents, avail, order) == ("hunyuan21", "你最常保留它（2 件）")
    # 規則 1：評分 ≥ 3 件、平均最高（多張模式不算）
    ents += [e("trellis2", 5), e("trellis2", 4), e("trellis2", 4), e("triposg", 3), e("triposg", 3), e("triposg", 3),
             e("hunyuan2mv", 5, mode="multi")]
    k, why = store.preferred_model(ents, avail, order)
    assert k == "trellis2" and "4.3 星，3 件" in why, (k, why)
    assert store.preferred_model(ents, ["triposg", "hunyuan21"], order)[0] == "triposg", "沒裝的不能選"
    # 同分照 order
    tie = [e("hunyuan21", 4)] * 3 + [e("triposg", 4)] * 3
    assert store.preferred_model(tie, avail, order)[0] == "triposg"
    assert store.typical_secs([e("triposg", total=30)], "triposg", "draft") is None
    ents2 = [e("triposg", total=t) for t in (30, 50, 40, 1000)] + [e("triposg", total=999, preset="fine")]
    assert store.typical_secs(ents2, "triposg", "draft") == 45.0
    assert store.typical_secs(ents2, "triposg", "draft", n=3) == 40.0
    rs = store.repair_stats([{"metrics": {"repair_steps": ["clean", "voxel"], "watertight_after": True}},
                             {"metrics": {"repair_steps": ["clean"], "watertight_after": False}}, {}])
    assert rs == {"voxel": 1, "open": 1}, rs


def test_auto_resolves_and_records():
    app = _fake_app("auto")
    img = _img(os.path.join(TMP, "auto.png"), (600, 600), [("e", (150, 120, 450, 500), (230, 180, 40))])
    out = list(app.generate_single(img, "auto", 5000, 60, 99, 3.0, 256, "512", True, 7, False, "draft", 1,
                                   True, 0, False, 0, True, progress=_noprog))
    gid = out[-1][10]
    m = store.read_meta(os.path.join(app.OUT_DIR, gid))
    assert m["model"] == "triposg" and m["params"]["auto"] is True, m["params"]
    assert m["params"]["steps"] == app.PRESETS["triposg"]["draft"]["steps"], "自動不看進階設定（99 步）"
    assert "自動選了" in out[-1][2] and "下一步" in out[-1][2], out[-1][2]
    pf = app.P()["ui"]
    assert pf["model"] == "auto" and pf["preset"] == "draft" and pf["size_mm"] == 60, pf
    # 評分後「自動」改選 Hunyuan3D-2.1
    for i in range(3):
        gid2, d2 = store.new_id(app.OUT_DIR)
        mm = store.base_meta(gid2, "single", "hunyuan21")
        mm["rating"] = 5
        store.write_meta(d2, mm)
    app._AUTO_CACHE.update(t=0.0, v=None)
    assert app.resolve_model("auto")[0] == "hunyuan21"
    assert app.resolve_model("trellis2") == ("trellis2", "")
    assert "Hunyuan3D-2.1" in app.plan_md("auto", "draft", 4) and "× 4" in app.plan_md("auto", "draft", 4)
    hint = app.on_model_change("auto", "draft")[-1]
    assert hint.startswith("自動＝**Hunyuan3D-2.1**") and "你的評分最高" in hint, hint


def test_auto_first_and_second_model():
    """第九輪：沒有評分時「自動」先用 Hunyuan3D-2.1（草稿 TripoSG）；輪廓不夠像 → 換 TripoSG 再做，留比較像的；
    第二個失敗 → 第一個照樣有。"""
    app = _fake_app("autopic")
    img = _img(os.path.join(TMP, "autopic.png"), (600, 600), [("e", (150, 120, 450, 500), (230, 180, 40))])

    def go(preset="fine"):
        app._AUTO_CACHE.update(t=0.0, v=None)
        out = list(app.generate_single(img, "auto", 5000, 60, 99, 3.0, 256, "512", True, 7, False, preset, 1,
                                       True, 0, False, 0, True, progress=_noprog))[-1]
        return out, store.read_meta(os.path.join(app.OUT_DIR, out[10]))
    old = app.AUTO_RETRY, app.scoring.better
    assert "先用 **Hunyuan3D-2.1**" in app.on_model_change("auto", "fine")[-1]
    assert "Hunyuan3D-2.1" in app.plan_md("auto", "fine", 1) and "TripoSG" in app.plan_md("auto", "draft", 1)
    try:
        app.AUTO_RETRY = 0.0
        out, m = go()
        assert m["model"] == "hunyuan21" and "滑順" in out[2] and not m.get("candidate"), m["model"]
        app.AUTO_RETRY = 101.0                                 # 一定不夠像
        n = len(store.list_entries(app.OUT_DIR))
        assert go("draft")[1]["model"] == "triposg" and len(store.list_entries(app.OUT_DIR)) == n + 1, "草稿不多做"
        for win, want in ((1, "triposg"), (-1, "hunyuan21")):
            app.scoring.better = lambda a, b, cfg=None, _w=win: _w
            out, m = go()
            assert m["model"] == want and not m.get("candidate") and "又用 TripoSG 做了一次" in out[2], (want, m["model"])
            both = [e for e in store.list_entries(app.OUT_DIR) if e.get("group") == m["group"]]
            assert len(both) == 2 and [e["id"] for e in both if not e.get("candidate")] == [m["id"]], both
        run, gen = app.run_model, app.generate_one             # 第二個輪廓比較像、但扣分扣到沒比較好 → 要說為什麼沒留它

        def thin(model, d, m, *a, **k):
            r = gen(model, d, m, *a, **k)
            m["score"].update(sil=60.0 if model == "hunyuan21" else 80.0, pen_why=["thin:0.18"])
            return r
        app.generate_one = thin
        try:
            assert "但要扣分：太薄的地方 18 %" in go()[0][2]
        finally:
            app.generate_one = gen

        def broken(model, *a, **k):
            if model == "triposg":
                raise RuntimeError("壞了")
            return run(model, *a, **k)
        app.run_model = broken
        try:
            assert go()[1]["model"] == "hunyuan21"
        finally:
            app.run_model = run
    finally:
        app.AUTO_RETRY, app.scoring.better = old


def test_unexpected_error_is_friendly():
    import gradio as gr
    app = _fake_app("err")

    def boom(x):
        raise ValueError("座標是 NaN\nTraceback (most recent call last): ...")

    def gen_boom(x):
        yield 1
        raise KeyError("files")

    def friendly(x):
        raise gr.Error("請先上傳一張圖片")
    for fn in (boom, gen_boom):
        w = app._touching(fn)
        try:
            list(w(1)) if app.inspect.isgeneratorfunction(w) else w(1)
            raise AssertionError("要丟 gr.Error")
        except gr.Error as e:
            msg = str(e.message)
            assert msg.startswith("出錯了：") and "app.log" in msg and "Traceback" not in msg, msg
    try:
        app._touching(friendly)(1)
    except gr.Error as e:
        assert e.message == "請先上傳一張圖片", "本來就是 gr.Error 的照原樣"
    fe = app.friendly_error("trellis2", gpu.WorkerError("x", oom=True))
    assert "改用草稿或解析度 512 再按一次" in fe, fe
    fe = app.friendly_error("trellis2", gpu.WorkerError("x", died=True, log_tail="line1\nline2"))
    assert "再按一次" in fe and "line2" in fe, fe


def test_status_strip():
    import idle_guard as ig
    app = _fake_app("strip")
    old = _env(IMG3D_FAKE_GPU="RTX 4090,24", IMG3D_FAKE_UPTIME="4320")
    try:
        app.GPU = app.gpu_info()
        assert app.GPU["name"] == "RTX 4090" and app.GPU["total_gb"] == 24.0, app.GPU
        import prefs
        prefs.save(app.PREFS_PATH, {"price_usd_hr": 0.69})
        html, _btn = app.idle_view()
        assert "RTX 4090" in html and "已開機 1:12" in html and "約 US$0.83（每小時 $0.69）" in html, html
        assert "剩" not in html, "沒有 torch 就不顯示剩多少（不能為了這個 import torch）"
        prefs.save(app.PREFS_PATH, {"price_usd_hr": 0})
        html = app.idle_view()[0]
        assert "US$" not in html, "價錢 0 就不顯示花費"
        app.GUARD = ig.IdleGuard(60, ig.FakeStopper(), clock=_Clock(), log=lambda *a: None)
        assert "idle-sub" in app.idle_view()[0] and "還剩" in app.idle_view()[0]
    finally:
        app.GUARD = None
        app.GPU = {}
        _restore(old)


# ───────────────────────── 第三輪：Telegram（假伺服器，不會真的傳） ─────────────────────────

class _TgServer:
    """本機假的 Telegram API：記下每個請求；sendPhoto 可以設定成回 400。"""

    def __init__(self, photo_status=200):
        import http.server
        import threading
        self.reqs = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.reqs.append((self.path, self.headers.get("Content-Type", ""), body))
                code = photo_status if self.path.endswith("/sendPhoto") else 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": code == 200}).encode())

            def log_message(self, *a):
                pass
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def test_notify_http():
    import notify
    token = "123456:SECRETtokenSECRETtokenXX"
    photo = os.path.join(TMP, "tg.jpg")
    Image.new("RGB", (64, 64), (200, 30, 30)).save(photo, "JPEG")
    srv = _TgServer()
    logs = []
    try:
        n = notify.Notifier(token, "42", "https://abc-7860.proxy.runpod.net", log=logs.append, api=srv.url,
                            retry_delay=0.01)
        assert n.enabled
        assert n.send("純文字", button=("打開網頁", "https://abc-7860.proxy.runpod.net"))
        n.send("有圖" + "長" * 2000, photo=photo, button=("打開網頁", "https://x"))
        assert n.drain(10)
        assert [r[0] for r in srv.reqs] == ["/bot%s/sendMessage" % token, "/bot%s/sendPhoto" % token], srv.reqs
        j = json.loads(srv.reqs[0][2])
        assert j["chat_id"] == "42" and j["text"] == "純文字"
        assert j["reply_markup"]["inline_keyboard"][0][0]["url"] == "https://abc-7860.proxy.runpod.net"
        ctype, body = srv.reqs[1][1], srv.reqs[1][2]
        assert ctype.startswith("multipart/form-data; boundary="), ctype
        assert b'name="photo"; filename="tg.jpg"' in body and b"Content-Type: image/jpeg" in body
        assert b"\xff\xd8" in body, "要有 JPEG 的內容"
        cap = body.split(b'name="caption"\r\n\r\n', 1)[1].split(b"\r\n--", 1)[0].decode("utf-8")
        assert len(cap) <= 1024 and cap.startswith("有圖"), len(cap)
        assert b"inline_keyboard" in body
        assert n.send("等一下", wait=True) is True
    finally:
        srv.close()
    # sendPhoto 回 400 → 改傳純文字（不重試 4xx）
    srv = _TgServer(photo_status=400)
    try:
        n = notify.Notifier(token, "42", log=logs.append, api=srv.url, retry_delay=0.01)
        assert n.send("照片壞了", photo=photo, wait=True)
        assert [r[0].rsplit("/", 1)[1] for r in srv.reqs] == ["sendPhoto", "sendMessage"], srv.reqs
    finally:
        srv.close()
    # 連不上 → 重試一次後放棄，不丟例外
    n = notify.Notifier(token, "42", log=logs.append, api="http://127.0.0.1:9", retry_delay=0.01, timeout=1)
    assert n.send("沒網路", wait=True) is False and n.failed == 1
    assert logs and not any(token in l for l in logs), "紀錄不能有權杖"
    assert any("bot<…>/sendMessage" in l for l in logs), logs


def test_notify_disabled_and_fake_dir():
    import notify
    old = _env(IMG3D_TG_TOKEN=None, IMG3D_TG_CHAT=None, IMG3D_TG_API=None, IMG3D_TG_FAKE_DIR=None)
    try:
        n = notify.Notifier.from_env(os.path.join(TMP, "nope.json"))
        assert not n.enabled and n.send("x") is False
        cfg = os.path.join(TMP, "telegram.json")
        with open(cfg, "w") as fh:
            json.dump({"token": "1:abc", "chat_id": "7"}, fh)
        n = notify.Notifier.from_env(cfg)
        assert n.enabled and n.token == "1:abc" and n.chat_id == "7"
        assert not notify.Notifier.from_env(cfg, fake=True).enabled, "假模式沒有測試開關 → 一律不傳"
        os.environ.update(IMG3D_TG_TOKEN="2:env", IMG3D_TG_CHAT="8")
        assert notify.Notifier.from_env(cfg).token == "2:env", "環境變數優先"
        fd = os.path.join(TMP, "tgfake")
        os.environ["IMG3D_TG_FAKE_DIR"] = fd
        n = notify.Notifier.from_env(None, fake=True)
        photo = os.path.join(TMP, "tg2.jpg")
        Image.new("RGB", (32, 32)).save(photo)
        n.send("a")
        n.send("b", photo=photo)
        assert n.drain(5)
        names = sorted(os.listdir(fd))
        assert names == ["001-sendMessage.json", "002-sendPhoto.json"], names
        with open(os.path.join(fd, names[1]), encoding="utf-8") as fh:
            rec = json.load(fh)
        assert rec["caption"] == "b" and rec["photo"] == photo and rec["photo_bytes"] > 0
        # 指令列（boot.sh 用）
        import subprocess
        r = subprocess.run([sys.executable, os.path.join(POD, "notify.py"), "--file", "/nonexistent",
                            "--text", "開機測試"], capture_output=True, text=True, env=dict(os.environ))
        assert r.returncode == 0 and len(os.listdir(fd)) == 3, (r.stdout, r.stderr)
    finally:
        _restore(old)


def test_idle_guard_events():
    import idle_guard as ig
    clk = _Clock()
    ev = []
    g = ig.IdleGuard(900, ig.FakeStopper(), log=lambda *a: None, clock=clk, on_event=lambda k, i: ev.append(k))
    assert g.warn_secs() == 300
    assert ig.IdleGuard(60, ig.FakeStopper(), clock=clk).warn_secs() == 20
    clk.t += 500
    g.check()
    assert ev == []
    clk.t += 150                       # 剩 250 秒 → 警告一次
    g.check()
    g.check()
    assert ev == ["warn"], ev
    g.touch()                          # 有人操作 → 重新倒數，下次快到時再警告
    clk.t += 700
    g.check()
    assert ev == ["warn", "warn"], ev
    with g.job():                      # 生成中不警告也不停
        clk.t += 2000
        g.check()
    assert ev == ["warn", "warn"]
    clk.t += 900
    assert g.check() and ev[-2:] == ["stopping", "stopped"], ev

    class Bad:
        def available(self):
            return True, ""

        def stop(self):
            return False, "API 401"
    ev2 = []
    g2 = ig.IdleGuard(30, Bad(), log=lambda *a: None, clock=clk, on_event=lambda k, i: ev2.append((k, i)))
    clk.t += 31
    assert not g2.check()
    assert [k for k, _ in ev2] == ["stopping", "failed"] and ev2[-1][1]["message"] == "API 401", ev2

    def raising(k, i):
        raise RuntimeError("通知壞了")
    st = ig.FakeStopper()
    g3 = ig.IdleGuard(30, st, log=lambda *a: None, clock=clk, on_event=raising)
    clk.t += 25
    g3.check()
    clk.t += 10
    assert g3.check() and st.calls == 1 and g3.state == "stopped", "回呼出錯不能影響停機"


def test_job_notifications():
    import notify
    import prefs
    app = _fake_app("tgjobs")
    fd = os.path.join(TMP, "tgjobs-out")
    os.makedirs(fd)
    app.NOTE = notify.Notifier("", "", base_url="https://abc-7860.proxy.runpod.net", fake_dir=fd)
    img = _img(os.path.join(TMP, "tgjob.png"), (600, 600), [("e", (150, 120, 450, 500), (60, 120, 220))])
    try:
        prefs.save(app.PREFS_PATH, {"telegram": {"min_secs": 0}})
        list(app.generate_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                                 True, 0, False, 0, True, progress=_noprog))
        assert app.NOTE.drain(5)
        names = sorted(os.listdir(fd))
        assert names == ["001-sendPhoto.json"], names
        with open(os.path.join(fd, names[0]), encoding="utf-8") as fh:
            rec = json.load(fh)
        assert rec["caption"].startswith("✅ 完成：TripoSG 草稿") and "封閉" in rec["caption"], rec
        assert rec["reply_markup"]["inline_keyboard"][0][0]["url"].startswith("https://abc-7860"), rec
        # 一次 2 個 → 拼圖
        list(app.generate_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 2,
                                 True, 0, False, 0, True, progress=_noprog))
        assert app.NOTE.drain(5)
        with open(os.path.join(fd, "002-sendPhoto.json"), encoding="utf-8") as fh:
            rec = json.load(fh)
        assert "× 2（2 個成功）" in rec["caption"] and "sheet-" in rec["photo"], rec
        # 失敗也通知
        try:
            list(app.generate_single(None, "triposg", 0, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                                     True, 0, False, 0, True, progress=_noprog))
        except Exception:   # noqa: BLE001
            pass
        app.AVAILABLE.remove("trellis2")
        try:
            list(app.generate_single(img, "trellis2", 0, 80, 12, 7.5, 256, "512", True, 1, False, "draft", 1,
                                     True, 0, False, 0, True, progress=_noprog))
            raise AssertionError("沒裝要失敗")
        except Exception as e:   # noqa: BLE001
            assert "沒有安裝" in str(getattr(e, "message", e))
        finally:
            app.AVAILABLE.append("trellis2")
        assert app.NOTE.drain(5)
        fails = [f for f in sorted(os.listdir(fd)) if f.startswith("003")]
        with open(os.path.join(fd, fails[0]), encoding="utf-8") as fh:
            assert json.load(fh)["text"].startswith("❌ 失敗：TRELLIS.2 草稿"), fails
        # 時間太短 → 不傳
        prefs.save(app.PREFS_PATH, {"telegram": {"min_secs": 999}})
        n0 = len(os.listdir(fd))
        list(app.generate_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                                 True, 0, False, 0, True, progress=_noprog))
        assert app.NOTE.drain(5) and len(os.listdir(fd)) == n0
        # 閒置事件
        prefs.save(app.PREFS_PATH, {"telegram": {"min_secs": 45}})
        for kind, info in (("warn", {"remaining": 290}), ("stopping", {}), ("failed", {"message": "401"})):
            app.on_guard_event(kind, info)
            assert app.NOTE.drain(5)
        texts = []
        for f in sorted(os.listdir(fd))[n0:]:
            with open(os.path.join(fd, f), encoding="utf-8") as fh:
                texts.append(json.load(fh)["text"])
        assert texts[0].startswith("⚠️ 再 5 分鐘") and texts[1].startswith("🛑") and "自己到 RunPod 按 Stop" in texts[2], texts
        boot = app.boot_message("duck", "pw123")
        assert "密碼：pw123" in boot and "已開機" in boot
        prefs.save(app.PREFS_PATH, {"telegram": {"include_password": False}})
        assert "pw123" not in app.boot_message("duck", "pw123")
    finally:
        app.NOTE = notify.Notifier("", "")


# ───────────────────────── 第三輪：開機腳本、settings.env、顯卡架構 ─────────────────────────

def _bash():
    import shutil
    return shutil.which("bash")


def _fake_ws(name, installed=True, fingerprint=None):
    ws = os.path.join(TMP, name)
    os.makedirs(os.path.join(ws, "img-to-3d"), exist_ok=True)
    os.makedirs(os.path.join(ws, "img3d-venv"), exist_ok=True)
    if installed:
        open(os.path.join(ws, "img3d-venv", ".installed-v1"), "w").close()
    if fingerprint is not None:
        with open(os.path.join(ws, "img-to-3d", "env-fingerprint.txt"), "w") as fh:
            fh.write(fingerprint)
    return ws


def _run_boot(ws, cap="8.9", tg=None):
    import subprocess
    env = dict(os.environ, IMG3D_WS=ws, IMG3D_BOOT_DRY="1", IMG3D_GPU_CAP=cap, PATH=os.environ.get("PATH", ""))
    env.pop("IMG3D_TG_TOKEN", None)
    if tg:
        env["IMG3D_TG_FAKE_DIR"] = tg
    r = subprocess.run(["bash", os.path.join(POD, "boot.sh")], capture_output=True, text=True, env=env, timeout=60)
    return r


def test_boot_script():
    import subprocess
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    fp = subprocess.run(["bash", "-c", ". %s/envlib.sh; img3d_fingerprint" % POD], capture_output=True,
                        text=True).stdout
    assert fp.startswith("python ") and "\ntorch " in fp, fp
    tg = os.path.join(TMP, "boot-tg")
    # 1. 還沒安裝
    r = _run_boot(_fake_ws("ws-new", installed=False), tg=tg)
    assert r.returncode == 0 and "決定：還沒安裝" in r.stdout and "啟動 start.sh" not in r.stdout, r.stdout
    # 2. 映像不一樣
    r = _run_boot(_fake_ws("ws-mismatch", fingerprint="python 3.10.0\ntorch 2.4.0\n"), tg=tg)
    assert r.returncode == 0 and "決定：映像不一樣" in r.stdout and "啟動 start.sh" not in r.stdout, r.stdout
    # 3. RTX 50 系列
    r = _run_boot(_fake_ws("ws-blackwell", fingerprint=fp), cap="12.0", tg=tg)
    assert "決定：顯卡太新" in r.stdout and "啟動 start.sh" not in r.stdout, r.stdout
    # 4. 正常（含 CRLF 的指紋檔也要吃）
    r = _run_boot(_fake_ws("ws-ok", fingerprint=fp.replace("\n", "\r\n")), tg=tg)
    assert r.returncode == 0 and "決定：啟動 start.sh" in r.stdout and "映像不一樣" not in r.stdout, r.stdout
    # 5. 舊安裝（沒有指紋檔）照樣啟動
    r = _run_boot(_fake_ws("ws-old"), tg=tg)
    assert "略過映像檢查" in r.stdout and "決定：啟動 start.sh" in r.stdout, r.stdout
    texts = []
    for f in sorted(os.listdir(tg)):
        with open(os.path.join(tg, f), encoding="utf-8") as fh:
            texts.append(json.load(fh)["text"])
    assert len(texts) == 3, texts
    assert "請在電腦跑 start.ps1" in texts[0] and "映像跟安裝時不一樣" in texts[1] and "RTX 50" in texts[2], texts
    # 沒有 /workspace 也不會出錯
    r = _run_boot(os.path.join(TMP, "no-such-ws"))
    assert r.returncode == 0 and "不啟動" in r.stdout, r.stdout


def test_settings_env():
    import subprocess
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    f = os.path.join(TMP, "settings.env")
    with open(f, "w", newline="") as fh:
        fh.write("IMG3D_IDLE_MINUTES=45\r\n# 註解\nIMG3D_FOO='a b'\nBAD LINE\nrm -rf /=1\n")
    script = ". %s/envlib.sh; img3d_load_env %s; echo \"[$IMG3D_IDLE_MINUTES][$IMG3D_FOO]\"" % (POD, f)
    env = {k: v for k, v in os.environ.items() if k not in ("IMG3D_IDLE_MINUTES", "IMG3D_FOO")}
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env).stdout.strip()
    assert out == "[45][a b]", out
    env["IMG3D_IDLE_MINUTES"] = "5"                     # 指令前面明講的優先
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env).stdout.strip()
    assert out == "[5][a b]", out
    # 顯卡架構清單
    arch = os.path.join(TMP, ".build-arch")
    with open(arch, "w") as fh:
        fh.write("8.6;8.9\n")
    chk = ". %s/envlib.sh; img3d_arch_ok %s %%s && echo yes || echo no; img3d_is_blackwell %%s && echo bw || echo ok" % (POD, arch)
    res = [subprocess.run(["bash", "-c", chk.replace("%s", c)], capture_output=True, text=True).stdout.split()
           for c in ("8.9", "8.0", "12.0")]
    assert res == [["yes", "ok"], ["no", "ok"], ["no", "bw"]], res
    # start.sh 讀 settings.env、chmod 600（用 bash -n 檢查語法，不真的啟動）
    for sh in ("start.sh", "boot.sh", "setup.sh", "envlib.sh"):
        r = subprocess.run(["bash", "-n", os.path.join(POD, sh)], capture_output=True, text=True)
        assert r.returncode == 0, (sh, r.stderr)
        with open(os.path.join(POD, sh), "rb") as fh:
            assert b"\r\n" not in fh.read(), "%s 要是 LF 換行" % sh


def test_rp_env_and_cuda_path():
    """第四輪 A1：/etc/rp_environment 只讀白名單、不執行；nvcc 不在 PATH 時到 CUDA_HOME 找。"""
    import subprocess
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    d = os.path.join(TMP, "rpenv")
    os.makedirs(d, exist_ok=True)
    marker = os.path.join(d, "pwned")
    f = os.path.join(d, "rp_environment")
    with open(f, "w", newline="") as fh:
        fh.write('export PATH="/a:/usr/local/cuda/bin:/usr/bin"\r\n'
                 'export RUNPOD_POD_ID="abc"\n'
                 'export EVIL="$(touch %s)"\n'
                 'export HF_HOME="/x"\n'
                 'export RUNPOD_TCP_PORT_22="22045"\n'
                 'echo not-an-export\n' % marker)
    script = (". %s/envlib.sh; img3d_rp_env %s; echo \"PATH=$PATH\"; echo \"POD=$RUNPOD_POD_ID\"; "
              "echo \"EVIL=${EVIL-unset}\"; echo \"HF=${HF_HOME-unset}\"; echo \"PORT=$RUNPOD_TCP_PORT_22\"; "
              "img3d_platform" % (POD, f))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RUNPOD_", "EVIL", "HF_HOME", "IMG3D_PLATFORM"))}
    base["PATH"] = "/usr/bin:/bin"
    base["IMG3D_PROC1_ENVIRON"] = os.path.join(d, "no-such-proc1")
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=base).stdout.splitlines()
    assert out[0] == "PATH=/usr/bin:/bin:/a:/usr/local/cuda/bin", out
    assert out[1:] == ["POD=abc", "EVIL=unset", "HF=unset", "PORT=22045", "runpod"], out
    assert not os.path.exists(marker), "rp_environment 的內容不能被執行"
    env = dict(base, RUNPOD_POD_ID="keep")                 # 已經有的不蓋掉
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env).stdout.splitlines()
    assert out[1] == "POD=keep", out
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env=dict(base, IMG3D_PLATFORM="generic")).stdout.splitlines()
    assert out[-1] == "generic", out
    r = subprocess.run(["bash", "-c", ". %s/envlib.sh; img3d_rp_env /no/such/file && img3d_platform" % POD],
                       capture_output=True, text=True, env=base)
    assert r.returncode == 0 and r.stdout.strip() == "generic", (r.stdout, r.stderr)
    # nvcc：PATH 沒有，CUDA_HOME 有
    cuda = os.path.join(d, "cuda")
    os.makedirs(os.path.join(cuda, "bin"), exist_ok=True)
    nvcc = os.path.join(cuda, "bin", "nvcc")
    with open(nvcc, "w") as fh:
        fh.write("#!/bin/sh\necho 'Cuda compilation tools, release 12.6'\n")
    os.chmod(nvcc, 0o755)
    chk = ". %s/envlib.sh; img3d_cuda_path && echo found:$PATH:$CUDA_HOME || echo missing" % POD
    out = subprocess.run(["bash", "-c", chk], capture_output=True, text=True,
                         env=dict(base, CUDA_HOME=cuda)).stdout.strip()
    assert out == "found:/usr/bin:/bin:%s/bin:%s" % (cuda, cuda), out
    out = subprocess.run(["bash", "-c", chk], capture_output=True, text=True,
                         env={k: v for k, v in base.items() if k != "CUDA_HOME"}).stdout.strip()
    assert out in ("missing",) or out.startswith("found:"), out     # 這台本來有沒有 /usr/local/cuda 都可以
    # img3d_app_env：同一套 HF 設定、權杖去掉換行、不留 pip 快取位置
    ws = os.path.join(d, "ws")
    os.makedirs(os.path.join(ws, "img-to-3d"), exist_ok=True)
    with open(os.path.join(ws, "img-to-3d", "hf_token.txt"), "w") as fh:
        fh.write("hf_" + "x" * 30 + "\r\n")
    out = subprocess.run(["bash", "-c", "WS=%s; . %s/envlib.sh; img3d_app_env; echo $HF_HOME $HF_TOKEN "
                          "$HF_HUB_ENABLE_HF_TRANSFER ${PIP_CACHE_DIR-none}" % (ws, POD)],
                         capture_output=True, text=True, env=dict(base, PIP_CACHE_DIR="/workspace/.cache/pip/")
                         ).stdout.split()
    assert out == [ws + "/hf-cache", "hf_" + "x" * 30, "0", "none"], out


def test_shell_syntax():
    """每個 pod/*.sh 都要能被 bash 解析（setup.sh 從來沒在真的機器上跑過）；有 shellcheck 就順便跑。"""
    import shutil
    import subprocess
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    shs = sorted(f for f in os.listdir(POD) if f.endswith(".sh"))
    assert {"setup.sh", "start.sh", "boot.sh", "envlib.sh"} <= set(shs), shs
    for sh in shs:
        r = subprocess.run(["bash", "-n", os.path.join(POD, sh)], capture_output=True, text=True)
        assert r.returncode == 0, (sh, r.stderr)
        with open(os.path.join(POD, sh), "rb") as fh:
            assert b"\r\n" not in fh.read(), "%s 要是 LF 換行" % sh
    if shutil.which("shellcheck"):
        r = subprocess.run(["shellcheck", "-S", "error"] + [os.path.join(POD, x) for x in shs],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout
    else:
        print("      （沒有 shellcheck，只做 bash -n）")
    with open(os.path.join(POD, "setup.sh"), encoding="utf-8") as fh:
        src = fh.read()
    assert "--upgrade pip wheel" not in src and "--upgrade pip\n" in src, "setuptools／wheel 不要升級（A2）"
    assert src.count('FORCE_CUDA=1 pip_a') == 2, "diso 兩個安裝點都要 FORCE_CUDA=1（A4）"
    assert 'export PATH="$VENV2/bin:$PATH"' in src, "venv B 的 ninja 要在 PATH 上（A11）"
    assert 'name.startswith("__")' in src, "nvdiffrast 空殼的 dunder（A13）"
    assert "source /etc/rp_environment" not in src


def test_upstream_contract():
    """第四輪 R3：上游的參數名稱（ast 讀原始碼，不 import）。IMG3D_EXT_DIR 指到放 clone 的資料夾才檢查真的上游；
    假的上游（改了參數名稱、順序）一定要被抓到。"""
    import upstream_contract as uc
    # 假的上游：只有一個函式，參數改名、順序換掉
    root = os.path.join(TMP, "fake-upstream")
    os.makedirs(os.path.join(root, "cumesh"), exist_ok=True)
    with open(os.path.join(root, "cumesh", "remeshing.py"), "w") as fh:
        fh.write("def remesh_narrow_band_dc(faces, vertices, center, scale, resolution, band, bvh):\n    pass\n")
    with open(os.path.join(root, "cumesh", "cumesh.py"), "w") as fh:
        fh.write("class CuMesh:\n    def fill_holes(self, **kw):\n        pass\n"
                 "    def simplify(self, target_num_faces, verbose=False):\n        pass\n")
    rows = {name: (ok, msg) for name, ok, msg in uc.check({"cumesh": root})}
    ok, msg = rows["cumesh remesh_narrow_band_dc"]
    assert not ok and "順序不對" in msg and "project_back" in msg, msg
    assert rows["cumesh CuMesh.fill_holes"][0] and "kwargs" in rows["cumesh CuMesh.fill_holes"][1]
    assert rows["cumesh CuMesh.simplify"][0]
    assert not rows["cumesh CuMesh.read_connected_components"][0]
    # 每個合約的呼叫點都有標記
    for f in ("app.py", "worker_trellis.py", "worker_refine.py"):
        with open(os.path.join(POD, f), encoding="utf-8") as fh:
            assert "合約：upstream_contract.py" in fh.read(), f
    pins = uc.pins_from_setup(os.path.join(POD, "setup.sh"))
    assert set(pins) == set(uc.REPOS), pins
    ext = os.environ.get("IMG3D_EXT_DIR")
    if not ext or not os.path.isdir(ext):
        print("      （沒有 IMG3D_EXT_DIR，真的上游略過）")
        return
    roots = {k: os.path.join(ext, os.path.basename(d)) for k, (d, _v) in uc.REPOS.items()
             if os.path.isdir(os.path.join(ext, os.path.basename(d)))}
    bad = [r for r in uc.check(roots) if not r[1]]
    assert not bad, bad
    assert {"triposg", "hunyuan2", "hunyuan21", "trellis2", "cumesh"} <= set(roots), roots
    assert {"ultrashape", "cubvh"} <= set(roots), "第二階段：UltraShape、cubvh 的 clone 也要在 IMG3D_EXT_DIR"
    import subprocess
    for k, path in roots.items():           # clone 的 commit 跟 setup.sh 固定的一樣
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        assert head == pins[k], (k, head, pins[k])


def test_hier_decoder_matches_dense():
    """hy21.HierDecoder（取代上游壞掉的只算表面附近解碼器）：用一個算得出答案的假場（凹凸的球）跟全部算一次比。
    實機（2026-11-30）：上游的版本把座標用整數算，768 一跑就 torch.cat 空清單；這個版本 512 跟密的格子一模一樣。"""
    import torch
    from skimage import measure
    import hy21

    class Geo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.calls = 0

        def forward(self, queries=None, latents=None):
            self.calls += 1
            q = queries.float()
            r = q.norm(dim=-1)
            bump = 0.05 * torch.sin(9 * q[..., 0]) * torch.cos(7 * q[..., 1])
            return ((0.7 + bump - r) * 8).clamp(-1, 1)[..., None].to(queries.dtype)

    geo, lat = Geo(), torch.zeros(1, 4, 4)
    for res in (64, 128, 192):
        dec = hy21.HierDecoder()
        out = dec(lat, geo, bounds=1.01, octree_resolution=res, num_chunks=100000)
        assert tuple(out.shape) == (1, res + 1, res + 1, res + 1) and out.dtype == torch.float32
        grid = out[0]
        n = res + 1
        ax = torch.linspace(-1.01, 1.01, n)
        pts = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(1, -1, 3)
        dense = geo(queries=pts)[0, :, 0].view(n, n, n)
        known = ~torch.isnan(grid)
        assert float((grid[known] - dense[known]).abs().max()) < 1e-4, "算過的格子點要跟全部算的一樣（座標沒有跑掉）"
        assert int((hy21.HierDecoder._near_surface(dense, 0.0) & ~known).sum()) == 0, "表面經過的格子都要算到"
        if res > 64:
            assert dec.queries < 0.5 * n ** 3, (dec.queries, n ** 3)      # 真的只算了一部分
        v1, f1, _, _ = measure.marching_cubes(dense.numpy(), 0.0, method="lewiner")
        v2, f2, _, _ = measure.marching_cubes(grid.numpy(), 0.0, method="lewiner")
        import trimesh
        m, bad = hy21.drop_nonfinite(trimesh.Trimesh(v2, f2, process=False))
        assert len(m.faces) == len(f1), (res, len(m.faces), len(f1))
    # 沒有表面（整個場都是外面）→ 清楚的錯誤，不是 torch.cat 空清單
    class Empty(Geo):
        def forward(self, queries=None, latents=None):
            return torch.full(queries.shape[:2] + (1,), -1.0)
    try:
        hy21.HierDecoder()(lat, Empty(), octree_resolution=128)
        raise AssertionError("應該要說沒有表面")
    except RuntimeError as e:
        assert "no surface" in str(e)
    # 參數的型別用完要還原（32 位元模式）
    half = Geo().half()
    hy21.HierDecoder(fp32_above=0)(lat.half(), half, octree_resolution=64, num_chunks=100000)
    assert next(half.parameters()).dtype == torch.float16


def app_refine_min():
    import app
    return app.REFINE_MIN_GB


def test_refine_drift_guard():
    """二次精修跑掉（憑空長東西、少一塊）要擋下來；只看輪廓抓不到。位置、大小差一點點不算。"""
    import autoopt
    import score
    import trimesh
    body = trimesh.creation.capsule(height=1.6, radius=0.35, count=[48, 48])
    good = body.copy()
    good.vertices += 0.006 * np.sin(40 * good.vertices[:, [1, 2, 0]])       # 補了細節
    good.apply_scale(0.985)
    good.apply_translation([0.02, -0.01, 0.015])                             # 精修的輸出會差一點點
    d = score.drift(body, good)
    assert d["new"] == 0 and d["lost"] == 0, d
    blob = trimesh.creation.icosphere(3, 0.18)
    blob.apply_translation([0, 0.45, 0.9])
    grown = trimesh.util.concatenate([good, blob])
    g = score.drift(body, grown)
    assert g["new"] > 0.01 and g["lost"] < 0.003, g
    cut = score.drift(grown, good)
    assert cut["lost"] > 0.01, cut
    meta = lambda dr=None: {"score": {"v": 1, "total": 90, "sil": 90.0, "facts": {"shells": 1}},
                            "result": {"print": {"shells": 1}}, "ultra": {"drift": dr} if dr else {}}
    cfg = dict(score.DEFAULTS)
    assert autoopt.ultra_guard(meta(), meta(d), cfg)[0] == "better"
    assert autoopt.ultra_guard(meta(), meta(), cfg)[0] == "better", "沒量到就只看其他三項"
    v, why = autoopt.ultra_guard(meta(), meta(g), cfg)
    assert v == "worse" and "憑空" in why, why
    v, why = autoopt.ultra_guard(meta(), meta(cut), cfg)
    assert v == "worse" and "不見了" in why, why


def test_refine_retry_on_drift():
    """精修跑掉 → 自動換種子重做一次；跑掉那件留著當候選。兩次都跑掉 → worse；沒跑掉 → 只做一次。"""
    app = _ultra_app("ultra-retry")
    gid = _ultra_src(app, faces=30000)                     # 種子 44
    n0 = len(store.list_entries(app.OUT_DIR))
    try:
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44")
        seen = []
        _v, _f, info, nid, verdict = app.refine_retry(gid, 80, lambda f, desc="": seen.append(desc))
        m = store.read_meta(store.entry_dir(app.OUT_DIR, nid))
        assert verdict == "better" and m["ultra"]["seed"] == 45 and not m["candidate"], m["ultra"]
        first = store.read_meta(store.entry_dir(app.OUT_DIR, m["ultra"]["retry_of"]["gid"]))
        assert first["candidate"] and first["ultra"]["verdict"] == "worse" and first["ultra"]["drift"]["new"] > 0.003
        assert "自動換了種子" in info and "自動重做" in app.ultra_md_line(m) and any("第 2 次" in x for x in seen)
        assert len(store.list_entries(app.OUT_DIR)) == n0 + 2
        src = store.read_meta(store.entry_dir(app.OUT_DIR, gid))
        assert src["ultra_last"]["gid"] == nid
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44,45")      # 兩次都跑掉：不會一直試下去
        assert app.refine_retry(gid, 80)[4] == "worse"
        assert len(store.list_entries(app.OUT_DIR)) == n0 + 4
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)
        assert app.refine_retry(gid, 80)[4] == "better"
        assert len(store.list_entries(app.OUT_DIR)) == n0 + 5, "沒跑掉只做一次"
    finally:
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)


def test_meshfix_keeps_separate_parts():
    """實機（2026-12-22）：MeshFix 只留最大的一塊，沒連在一起的燈不見了。要一塊一塊修，完好的不動。"""
    import printprep as pp
    import trimesh

    class OnlyBiggest(object):                 # 跟實機看到的一樣：丟進去幾塊都只還最大的一塊、補好
        class MeshFix(object):
            calls = 0

            def __init__(self, v, f):
                self.m = trimesh.Trimesh(v, f, process=False)

            def repair(self, **_k):
                OnlyBiggest.MeshFix.calls += 1
                big = max(self.m.split(only_watertight=False), key=lambda p: p.area)
                hull = big.convex_hull
                self.points, self.faces = hull.vertices, hull.faces

    body = trimesh.creation.icosphere(3, 1.0)
    body.update_faces(np.arange(len(body.faces)) >= 6)          # 主體有破洞
    body.remove_unreferenced_vertices()
    lamp = trimesh.creation.icosphere(3, 0.4)
    lamp.apply_translation([2.0, 0, 0])
    m = trimesh.util.concatenate([body, lamp])
    old = pp._lib
    pp._lib = lambda name: OnlyBiggest if name == "pymeshfix" else old(name)
    try:
        out, info = pp._meshfix(m)
    finally:
        pp._lib = old
    assert len(out.split(only_watertight=False)) == 2 and out.is_watertight, info
    assert abs(out.extents[0] - m.extents[0]) < 0.02, "燈還在，外框不能縮"
    assert info["parts"] == 2 and info["parts_fixed"] == 1 and OnlyBiggest.MeshFix.calls == 1, info
    # 真的 pymeshfix 走完整個流程：兩塊都在、封閉
    fixed, rep = pp.repair(m, log=lambda *a: None)
    assert fixed.is_watertight and len(fixed.split(only_watertight=False)) == 2, rep


def test_ram_limit_is_the_containers():
    """實機（2026-11-30）：/proc/meminfo 說 131 GB（整台主機），容器的 cgroup 上限只有 31 GB。要用小的那個。"""
    import platform_info as pi
    d = os.path.join(TMP, "cg-v2")
    os.makedirs(d, exist_ok=True)
    mi = os.path.join(d, "meminfo")
    with open(mi, "w") as fh:
        fh.write("MemTotal:       131755128 kB\nMemAvailable:   120000000 kB\n")
    with open(os.path.join(d, "memory.max"), "w") as fh:
        fh.write("30999998464\n")
    with open(os.path.join(d, "memory.current"), "w") as fh:
        fh.write(str(20 * 2**30) + "\n")
    with open(os.path.join(d, "memory.stat"), "w") as fh:
        fh.write("anon %d\ninactive_file %d\nactive_file %d\n" % (14 * 2**30, 4 * 2**30, 2 * 2**30))
    lim = pi.ram_limit_gb(cgroup=d, meminfo=mi, env={})
    assert abs(lim - 28.87) < 0.05, lim
    free = pi.ram_free_gb(cgroup=d, meminfo=mi, env={})
    assert abs(free - (lim - 14)) < 0.05, free            # 檔案快取（6 GB）可以回收，不算用掉
    # 沒有上限（v2 寫 "max"）→ 用主機的；RUNPOD_MEM_GB 比較小就用它
    with open(os.path.join(d, "memory.max"), "w") as fh:
        fh.write("max\n")
    assert abs(pi.ram_limit_gb(cgroup=d, meminfo=mi, env={}) - 125.65) < 0.05
    assert pi.ram_limit_gb(cgroup=d, meminfo=mi, env={"RUNPOD_MEM_GB": "31"}) == 31
    # 什麼都讀不到
    assert pi.ram_limit_gb(cgroup=os.path.join(d, "none"), meminfo=os.path.join(d, "none"), env={}) is None
    assert pi.ram_free_gb(cgroup=os.path.join(d, "none"), meminfo=os.path.join(d, "none"), env={}) is None


def test_arbiter_drops_parked_models_when_ram_is_short():
    """記憶體上限 31 GB：三個模型輪流用，放不下的時候把暫時不用的放掉（不是被系統砍掉）；125 GB 就照舊全部留著。"""
    def run(total):
        used = {}

        class M(object):
            def __init__(self, k):
                self.k = k
                used[k] = gpu.RAM_PARK[k]

            def to(self, dev):
                return self

            def __del__(self):
                used.pop(self.k, None)

        def free():
            return total - 3 - sum(used.values())

        arb = gpu.Arbiter(fake=True, log=lambda *a: None, ram_free=free)
        for k in ("triposg", "hy2mv", "hunyuan21"):
            arb.register_inproc(k, (lambda k=k: M(k)))
        low = total
        for k in ("triposg", "hy2mv", "hunyuan21", "triposg", "hy2mv", "hunyuan21"):
            # 載入前要夠：這是整個修正的重點
            with arb.use(k):
                low = min(low, free())
                assert arb.on_gpu == k and k in arb.inproc
        return arb, low

    arb, low = run(31)
    ev = list(arb.events)
    assert ("drop", "hy2mv") in ev and ("drop", "triposg") in ev, ev
    i = ev.index(("load", "hunyuan21"))
    assert ("drop", "hy2mv") in ev[:i], "載入 Hunyuan3D-2.1 之前就要先放掉"
    assert low >= 0, low
    assert ev.count(("load", "hunyuan21")) >= 1 and "hunyuan21" in arb.inproc
    arb, _ = run(125)
    ev = list(arb.events)
    assert not [e for e in ev if e[0] == "drop"], ev
    assert [e for e in ev if e[0] == "load"] == [("load", "triposg"), ("load", "hy2mv"), ("load", "hunyuan21")], ev
    # 量不到記憶體（函式丟例外）→ 當作沒有限制，不會壞
    def boom():
        raise OSError("x")
    arb = gpu.Arbiter(fake=True, log=lambda *a: None, ram_free=boom)
    arb.register_inproc("a", lambda: FakeM())
    arb.register_inproc("b", lambda: FakeM())
    with arb.use("a"):
        pass
    with arb.use("b"):
        pass
    assert ("to", "a", "cpu") in list(arb.events)


class FakeM(object):
    def to(self, dev):
        return self


def test_platform_detect():
    """第四輪 R5：RunPod 還是一般主機只在 platform_info 判斷一次（環境變數 → /proc/1/environ → /etc/rp_environment）。"""
    import platform_info as pi
    d = os.path.join(TMP, "plat")
    os.makedirs(d, exist_ok=True)
    nop = os.path.join(d, "none")
    g = pi.detect(env={}, proc1=nop, rp_file=nop)
    assert g["kind"] == "generic" and not g["can_stop"] and g["pod_id"] is None, g
    r = pi.detect(env={"RUNPOD_POD_ID": "abc123", "RUNPOD_PUBLIC_IP": "1.2.3.4", "RUNPOD_TCP_PORT_22": "22045"},
                  proc1=nop, rp_file=nop)
    assert r["kind"] == "runpod" and r["pod_id"] == "abc123" and r["can_stop"], r
    assert (r["public_ip"], r["ssh_port"]) == ("1.2.3.4", "22045")
    # SSH 進來（環境變數沒有）：從 /proc/1/environ 或 /etc/rp_environment 找
    p1 = os.path.join(d, "environ")
    with open(p1, "wb") as fh:
        fh.write(b"HOME=/root\0RUNPOD_POD_ID=fromproc\0")
    assert pi.detect(env={}, proc1=p1, rp_file=nop)["pod_id"] == "fromproc"
    rf = os.path.join(d, "rp_environment")
    with open(rf, "w") as fh:
        fh.write('export RUNPOD_POD_ID="fromfile"\nexport RUNPOD_PUBLIC_IP="5.6.7.8"\nexport X="$(boom)"\n')
    r2 = pi.detect(env={}, proc1=nop, rp_file=rf)
    assert r2["kind"] == "runpod" and r2["pod_id"] == "fromfile" and r2["public_ip"] == "5.6.7.8", r2
    # 強制指定
    assert pi.detect(env={"IMG3D_PLATFORM": "generic", "RUNPOD_POD_ID": "x"}, proc1=nop, rp_file=nop)["kind"] == "generic"
    assert pi.detect(env={"IMG3D_PLATFORM": "runpod"}, proc1=nop, rp_file=nop)["kind"] == "runpod"
    assert pi.detect(env={"IMG3D_STOP_CMD": "true"}, proc1=nop, rp_file=nop)["can_stop"]
    # 網址、預設聽的位址
    assert pi.base_url(r, 7860) == "https://abc123-7860.proxy.runpod.net"
    assert pi.base_url({"kind": "runpod", "pod_id": None}, 7860) == ""
    assert pi.base_url(g, 7860, "0.0.0.0", env={"IMG3D_PUBLIC_URL": "https://duck.example.ts.net/"}) == \
        "https://duck.example.ts.net"
    assert pi.base_url(g, 7860, "127.0.0.1", env={}) == "http://127.0.0.1:7860"
    lan = pi.base_url(g, 7860, "0.0.0.0", env={})
    assert lan == "" or (lan.startswith("http://") and lan.endswith(":7860") and "127.0.0.1" not in lan), lan
    assert pi.default_host(r, env={}) == "0.0.0.0" and pi.default_host(g, env={}) == "127.0.0.1"
    assert pi.default_host(g, env={"IMG3D_HOST": "0.0.0.0"}) == "0.0.0.0"
    import idle_guard
    assert idle_guard._proc1_env is pi._proc1_env


def test_generic_platform_ui():
    """第四輪 R5：一般主機上網頁不提 RunPod、不自動停機、開機通知沒有 fetch.ps1、網址用 IMG3D_PUBLIC_URL。"""
    import notify
    old = _env(IMG3D_PLATFORM="generic", IMG3D_PUBLIC_URL="http://duck.lan:7860", IMG3D_STOP_CMD=None,
               RUNPOD_PUBLIC_IP="1.2.3.4", RUNPOD_TCP_PORT_22="22045")
    app = _fake_app("generic-ui")
    try:
        assert not app.on_runpod() and app.base_url() == "http://duck.lan:7860"
        app.setup_guard()
        assert app.GUARD.state == "off"
        html, btn = app.idle_view()
        assert "RunPod" not in html and "Stop" not in html, html
        assert btn["visible"] is False
        app.NOTE = notify.Notifier("", "", base_url=app.base_url())
        boot = app.boot_message("duck", "pw")
        assert "fetch.ps1" not in boot and "http://duck.lan:7860" in boot and "RunPod" not in boot, boot
        foot = app.gallery_foot()
        assert "Terminate" not in foot and app.OUT_DIR in foot, foot
        assert "Pod" not in app.friendly_error("triposg", RuntimeError("CUDA out of memory"))
        # 同一個假 app 換回 RunPod：照舊
        os.environ.pop("IMG3D_PLATFORM", None)
        app.PLATFORM = None
        assert app.on_runpod() and "fetch.ps1" in app.boot_message("duck", "pw")
        assert "Terminate" in app.gallery_foot()
    finally:
        app.GUARD = None             # 狀態是 off：沒有開倒數的執行緒
        app.PLATFORM = None
        app.NOTE = notify.Notifier("", "")
        _restore(old)


# ───────────────────────── 第四輪：自我檢查（doctor）、紀錄包 ─────────────────────────

TORCH_26 = json.dumps({"version": "2.6.0+cu126", "cuda": "12.6", "available": True, "python": "3.12.3",
                       "arch": ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]})
FX_RUNPOD = {
    "env": {"RUNPOD_POD_ID": "abc123xyz", "HF_TOKEN": "hf_" + "A" * 30},
    "which": {k: "/usr/bin/" + k for k in ("nvcc", "gcc", "g++", "git", "curl", "runpodctl")},
    "run": {"nvidia-smi": [0, "0, NVIDIA GeForce RTX 4090, 24564, 8.9, 570.86\n"],
            "nvcc": [0, "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.93\n"],
            "torch": [0, TORCH_26 + "\n"], "ldconfig": [0, "\tlibOpenGL.so.0 (libc6,x86-64) => /lib/libOpenGL.so.0\n"],
            "findmnt": [0, "/workspace mfs#abc fuse\n"]},
    "disk_gb": 150, "ram_gb": 62, "hf_status": 200,
}
FX_SERVER = {
    "env": {},
    "which": {k: "/usr/bin/" + k for k in ("nvcc", "gcc", "g++", "git", "curl")},
    "run": {"nvidia-smi": [0, "0, NVIDIA GeForce RTX 3080, 20480, 8.6, 575.51\n1, NVIDIA GeForce RTX 3080, 20480, 8.6, 575.51\n"
                              "2, NVIDIA GeForce RTX 5060 Ti, 16311, 12.0, 575.51\n"],
            "nvcc": [0, "Cuda compilation tools, release 12.6, V12.6.85\n"],
            "torch": [0, json.dumps({"error": "No module named 'torch'"}) + "\n"],
            "ldconfig": [0, "libOpenGL.so.0\n"]},
    "disk_gb": 900, "ram_gb": 64, "user": "duck", "root": False,
}


def _doctor_ws(name, fixture):
    """假的安裝位置（<ws>/img-to-3d 放 pod 的檔案）＋fixture 檔。回傳 (ws, fixture 路徑)。"""
    import shutil
    ws = os.path.join(TMP, name)
    app = os.path.join(ws, "img-to-3d")
    os.makedirs(app, exist_ok=True)
    for f in os.listdir(POD):
        if f.endswith((".py", ".sh")):
            shutil.copy(os.path.join(POD, f), app)
    fx = os.path.join(ws, "fixture.json")
    with open(fx, "w", encoding="utf-8") as fh:
        json.dump(fixture, fh)
    return ws, fx


def _doctor(ws, fx, *args):
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_", "HF_", "OUT_DIR"))}
    r = subprocess.run(["bash", os.path.join(ws, "img-to-3d", "doctor.sh")] + list(args) + ["--fake", fx],
                       capture_output=True, text=True, env=dict(env, IMG3D_SYS_PY=sys.executable), timeout=300)
    return r.returncode, r.stdout, r.stderr


def _codes(out):
    import re
    return re.findall(r"^[✔⚠✘–] \[([A-Z]\d\d)\]", out, re.M)


def test_doctor_rows_and_codes():
    """第四輪 R1：pre 在 RunPod 4090 上：E01–E14 各一行、結果的數字對；沒有 nvcc → ✘ E09 有下一步，--strict 結束代碼 1。"""
    import copy
    import re
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    ws, fx = _doctor_ws("doc-rp", FX_RUNPOD)
    rc, out, err = _doctor(ws, fx, "pre")
    assert rc == 0, (out, err)
    codes = _codes(out)
    assert codes == ["E%02d" % i for i in range(1, 15)], codes
    assert "平台：RunPod（Pod abc123xyz）" in out and "RTX 4090" in out and "nvcc 12.8" in out, out
    m = re.search(r"結果：(\d+) 項通過、(\d+) 項要注意、(\d+) 項有問題", out)
    marks = [l[0] for l in out.splitlines() if re.match(r"^[✔⚠✘–] \[", l)]
    assert m and [int(x) for x in m.groups()] == [marks.count("✔"), marks.count("⚠"), marks.count("✘")], (m, marks)
    assert marks.count("✘") == 0, out
    with open(os.path.join(ws, "img-to-3d", "doctor.log"), encoding="utf-8") as fh:
        assert "[E09]" in fh.read()
    # 沒有 nvcc
    fx2 = copy.deepcopy(FX_RUNPOD)
    del fx2["which"]["nvcc"]
    ws2, f2 = _doctor_ws("doc-nonvcc", fx2)
    rc, out, err = _doctor(ws2, f2, "pre", "--strict", "--only-blocking")
    assert rc == 1, (rc, out, err)
    assert _codes(out) == list(("E03", "E06", "E07", "E09", "E10", "E11", "E12")), _codes(out)
    line = [l for l in out.splitlines() if "[E09]" in l][0]
    assert line.startswith("✘") and "→" in line, line
    assert out.rstrip().splitlines()[-1] == "有問題的：E09", out
    # 沒有顯卡
    fx3 = copy.deepcopy(FX_RUNPOD)
    del fx3["run"]["nvidia-smi"]
    ws3, f3 = _doctor_ws("doc-nogpu", fx3)
    rc, out, _ = _doctor(ws3, f3, "pre", "--strict")
    assert rc == 1 and re.search(r"^✘ \[E06\].*nvidia-smi", out, re.M), out
    # 硬碟不夠（安裝前的門檻）
    fx4 = dict(copy.deepcopy(FX_RUNPOD), disk_gb=40)
    ws4, f4 = _doctor_ws("doc-disk", fx4)
    rc, out, _ = _doctor(ws4, f4, "pre")
    assert re.search(r"^✘ \[E04\]", out, re.M), out


def test_doctor_mixed_gpus():
    """第四輪 R1：使用者的伺服器（兩張 3080 20GB＋一張 5060 Ti）：三行 E06；3080 能用、5060 Ti 要注意；
    20GB 跑 TRELLIS.2 要注意；沒有 ✘。"""
    import re
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    ws, fx = _doctor_ws("doc-server", FX_SERVER)
    rc, out, err = _doctor(ws, fx, "pre")
    assert rc == 0, err
    assert _codes(out).count("E06") == 3, out
    e07 = [l for l in out.splitlines() if "[E07]" in l]
    assert [l[0] for l in e07] == ["✔", "✔", "⚠"] and "5060 Ti" in e07[2], e07
    e08 = [l for l in out.splitlines() if "[E08]" in l]
    assert len(e08) == 2 and all(l.startswith("⚠") and "TRELLIS.2 官方要求 24 GB" in l and "512" in l for l in e08), e08
    assert "一般 Linux 主機" in out and re.search(r"^– \[E11\] 這台要自己裝 torch", out, re.M), out
    assert "✘" not in out, out


def test_doctor_never_raises():
    """第四輪 R1：每一個對外的動作都出錯 → 每一行都是 ✘，還是印得出結果。"""
    import doctor

    class Boom(doctor.FakeCtx):
        def _boom(self, *a, **k):
            raise RuntimeError("壞掉了")
        run = which = platform = os_name = user = disk_free_gb = ram_gb = python_info = reachable = _boom
        hf_status = stop_keys = env = git_head = _boom

    ctx = Boom({}, ws=TMP, level="pre")
    rows = doctor.doctor(ctx, "pre")
    assert [r.code for r in rows] == ["E%02d" % i for i in range(1, 15)], [r.code for r in rows]
    assert all(r.status == "fail" and "這項檢查本身出錯" in r.text and r.detail for r in rows), \
        [(r.code, r.status, r.text) for r in rows if r.status != "fail"]
    import io as _io
    buf = _io.StringIO()
    lines = doctor.report(ctx, rows, "pre", None, stream=buf)
    assert lines[-2].startswith("===== 結果：0 項通過、0 項要注意、14 項有問題") and lines[-1].startswith("有問題的：E01"), lines[-2:]


def test_doctor_install_state():
    """第四輪 R1：安裝狀態（I）：完成標記、上游版本不對、功能檢查（不用顯卡的那幾個真的跑）。"""
    import copy
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    fx = copy.deepcopy(FX_RUNPOD)
    fx["run"]["probe:imports_a"] = [0, json.dumps({"torch": "2.6.0+cu126", "numpy": "1.26.4", "diffusers": "0.33.1",
                                                    "transformers": "4.51.3", "gradio": "5.50.0", "trimesh": "4.5.0",
                                                    "scipy": "1.14", "skimage": "0.24", "cv2": "4.11.0", "pymeshlab": "?",
                                                    "timm": "ERR No module named 'timm'", "yaml": "6.0"}) + "\n"]
    fx["run"]["probe:diso"] = [1, "Traceback ...\nAttributeError: module 'diso._C' has no attribute 'CUDMCFloat'\n"]
    fx["git"] = {"TripoSG": "0" * 40, "Hunyuan3D-2": "f8db63096c8282cb27354314d896feba5ba6ff8a"}
    ws, f = _doctor_ws("doc-inst", fx)
    for d in ("img3d-venv", "weights", "TripoSG", "Hunyuan3D-2"):
        os.makedirs(os.path.join(ws, d), exist_ok=True)
    for st in ("img3d-venv/.installed-v1", "img3d-venv/.installed-printprep", "weights/.done-hy"):
        open(os.path.join(ws, st), "w").close()
    with open(os.path.join(ws, "img-to-3d", "setup-result.txt"), "w", encoding="utf-8") as fh:
        fh.write("  ✔ TripoSG、Hunyuan3D-2mv（必裝）\n")
    rc, out, err = _doctor(ws, f, "quick")
    assert rc == 0, err
    lines = {c: [l for l in out.splitlines() if "[%s]" % c in l] for c in ("I01", "I02", "I03", "I04", "I05", "I06", "I07")}
    assert "主環境" in lines["I01"][0] and "修補套件" in lines["I01"][0] and "沒有" in lines["I01"][0], lines["I01"]
    assert lines["I02"][0].startswith("✔"), lines["I02"]                 # timm 只有裝了 2.1 才要
    assert lines["I03"][0].startswith("✘") and "CUDMCFloat" in lines["I03"][0], lines["I03"]
    assert lines["I04"][0].startswith("✔") and "1000" in lines["I04"][0], lines["I04"]    # 真的跑 pymeshlab
    assert lines["I05"][0].startswith("✔") and lines["I05"][1].startswith("–"), lines["I05"]
    assert lines["I06"][0].startswith("✘") and "TripoSG" in lines["I06"][0] and "Hunyuan3D-2 " not in lines["I06"][0], \
        lines["I06"]
    assert lines["I07"][0].startswith("✘") and "Hunyuan3D-2mv" in lines["I07"][0], lines["I07"]
    with open(os.path.join(ws, "img-to-3d", "doctor.log"), encoding="utf-8") as fh:
        log = fh.read()
    assert "CUDMCFloat" in log and "      " in log, "細節縮排寫在 doctor.log"
    # 版本對、檔案齊：I06 的版本那行通過
    import doctor
    pins = __import__("upstream_contract").pins_from_setup(os.path.join(POD, "setup.sh"))
    ctx = doctor.FakeCtx(dict(fx, git={"TripoSG": pins["triposg"], "Hunyuan3D-2": pins["hunyuan2"]}), ws=ws)
    r = doctor.check_I06(ctx)
    assert r[0].status == "ok", r[0].line()


def test_doctor_helpers():
    """第四輪 R1：顯卡能不能用、config.yaml 的 target（不 import 上游）。"""
    import doctor
    cu126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]   # torch 2.6 cu126：沒有 sm_89、沒有 PTX
    assert doctor.gpu_usable("8.9", cu126), "4090 用 sm_86 的機器碼（同一代、比較舊的小版本可以跑）"
    assert doctor.gpu_usable("8.6", cu126) and doctor.gpu_usable("9.0", cu126)
    assert not doctor.gpu_usable("12.0", cu126) and not doctor.gpu_usable("12.0", []), "RTX 50 系列不行"
    assert doctor.gpu_usable("12.0", cu126 + ["compute_90"]), "有 PTX 就能 JIT"
    assert not doctor.gpu_usable("7.0", ["sm_75"]) and doctor.gpu_usable("8.9", [])
    root = os.path.join(TMP, "yaml-root")
    os.makedirs(os.path.join(root, "pkg", "models"), exist_ok=True)
    with open(os.path.join(root, "pkg", "models", "__init__.py"), "w") as fh:
        fh.write("from .vae import ShapeVAE\n")
    with open(os.path.join(root, "pkg", "models", "vae.py"), "w") as fh:
        fh.write("class ShapeVAE:\n    pass\n")
    with open(os.path.join(root, "pkg", "cond.py"), "w") as fh:
        fh.write("class Encoder:\n    pass\n")
    assert doctor._resolve_target("pkg.models.ShapeVAE", [root])[0]
    assert doctor._resolve_target("pkg.cond.Encoder", [root])[0]
    assert not doctor._resolve_target("pkg.cond.Missing", [root])[0]
    assert not doctor._resolve_target("other.X", [root])[0]
    y = os.path.join(root, "config.yaml")
    with open(y, "w") as fh:
        fh.write("model:\n  target: pkg.cond.Encoder\n  params:\n    version: facebook/dinov2-large\n")
    t, v, _ = doctor._yaml_targets(y)
    assert t == ["pkg.cond.Encoder"] and v == ["facebook/dinov2-large"], (t, v)


def test_bundle_redaction():
    """第四輪 R1：紀錄包裡不能有權杖、金鑰、密碼（檔案本身不放，記錄裡出現的也要換掉）；該有的檔案都在。"""
    import tarfile
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    hf = "hf_" + "Q" * 8 + "abcdEFGH1234ijkl"
    tg = "8123456789:AAH" + "x" * 32
    rp = "rpa_" + "Z" * 10 + "9876543210ABCD"
    pw = "Xq7-pLm2Zr"
    fx = dict(FX_RUNPOD, env={"RUNPOD_POD_ID": "abc123xyz", "RUNPOD_API_KEY": "podkey_" + "K" * 20})
    ws, f = _doctor_ws("doc-bundle", fx)
    app = os.path.join(ws, "img-to-3d")
    files = {"hf_token.txt": hf + "\n", "runpod_key.txt": rp, "password.txt": pw + "\n",
             "telegram.json": json.dumps({"token": tg, "chat_id": "987654321"}),
             "app.log": ("12:00 啟動\nPOST https://api.telegram.org/bot%s/sendMessage 200\n"
                         "HF_TOKEN=%s\n密碼：%s\nlogin with %s ok\nAuthorization: Bearer %s\nchat 987654321\n"
                         "podkey_%s\n" % (tg, hf, pw, pw, rp, "K" * 20)),
             "setup.log": "Hugging Face 權杖：有\nexport RUNPOD_API_KEY=%s\nPUBLIC_KEY=ssh-ed25519 AAAA\n%s\n" % (rp, hf),
             "setup-result.txt": "  ✔ TripoSG\n", "prefs.json": "{}", "settings.env": "IMG3D_IDLE_MINUTES=30\n"}
    for name, txt in files.items():
        with open(os.path.join(app, name), "w", encoding="utf-8") as fh:
            fh.write(txt)
    gal = os.path.join(app, "outputs", "20261201-120000-abc")
    os.makedirs(gal, exist_ok=True)
    with open(os.path.join(gal, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"id": "20261201-120000-abc", "model": "triposg", "params": {"seed": 1},
                   "text": {"prompt_user": "我家的祕密貓咪"}, "result": {"print": {"shells": 1}}}, fh, ensure_ascii=False)
    os.makedirs(os.path.join(app, "outputs", "_jobs"))
    with open(os.path.join(app, "outputs", "_jobs", "j20261201-120001-abcd.json"), "w", encoding="utf-8") as fh:
        json.dump({"id": "j20261201-120001-abcd", "kind": "t2i", "title": "文字→圖片 4 張：我家的祕密貓咪",
                   "args": {"text": "我家的祕密貓咪"}, "status": "failed", "error": "文字轉圖片 失敗：測試",
                   "payload": [["我家的祕密貓咪"]]}, fh, ensure_ascii=False)
    run_d = os.path.join(app, "outputs", "_auto", "20261201-120002-def")       # 第五輪：最新的自動優化
    os.makedirs(run_d)
    with open(os.path.join(run_d, "run.json"), "w", encoding="utf-8") as fh:
        json.dump({"id": "20261201-120002-def", "state": "done", "stop": "no_gain", "advice": "我家的祕密貓咪",
                   "cands": [{"k": 0, "seed": 42, "thumb": "/workspace/秘密路徑/c00/thumb.jpg"}]}, fh, ensure_ascii=False)
    out_dir = os.path.join(TMP, "bundles")
    rc, out, err = _doctor(ws, f, "bundle", "--out", out_dir)
    assert rc == 0, (out, err)
    path = out.split("紀錄包：")[1].split("（")[0].strip()
    assert os.path.dirname(path) == out_dir and path.endswith(".tar.gz") and (os.stat(path).st_mode & 0o077) == 0
    with tarfile.open(path) as tar:
        names = [os.path.basename(m.name) for m in tar.getmembers()]
        blob = "\n".join(tar.extractfile(m).read().decode("utf-8") for m in tar.getmembers() if m.isfile())
    for secret in (hf, tg, rp, pw, "K" * 20, "987654321", "AAH" + "x" * 32, "我家的祕密貓咪"):
        assert secret not in blob, secret
    for never in ("hf_token.txt", "telegram.json", "runpod_key.txt", "password.txt"):
        assert never not in names, names
    for want in ("app.log", "setup.log", "setup-result.txt", "prefs.json", "settings.env", "nvidia-smi.txt",
                 "nvidia-smi-q.txt", "df.txt", "free.txt", "du-weights.txt", "metas.json", "bundle-info.txt", "jobs.json",
                 "auto-runs.json"):
        assert want in names, (want, names)
    assert "j20261201-120001-abcd" in blob and "文字轉圖片 失敗：測試" in blob, "背景工作的狀態、錯誤要在"
    assert "20261201-120002-def" in blob and "no_gain" in blob and "秘密路徑" not in blob, "自動優化的 run.json（沒有路徑）"
    assert "bot***/sendMessage" in blob and "密碼：***" in blob and "HF_TOKEN=***" in blob, blob
    assert "PUBLIC_KEY=***" in blob and "Bearer ***" in blob, blob
    assert "20261201-120000-abc" in blob and "啟動" in blob, "其他內容要保留"
    # 規則本身（不靠這台上的檔案）：別人的權杖格式也要換掉
    import doctor
    assert doctor.redact("bot123456789:%s/x" % ("A" * 35)) == "bot***:***/x"
    assert doctor.redact("token hf_%s end" % ("b" * 30)) == "token hf_*** end"
    assert doctor.redact("key rpa_%s" % ("C" * 25)) == "key rpa_***"
    assert doctor.redact("IMG3D_PASSWORD=abc HF_TOKEN=x") == "IMG3D_PASSWORD=*** HF_TOKEN=***"
    assert doctor.redact("密碼：secret1 其他") == "密碼：*** 其他"


def _selftest(name, level="gen", **env):
    import subprocess
    root = os.path.join(TMP, name)
    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_"))}
    e.update(OUT_DIR=os.path.join(root, "outputs"), IMG3D_FAKE_SECS="0.05", IMG3D_PREFS=os.path.join(root, "prefs.json"))
    e.update({k: str(v) for k, v in env.items()})
    r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--selftest", level],
                       capture_output=True, text=True, env=e, timeout=600)
    with open(os.path.join(root, "selftest.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    return r, data, root


def test_selftest_fake():
    """第四輪 R1：app.py --selftest gen 用網頁同一套程式：G01–G07 都 ✔；作品庫多了標題「自我測試」的候選；
    TRELLIS.2 只剩一個殼（刪掉一個內層殼）。load 也跑一次，兩級的結果合併在 selftest.json。"""
    r, data, root = _selftest("st-ok")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    rows = {x["code"]: x for x in data["rows"]}
    assert sorted(rows) == ["G%02d" % i for i in range(1, 11)], sorted(rows)
    assert "512 → 768" in rows["G08"]["text"] and "差距 p95" in rows["G08"]["text"], rows["G08"]
    assert "輪廓" in rows["G09"]["text"] and "方向 az" in rows["G09"]["text"], rows["G09"]
    assert all(x["status"] == "ok" for x in rows.values()), [(k, x["status"], x["text"]) for k, x in rows.items()]
    assert "刪掉內層殼 1 個" in rows["G04"]["text"] and "殼 1" in rows["G04"]["text"], rows["G04"]
    assert "FlashVDM 有開" in rows["G02"]["text"] and "3 個角度" in rows["G03"]["text"]
    assert os.path.exists(os.path.join(root, ".selftest-done"))
    entries = store.list_entries(os.path.join(root, "outputs"))
    # 第二階段：G10 二次精修多一筆（超細，精修 G02 那筆）
    assert len(entries) == 6 and all(m["title"] == "自我測試" and m["candidate"] and m["selftest"] for m in entries), \
        [(m["model"], m["title"]) for m in entries]
    assert {m["model"] for m in entries} == {"triposg", "hunyuan21", "hunyuan2mv", "trellis2"}
    assert "二次精修" in rows["G10"]["text"] and "把關" in rows["G10"]["text"], rows["G10"]
    assert [m["params"]["preset"] for m in entries].count("ultra") == 1
    assert not os.path.exists(os.path.join(root, "outputs", "_tmp", "selftest")), "暫存的輸入圖要清掉"
    assert "✔ [G07]" in r.stdout
    assert store.delete_candidates(os.path.join(root, "outputs")) == 6, "「刪除未選的候選」一次清掉"
    # load：合併，不蓋掉 gen 的結果
    import subprocess
    e = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_"))}
    e.update(OUT_DIR=os.path.join(root, "outputs"), IMG3D_PREFS=os.path.join(root, "prefs.json"))
    r2 = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--selftest", "load"],
                        capture_output=True, text=True, env=e, timeout=600)
    assert r2.returncode == 0, r2.stderr[-2000:]
    with open(os.path.join(root, "selftest.json"), encoding="utf-8") as fh:
        d2 = json.load(fh)
    codes = [x["code"] for x in d2["rows"]]
    assert codes[:7] == ["G0%d" % i for i in range(1, 8)] and "L01" in codes and "L09" in codes, codes
    assert "L11" in codes, codes
    assert d2["levels"] == ["gen", "load"]


def test_selftest_one_failure_continues():
    """第四輪 R1：TRELLIS.2 的背景程式當掉 → 只有 TRELLIS.2 那兩行 ✘（中文原因），其他照跑，結束代碼 0。"""
    r, data, _root = _selftest("st-crash", IMG3D_FAKE_CRASH=1)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = {x["code"]: x for x in data["rows"]}
    bad = sorted(k for k, x in rows.items() if x["status"] == "fail")
    assert bad == ["G04", "G05"], [(k, x["status"], x["text"]) for k, x in rows.items()]
    assert "背景程式中途結束" in rows["G04"]["text"] and "下載紀錄包" in rows["G04"]["hint"], rows["G04"]
    assert "Traceback" not in rows["G04"]["text"] and rows["G04"].get("detail"), "細節放 detail，不放在那一行"
    assert all(rows[k]["status"] == "ok" for k in ("G01", "G02", "G03", "G06", "G07"))


def test_doctor_runs_selftest():
    """第四輪 R1：doctor.sh gen 透過 app.py --selftest 跑；網頁開著就不搶顯卡（除非 --force）。"""
    import copy
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    fx = copy.deepcopy(FX_RUNPOD)
    fx["run"]["pgrep"] = [0, "4242 python /x/img-to-3d/app.py --port 7860\n"]
    ws, f = _doctor_ws("doc-gen", fx)
    os.makedirs(os.path.join(ws, "img3d-venv"), exist_ok=True)
    open(os.path.join(ws, "img3d-venv", ".installed-v1"), "w").close()
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_", "HF_", "OUT_DIR"))}
    env.update(IMG3D_SYS_PY=sys.executable, IMG3D_FAKE_SECS="0.05")

    def doc(*a):
        return subprocess.run(["bash", os.path.join(ws, "img-to-3d", "doctor.sh")] + list(a) + ["--fake", f],
                              capture_output=True, text=True, env=env, timeout=600)
    r = doc("gen")
    assert "⚠ [G00] 網頁正在跑" in r.stdout and "-Doctor gen" in r.stdout, r.stdout
    r = doc("gen", "--force")
    codes = _codes(r.stdout)
    assert [c for c in codes if c.startswith("G")] == ["G%02d" % i for i in range(1, 11)], r.stdout[-3000:]
    assert all(l.startswith("✔") for l in r.stdout.splitlines() if l[3:5] == "[G"), r.stdout


def test_page_doctor_buttons():
    """第四輪 R1：網頁「其他設定」的「自我檢查」「下載紀錄包」（假模式用假的 4090 資料，不碰這台機器）。"""
    app = _fake_app("page-doctor")
    with open(os.path.join(app.LOG_DIR, "app.log"), "w", encoding="utf-8") as fh:
        fh.write("12:00 網頁介面啟動\nHF_TOKEN=hf_%s\n" % ("z" * 30))
    md = app.run_doctor()
    assert md.startswith("```") and "[E01]" in md and "RTX 4090" in md and "===== 結果" in md, md
    up = app.make_bundle()
    path = up["value"]
    assert up["visible"] and path.endswith(".tar.gz") and path.startswith(os.path.join(app.OUT_DIR, "_tmp")), up
    import tarfile
    with tarfile.open(path) as tar:
        blob = "".join(tar.extractfile(m).read().decode("utf-8") for m in tar.getmembers() if m.isfile())
    assert "網頁介面啟動" in blob and "z" * 30 not in blob


def test_pins_match_tested_versions():
    """第四輪 A9：setup.sh 的 pins-a.txt 就是這個測試環境裡的版本（我們自己的程式只在這些版本測過）。"""
    import re
    from importlib import metadata
    with open(os.path.join(POD, "setup.sh"), encoding="utf-8") as fh:
        src = fh.read()
    block = src.split("<<'PINS'\n", 1)[1].split("\nPINS\n", 1)[0]
    pins = dict(l.split("==") for l in block.splitlines() if l.strip())
    assert {"numpy", "trimesh", "scipy", "gradio_client", "fastapi", "starlette", "pydantic"} <= set(pins), pins
    diff = {k: (v, metadata.version(k)) for k, v in pins.items() if metadata.version(k) != v}
    assert not diff, "pins-a 跟測試環境不一樣（改其中一邊）：%s" % diff
    assert re.search(r"pip_a\(\) \{.*-c \"\$APP/pins-a.txt\".*warn \"固定版本裝不起來", src, re.S), "要有不固定的重試"
    assert 'freeze > "$APP/freeze-a.txt"' in src and "freeze-b.txt" in src


def _install_tree(name):
    """假的安裝位置：真的 install.sh、envlib.sh，加上會照環境變數表現的 setup.sh／doctor.sh／start.sh 替身。"""
    import shutil
    app = os.path.join(TMP, name, "img-to-3d")
    os.makedirs(app, exist_ok=True)
    for f in ("install.sh", "envlib.sh"):
        shutil.copy(os.path.join(POD, f), app)
    stubs = {
        "setup.sh": 'echo "setup 1"; echo "setup 2"; sleep "${STUB_SLEEP:-1}"; echo "setup 3"; exit "${STUB_RC:-0}"\n',
        "doctor.sh": 'echo "doctor $*"; touch "$(dirname "$0")/.selftest-done"\n',
        "start.sh": 'echo "start ran"; touch "$(dirname "$0")/.started"\n',
    }
    for f, body in stubs.items():
        with open(os.path.join(app, f), "w") as fh:
            fh.write("#!/usr/bin/env bash\n" + body)
    return app


def test_install_wrapper():
    """第四輪 R2：install.sh 背景安裝、寫 setup.log、結束代碼跟安裝一樣；失敗不啟動；重跑會接上；
    SSH 斷線（SIGHUP）不會中斷。用替身的 setup／doctor／start，不會真的安裝。"""
    import shutil
    import signal
    import subprocess
    if not _bash() or not shutil.which("flock") or not shutil.which("setsid"):
        print("      （沒有 bash／flock／setsid，跳過）")
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("IMG3D_")}

    def run(app, **kv):
        return subprocess.run(["bash", os.path.join(app, "install.sh")], capture_output=True, text=True,
                              env=dict(env, **{k: str(v) for k, v in kv.items()}), timeout=60)

    # (1) 成功：輸出、自我測試（第一次）、啟動、代碼 0
    app = _install_tree("inst-ok")
    r = run(app, STUB_RC=0)
    assert r.returncode == 0, (r.stdout, r.stderr)
    for want in ("安裝開始", "setup 1", "setup 3", "doctor all", "start ran", "結束（代碼 0）"):
        assert want in r.stdout, (want, r.stdout)
    with open(os.path.join(app, "setup.log"), encoding="utf-8") as fh:
        assert "setup 2" in fh.read()
    # 第二次：已經做過自我測試 → 不再跑；setup.log 是累加的，但只印這一次的
    r = run(app, STUB_RC=0)
    assert r.returncode == 0 and "doctor all" not in r.stdout and r.stdout.count("安裝開始") == 1, r.stdout
    # IMG3D_SKIP_SELFTEST
    app_s = _install_tree("inst-skip")
    r = run(app_s, IMG3D_SKIP_SELFTEST=1)
    assert r.returncode == 0 and "doctor all" not in r.stdout and "start ran" in r.stdout, r.stdout
    # (2) 失敗：代碼一樣、不啟動
    app2 = _install_tree("inst-fail")
    r = run(app2, STUB_RC=3)
    assert r.returncode == 3 and "start ran" not in r.stdout and "結束（代碼 3）" in r.stdout, r.stdout
    assert not os.path.exists(os.path.join(app2, ".started")) and "doctor" not in r.stdout
    # (3) 重跑接上正在跑的那一次
    app3 = _install_tree("inst-attach")
    e3 = dict(env, STUB_RC="5", STUB_SLEEP="3")
    first = subprocess.Popen(["bash", os.path.join(app3, "install.sh")], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, env=e3)
    time.sleep(1.0)
    second = subprocess.run(["bash", os.path.join(app3, "install.sh")], capture_output=True, text=True, env=e3,
                            timeout=60)
    out1, _ = first.communicate(timeout=60)
    assert "接上" in second.stdout and second.returncode == 5, (second.stdout, second.stderr)
    assert first.returncode == 5 and "setup 3" in second.stdout, (out1, second.stdout)
    with open(os.path.join(app3, "setup.log"), encoding="utf-8") as fh:
        assert fh.read().count("安裝開始") == 1, "只能有一個在裝"
    # (4) SIGHUP 打斷外面那一個（SSH 斷線）：裡面的照樣跑完
    app4 = _install_tree("inst-hup")
    outer = subprocess.Popen(["bash", os.path.join(app4, "install.sh")], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env=dict(env, STUB_RC="0", STUB_SLEEP="2"))
    time.sleep(0.8)
    outer.send_signal(signal.SIGHUP)
    outer.wait(timeout=10)
    rcf = os.path.join(app4, ".install.rc")
    for _ in range(100):
        if os.path.exists(rcf):
            break
        time.sleep(0.1)
    assert os.path.exists(rcf), "裡面的安裝被斷線打斷了"
    with open(rcf) as fh:
        assert fh.read().strip() == "0"
    with open(os.path.join(app4, "setup.log"), encoding="utf-8") as fh:
        log = fh.read()
    assert "setup 3" in log and "結束（代碼 0）" in log and os.path.exists(os.path.join(app4, ".started")), log
    # 背景啟動的程式不能留著鎖：鎖是空的
    r = subprocess.run(["flock", "-n", os.path.join(app4, ".install.lock"), "true"], capture_output=True)
    assert r.returncode == 0, "鎖還被拿著"
    # 放錯位置的腳本不跑
    bad = os.path.join(TMP, "inst-misplaced")
    os.makedirs(bad, exist_ok=True)
    shutil.copy(os.path.join(POD, "install.sh"), bad)
    r = subprocess.run(["bash", os.path.join(bad, "install.sh")], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 1 and "腳本要放在" in r.stdout, r.stdout


def test_powershell_static():
    """第四輪 R4：start.ps1／fetch.ps1／tools/check-ps.ps1 的靜態檢查（這裡沒有 PowerShell；真的解析器在 Windows 上跑
    tools\\check-ps.ps1）：編碼、括號、保留變數、新參數、所有 ssh／scp 都經過 Invoke-Remote、遠端指令只用單引號。"""
    import re
    import pscheck
    root = os.path.dirname(POD)
    for name, ascii_ok in (("start.ps1", False), ("fetch.ps1", False), (os.path.join("tools", "check-ps.ps1"), True)):
        errs, params = pscheck.check(os.path.join(root, name), ascii_ok=ascii_ok)
        assert not errs, (name, errs)
    _e, p_start = pscheck.check(os.path.join(root, "start.ps1"))
    _e, p_fetch = pscheck.check(os.path.join(root, "fetch.ps1"))
    assert {"dryrun", "remoteroot", "doctor", "skipselftest", "ssh", "hftoken", "telegramtoken"} <= set(p_start), p_start
    assert {"bundle", "dryrun", "remoteroot", "ssh"} <= set(p_fetch), p_fetch
    with open(os.path.join(root, "tools", "check-ps.ps1"), "rb") as fh:
        raw = fh.read()
    assert all(b < 128 for b in raw) and b"ParseFile" in raw and b"\r\n" in raw
    for name in ("start.ps1", "fetch.ps1"):
        with open(os.path.join(root, name), encoding="utf-8-sig") as fh:
            src = fh.read()
        code = [l for l in src.splitlines() if not l.lstrip().startswith("#")]
        native = [l for l in code if re.search(r"&\s*(ssh|scp)\b", l)]
        assert not native, ("ssh／scp 要經過 Invoke-Remote", native)
        assert "function Invoke-Remote" in src and "LogLevel=ERROR" in src and "UserKnownHostsFile=" in src
        assert "StrictHostKeyChecking=accept-new" in src and "/workspace/img-to-3d" not in src, name
        assert "([\\w\\-]+)@([\\w\\.\\-]+)" in src, "任何使用者都可以"
        for l in code:          # 送到遠端的指令：PowerShell 5.1 會吃掉雙引號 → 只能用單引號
            if re.match(r"\s*\$(remoteCmd|remote|fixEol)\s*=", l):
                assert '"' not in l, l
    with open(os.path.join(root, "start.ps1"), encoding="utf-8-sig") as fh:
        st = fh.read()
    assert "install.sh" in st and "IMG3D_SKIP_SELFTEST=1" in st and "--takeover" in st and "setup.sh" not in st.split(
        "$remoteCmd = '{0} && {1}bash")[1][:80]
    with open(os.path.join(root, "fetch.ps1"), encoding="utf-8-sig") as fh:
        assert "doctor.sh bundle" in fh.read()


def test_arch_gate():
    import app
    root = os.path.join(TMP, "archws")
    v1, v2, w = (os.path.join(root, x) for x in ("venv", "venv2", "weights"))
    for d in (v1, os.path.join(v2, "bin"), w, os.path.join(root, "hy21", "hy3dshape", "hy3dshape")):
        os.makedirs(d, exist_ok=True)
    for f in (os.path.join(v2, "bin", "python"), os.path.join(v2, ".installed-v1"),
              os.path.join(v2, ".installed-trellis"), os.path.join(w, ".done-trellis2"), os.path.join(w, ".done-t2i"),
              os.path.join(w, ".done-hy21"), os.path.join(v1, ".installed-hy21")):
        open(f, "w").close()
    saved = {k: getattr(app, k) for k in ("FAKE", "VENV_DIR", "VENV2_DIR", "VENV2_PY", "WEIGHTS_DIR", "HUNYUAN21_DIR",
                                          "AVAILABLE", "T2I_OK", "GPU")}
    old = _env(IMG3D_GPU_CAP="8.6")
    try:
        app.FAKE = False
        app.VENV_DIR, app.VENV2_DIR, app.WEIGHTS_DIR = v1, v2, w
        app.VENV2_PY = os.path.join(v2, "bin", "python")
        app.HUNYUAN21_DIR = os.path.join(root, "hy21")
        app.GPU = {}
        app.detect_models()                      # 沒有 .build-arch（舊安裝）→ 不擋
        assert app.AVAILABLE == ["triposg", "hunyuan21", "trellis2"] and app.T2I_OK and not app.ARCH_NOTES
        for v in (v1, v2):
            with open(os.path.join(v, ".build-arch"), "w") as fh:
                fh.write("8.6;8.9\n")
        app.detect_models()
        assert "trellis2" in app.AVAILABLE and not app.ARCH_NOTES
        os.environ["IMG3D_GPU_CAP"] = "8.0"      # A100：不在清單裡
        app.detect_models()
        assert "trellis2" not in app.AVAILABLE and len(app.ARCH_NOTES) == 2, (app.AVAILABLE, app.ARCH_NOTES)
        assert "TRELLIS.2 是替另一種顯卡編譯的" in app.ARCH_NOTES[0]
        line = app.status_line()
        assert "TRELLIS.2 是替另一種顯卡編譯的" in line and "要 Hugging Face 權杖" not in line, line
    finally:
        for k, v in saved.items():
            setattr(app, k, v)
        del app.ARCH_NOTES[:]
        _restore(old)


# ───────────────────────── 第三輪：切成兩半、列印範圍、列印分析 ─────────────────────────

def test_split_halves():
    import printprep as pp
    import trimesh
    box = trimesh.creation.box([60, 40, 100])
    box.apply_translation([0, 0, 50])
    cap = trimesh.creation.capsule(height=80, radius=20)
    cap.apply_translation([0, 0, -cap.bounds[0][2]])
    for mesh, ax in ((box, "z"), (cap, "z"), (cap, "x"), (box, "y")):
        a, b, pins, info = pp.split(mesh, ax, 0.5)
        assert pp.is_manifold(a) and pp.is_manifold(b), info
        hole = info["pins"] * np.pi * (info["pin"]["hole_d_mm"] / 2) ** 2 * 2 * info["pin"]["hole_depth_mm"]
        assert abs((a.volume + b.volume) - (mesh.volume - hole)) < 0.01 * mesh.volume, (ax, a.volume + b.volume)
        assert pp.base_area(a) > 100 and pp.base_area(b) > 100, "切面朝下、貼平台"
        assert abs(a.bounds[0][2]) < 1e-6 and abs(b.bounds[0][2]) < 1e-6
        assert info["pins"] == 2 and pins is not None and pins.is_watertight and len(pins.split()) == 2, info
    a, b, _p, info = pp.split(box, "z", 0.3)
    assert abs(a.extents[2] - 30) < 0.01 and abs(b.extents[2] - 70) < 0.01, (a.extents, b.extents)
    rod = trimesh.creation.cylinder(radius=2, height=100)
    rod.apply_translation([0, 0, 50])
    a, b, pins, info = pp.split(rod, "z", 0.5)
    assert info["pins"] == 0 and pins is None and "切面太小" in info["note"], info
    assert pp.split(box, "z", 0.5, pins=False)[2] is None
    lines = "\n".join(pp.split_lines(pp.split(box, "z", 0.5, build=[256, 256, 256])[3]))
    assert "定位孔 2 個" in lines and "放得進" in lines, lines


def test_split_rejects_open_mesh():
    import printprep as pp
    import trimesh
    opened = trimesh.creation.box([10, 10, 10])
    opened.update_faces(opened.face_normals[:, 2] < 0.5)
    try:
        pp.split(opened, "z", 0.5)
        raise AssertionError("不封閉要拒絕")
    except ValueError as e:
        assert "不是封閉的" in str(e)


def test_fits_build():
    import printprep as pp
    import trimesh
    big = trimesh.creation.box([300, 100, 100])
    big.apply_translation([0, 0, 50])
    rep = pp.report(big, thin=False, build=[256, 256, 256])
    assert not rep["fits"]["ok"] and rep["fits"]["over_mm"] == [44.0, 0.0, 0.0], rep["fits"]
    assert "超過可列印範圍 256 × 256 × 256 mm（超出 44 mm）" in "\n".join(pp.report_lines(rep))
    a, b, _p, info = pp.split(big, "x", 0.5, build=[256, 256, 256])
    assert all(p["fits"]["ok"] for p in info["parts"]), info["parts"]
    swap = pp.fits([100, 250, 100], [256, 200, 256])
    assert swap["ok"] and swap["rotated"], swap
    assert pp.fits([100, 250, 100], [256, 256, 256])["ok"]
    assert not pp.fits([100, 100, 300], [256, 256, 256])["ok"], "高度不能轉"
    assert "fits" not in pp.report(big, thin=False), "沒給 build 就不算"


def test_cut_preview_image():
    import printprep as pp
    import render
    import trimesh
    m = pp.to_printable(trimesh.creation.icosphere(3), 100)
    for ax, frac in (("z", 0.25), ("x", 0.5)):
        im = render.cut_preview(m, ax, frac, 256)
        a = np.asarray(im).astype(int)
        assert im.mode == "RGB" and im.size == (256, 256)
        red = (a[..., 0] > 180) & (a[..., 1] < 80) & (a[..., 2] < 80)
        if ax == "z":
            rows = np.nonzero(red.sum(1) > 200)[0]
            # 球的上下約佔 88%（margin 6%）：25% 的高度在畫面 y ≈ 128 + 0.5 × 0.88 × 128 附近
            assert len(rows) and 150 < rows.mean() < 190, rows
        else:
            cols = np.nonzero(red.sum(0) > 200)[0]
            assert len(cols) and abs(cols.mean() - 128) < 6, cols
    im2 = render.cut_preview(m, "z", 0.75, 256)
    assert not np.array_equal(np.asarray(im2), np.asarray(render.cut_preview(m, "z", 0.25, 256))), "位置變了圖要變"


def test_analyse_hollow():
    import printprep as pp
    import render
    import trimesh
    cube = trimesh.creation.box([40, 40, 40])
    cube.apply_translation([0, 0, 20])
    a = pp.analyse(cube)
    h2 = [h for h in a["hollow"] if h["wall_mm"] == 2.0][0]
    want = (40 ** 3 - 36 ** 3) / 1000.0
    assert abs(h2["material_cm3"] - want) < 0.05 * want, (h2, want)
    assert a["solid_cm3"] == 64.0 and a["thin_points"] == 0 and a["mm"] == 40, a
    assert a["hollow"][0]["saved_pct"] > a["hollow"][2]["saved_pct"], "壁越薄省越多"
    lines = "\n".join(pp.analysis_lines(a, 30))
    assert "實心：64.0 cm³，約 NT$ 1,920" in lines and "壁厚 2 mm" in lines, lines
    assert "NT$" not in "\n".join(pp.analysis_lines(a, 0)), "沒填價錢就不顯示"
    opened = trimesh.creation.box([10, 10, 10])
    opened.update_faces(opened.face_normals[:, 2] < 0.5)
    assert pp.analyse(opened) == {"error": "不是封閉的，算不準"}
    plate = trimesh.creation.box([40, 40, 0.6])
    plate.apply_translation([0, 0, 0.3])
    pa, pts = pp.analyse(plate, return_points=True)
    assert pa["thin_points"] > 100 and len(pts) == pa["thin_points"], pa
    out = os.path.join(TMP, "thin.jpg")
    n = render.thin_overlay(plate, pts, out)
    im = np.asarray(Image.open(out)).astype(int)
    assert n > 0 and ((im[..., 0] > 180) & (im[..., 1] < 80) & (im[..., 2] < 80)).sum() > 20


def test_gallery_split_and_analysis_handlers():
    app = _fake_app("galtools")
    gid, d = store.new_id(app.OUT_DIR)
    meta = store.base_meta(gid, "single", "triposg")
    meta["params"] = {"seed": 1, "preset": "fine"}
    import trimesh
    mesh = trimesh.creation.icosphere(3)
    mesh.apply_scale([1.0, 1.4, 0.8])
    app.write_outputs(d, meta, mesh, {"longest": 300, "repair": True, "thin": False}, 1.0, {})
    m = store.read_meta(d)
    assert not m["result"]["print"]["fits"]["ok"], "300 mm 印不下"
    assert "超過可列印範圍" in app.result_md(m)
    im = app.gallery_cut_preview(gid, 300, "z", 50)
    assert im.size == (256, 256)
    files, md = app.gallery_split(gid, 300, "z", 50, True)
    names = sorted(os.path.basename(f) for f in files)
    assert gid + "-300mm-A.stl" in names and gid + "-300mm-B.stl" in names and gid + "-300mm-pins.stl" in names, names
    m = store.read_meta(d)
    assert len(m["splits"]) == 1 and m["splits"][0]["pins"] == 2 and m["splits"][0]["axis"] == "z", m["splits"]
    assert "已切成兩半（300 mm）" in md and "切成兩半：300 mm、上下、50%" in md, md
    app.gallery_split(gid, 300, "x", 40, False)              # 同尺寸再切一次 → 取代
    m = store.read_meta(d)
    assert len(m["splits"]) == 1 and m["splits"][0]["axis"] == "x" and m["splits"][0]["pins"] == 0
    assert not os.path.exists(os.path.join(d, gid + "-300mm-pins.stl")), "沒加定位孔就刪掉舊的銷"
    md2, img = app.gallery_analyse(gid, 80)
    m = store.read_meta(d)
    assert "80" in m["analysis"] and m["analysis"]["80"]["solid_cm3"] > 0, m.get("analysis")
    assert "列印分析（80 mm）" in md2
    assert "列印分析（80 mm）：實心" in app.detail_md(m)
    out = app.detail_outputs(gid)
    assert len(out) == 14 and out[11] is None and out[12] == ""


# ───────────────────────── 第三輪：多張、文字的檢查；門檻可以改 ─────────────────────────

def test_preprocess_measures_multi_and_text():
    import preprocess as prep
    prep.configure(fake=True, log=lambda *a: None)
    prep._CACHE.clear()
    ok = _img(os.path.join(TMP, "m-ok.png"), (900, 900), [("e", (250, 200, 650, 750), (230, 180, 40))])
    r = prep.raw(ok)
    _, ck, info = prep.apply(r)
    me = info["measures"]
    for k in ("border", "second_blob", "subject_frac", "bbox_px", "src_px", "blur_var", "subject_h"):
        assert k in me, (k, me)
    assert ck == [] and me["src_px"] == 900 and 0.55 < me["subject_h"] < 0.65, me
    # 門檻可以改（prefs.json 的 checks）：主體 0.61 → 「太小」門檻改成 0.7 就會提醒
    prep.configure(fake=True, log=lambda *a: None, checks={"small": 0.7, "blur": "壞掉"})
    assert r["close"] and prep.apply(r)[1] == [], "已經自動裁近、像素夠 → 不用提醒太小"
    big = prep.raw(_img(os.path.join(TMP, "m-big.png"), (900, 900), [("e", (100, 100, 800, 800), (230, 180, 40))]))
    prep.configure(fake=True, log=lambda *a: None, checks={"small": 0.9, "blur": "壞掉"})
    assert big["close"] is None and {c["code"] for c in prep.apply(big)[1]} == {"small"}
    assert prep.CFG["checks"]["blur"] == prep.BLUR_VAR, "壞掉的值要忽略"
    prep.configure(fake=True, log=lambda *a: None)
    # 多張：背面拍得比較遠（一半大）→ scale
    app = _fake_app("mv")
    paths = {
        "front": ok,
        "left": _img(os.path.join(TMP, "m-left.png"), (900, 900), [("e", (300, 210, 600, 740), (230, 180, 40))]),
        "back": _img(os.path.join(TMP, "m-back.png"), (900, 900), [("e", (350, 340, 550, 610), (230, 180, 40))]),
    }
    views, infos, cks = app.prep_multi(paths, False, 0, False)
    assert [c["code"] for c in cks["back"]] == ["scale"] and cks["left"] == [] and cks["front"] == [], cks
    assert "比正面遠" in cks["back"][0]["text"]
    md = app.multi_advice(infos, cks)
    assert "**背面**：這張拍得比正面遠" in md, md
    gal, md2 = app.prep_preview_multi(paths["front"], paths["left"], paths["back"], None, False, 0, False)
    assert len(gal) == 3 and [c for _i, c in gal] == ["正面", "左側", "背面"] and "背面" in md2
    view, files, info, seed, prev, adv = app.generate_multi(
        paths["front"], paths["left"], paths["back"], None, 0, 80, 25, 5.0, 256, 3, False, "draft", True, 0,
        False, 0, False, progress=_noprog)
    m = store.list_entries(app.OUT_DIR, model="hunyuan2mv")[0]
    assert m["id"] in info and "下一步" in info, info
    assert sorted(m["prep"]["views"]) == ["back", "front", "left"] and "scale" in m["prep"]["views"]["back"]["checks"]
    dm = app.detail_md(m)
    assert "背面 去背" in dm and "距離不一樣" in dm and "subject_h" in dm, dm
    # 文字分頁：去背＋檢查＋自動放大，存進 meta.prep
    small = _img(os.path.join(TMP, "t2i-cand.png"), (1024, 1024), [("e", (450, 450, 600, 620), (60, 120, 220))])
    big, cutp, adv = app._t2i_pick(small)
    assert "放大" in adv and os.path.exists(small[:-4] + "-prep.json"), adv
    state = {"files": [small], "seeds": [5], "prompt_user": "一顆藍色的蛋", "prompt_final": "x", "style": "公仔／玩具"}
    v, f, info, s = app.t2i_to_3d(state, 0, "auto", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft",
                                  True, 0, progress=_noprog)
    m = [x for x in store.list_entries(app.OUT_DIR) if x["mode"] == "text"][0]
    assert m["mode"] == "text" and m["prep"]["upscaled"] and m["params"]["auto"], m["prep"]


# ───────────────────────── 第五版：背景工作（離開網頁也會繼續） ─────────────────────────

def _mgr(name, runner, **kw):
    import jobs
    root = os.path.join(TMP, "jobs-" + name)
    kw.setdefault("log", lambda *a: None)
    m = jobs.JobManager(root, runner, **kw)
    m.load()
    return m


def _job_app(name, secs=0.05):
    """app 假模式＋自己的背景工作（停掉上一個測試的）。"""
    app = _fake_app(name)
    app.FAKE_SECS = secs
    if app.JOBS is not None:
        app.JOBS.stop()
    app.setup_jobs()
    return app


def _gimg(name, color=(230, 180, 40)):
    return _img(os.path.join(TMP, name), (600, 600), [("e", (150, 120, 450, 500), color)])


def test_jobs_lifecycle_and_persistence():
    import jobs

    def runner(job, ctl):
        ctl.progress(0.1, desc="第一步")
        im = Image.new("RGB", (32, 32), (255, 0, 0))
        ctl.payload(("a", im, {"__type__": "update", "visible": True}, [("x.png", "cap")]))
        ctl.progress(0.9, desc="最後")
        ctl.payload(("b", im, None, []))
        ctl.note("提醒一下")

    m = _mgr("life", runner)
    src = os.path.join(TMP, "life-in.png")
    Image.new("RGB", (8, 8)).save(src)
    job, new = m.submit("k", "single", "測試", {"image": src, "n": 2}, files={"image": src})
    assert new and job["status"] == "queued" and job["args"]["image"] != src, job
    assert os.path.exists(job["args"]["image"]) and m.busy()
    assert os.path.exists(os.path.join(m.root, job["id"] + ".json")), "排好就要寫檔"
    m.start()
    j = m.wait(job["id"], 10)
    assert j["status"] == "done" and j["error"] == "" and j["started"] and j["finished"], j
    assert j["progress"]["desc"] == "最後" and j["notes"] == ["提醒一下"], j
    p = jobs.decode(j["payload"])
    assert p[0] == "b" and p[1].endswith(".png") and os.path.exists(p[1]), p
    for _ in range(100):               # 狀態先寫好才刪（中途當掉還能重跑），電腦忙的時候會晚一點點
        if not os.path.exists(os.path.join(m.root, job["id"], "in")):
            break
        time.sleep(0.05)
    assert not os.path.exists(os.path.join(m.root, job["id"], "in")), "做完就刪輸入的複本"
    assert not m.busy()
    m.stop()
    # 程式重開：讀回來一模一樣（畫面也拿得到）
    m2 = _mgr("life", runner)
    j2 = m2.get(job["id"])
    assert j2["status"] == "done" and jobs.decode(j2["payload"]) == p and j2["title"] == "測試"
    assert not [f for f in os.listdir(m.root) if f.endswith(".tmp")], "暫存檔要改名掉"
    # 編碼：從檔案打開的圖直接用原檔，不另存
    im = Image.open(src)
    assert jobs.encode([im], os.path.join(TMP, "enc"))[0] == {"__img__": src}
    assert jobs.encode(np.float32(1.5), TMP) == 1.5 and jobs.encode(object(), TMP) is None


def test_jobs_queue_order_and_duplicates():
    import threading
    gate = threading.Event()
    order = []

    def runner(job, ctl):
        order.append(job["args"]["n"])
        if job["args"]["n"] == 0:
            gate.wait(10)

    clk = _Clock()
    m = _mgr("queue", runner, clock=clk)
    m.start()
    a, _ = m.submit("k", "single", "零", {"n": 0}, dedupe="d0")
    for _ in range(100):
        if m.get(a["id"])["status"] == "running":
            break
        time.sleep(0.02)
    b, _ = m.submit("k", "multi", "一", {"n": 1}, dedupe="d1")
    c, _ = m.submit("k", "single", "二", {"n": 2}, dedupe="d2")
    assert m.position(a["id"]) == 0 and m.position(b["id"]) == 1 and m.position(c["id"]) == 2
    assert m.latest("single", active=True)["id"] == a["id"], "正在跑的那個優先"
    # 連點：一樣的設定 8 秒內 → 不會再排一個
    b2, new = m.submit("k", "multi", "一", {"n": 1}, dedupe="d1")
    assert not new and b2["id"] == b["id"]
    clk.t += 30
    b3, new = m.submit("k", "multi", "一", {"n": 1}, dedupe="d1")
    assert not new and b3["id"] == b["id"], "還在排隊的一樣設定也不重複"
    assert "還沒開始" in m.cancel(c["id"]) and m.get(c["id"])["status"] == "cancelled"
    gate.set()
    assert m.wait(b["id"], 10)["status"] == "done"
    assert order == [0, 1], order
    clk.t += 30
    _b4, new = m.submit("k", "multi", "一", {"n": 1}, dedupe="d1")
    assert new, "做完而且超過 8 秒 → 可以再排"
    m.wait(_b4["id"], 10)
    m.stop()


def test_jobs_prune_keeps_gallery():
    made = os.path.join(TMP, "prune-gallery")
    os.makedirs(made, exist_ok=True)
    with open(os.path.join(made, "keep.txt"), "w") as fh:
        fh.write("x")

    def runner(job, ctl):
        pass
    m = _mgr("prune", runner, keep=5, entry_ok=lambda g: True)
    m.start()
    ids = []
    for i in range(8):
        j, _ = m.submit("k", "single", "第 %d 個" % i, {"i": i})
        m.wait(j["id"], 10)
        ids.append(j["id"])
    m.stop()
    left = [j["id"] for j in m.list()]
    assert len(left) == 5 and set(left) == set(ids[-5:]), left
    assert len([f for f in os.listdir(m.root) if f.endswith(".json")]) == 5
    assert os.path.exists(os.path.join(made, "keep.txt")), "刪紀錄不能碰作品庫"
    assert m.remove(ids[-1]) and len(m.list()) == 4
    assert not os.path.exists(os.path.join(m.root, ids[-1] + ".json"))


def test_jobs_restart_interrupted_and_rerun():
    import json as _json
    import jobs
    src = os.path.join(TMP, "rr-in.png")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(src)
    m = _mgr("restart", lambda job, ctl: None)
    job, _ = m.submit("k", "single", "做一半", {"image": src}, files={"image": src})
    # 假裝程式在跑到一半時被關掉：紀錄停在 running，留下一個做一半（沒有 meta.json）的作品
    p = os.path.join(m.root, job["id"] + ".json")
    with open(p, encoding="utf-8") as fh:
        rec = _json.load(fh)
    rec.update(status="running", started=time.time(), made=["half", "whole"])
    with open(p, "w", encoding="utf-8") as fh:
        _json.dump(rec, fh)
    gone = []
    m2 = _mgr("restart", lambda job, ctl: ctl.progress(1.0, desc="好了"),
              entry_ok=lambda g: g == "whole", discard=gone.append)
    j = m2.get(job["id"])
    assert j["status"] == "interrupted" and "沒有做完" in j["error"], j
    assert j["entries"] == ["whole"] and gone == ["half"], (j, gone)
    assert not m2.busy()
    new, ok = m2.rerun(job["id"])
    assert ok and new["id"] != job["id"] and new["extra"]["rerun_of"] == job["id"], new
    assert os.path.exists(new["args"]["image"]) and new["args"]["image"] != j["args"]["image"]
    m2.start()          # 檢查完才開始做：做完就會刪掉輸入圖，機器忙的時候會比上面那行先跑完
    assert m2.wait(new["id"], 10)["status"] == "done"
    m2.stop()
    assert m2.rerun("nope")[0] is None
    assert m2.rerun(new["id"]) == (None, "原本的輸入圖片已經不在了，請重新上傳"), "做完的工作輸入已經刪了"
    assert jobs.STATUS_ZH["interrupted"] == "中斷"


def test_worker_progress_exception_deferred():
    """取消（進度回呼丟例外）不能讓背景程式的通訊亂掉：這次呼叫做完才丟，下一次呼叫正常。"""
    import jobs
    w = worker("trellis", "worker_trellis.py")
    w.start()
    try:
        img = rgba_png(os.path.join(TMP, "defer.png"))
        seen = []

        def prog(p, d):
            seen.append(p)
            raise jobs.JobCancelled()
        try:
            w.call("run", on_progress=prog, image=img, seed=1, pipeline_type="512", out=os.path.join(TMP, "d.ply"))
            raise AssertionError("要丟 JobCancelled")
        except jobs.JobCancelled:
            pass
        assert len(seen) == 1 and os.path.exists(os.path.join(TMP, "d.ply")), "做完才丟、回呼只叫一次"
        assert w.call("ping")["pong"] is True
    finally:
        w.stop()


def test_jobs_batch_runs_without_page():
    """一次 4 個：沒有人在看網頁（沒有任何輪詢）也會全部做完；回來時畫面、候選、保留都正常。"""
    app = _job_app("jbatch")
    img = _gimg("jbatch.png")
    out = app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 7, False, "draft", 4,
                            True, 0, False, 0, True)
    assert len(out) == 16 and "可以離開這個網頁" in "".join(x for x in out if isinstance(x, str)), out
    job = app.JOBS.list()[0]
    assert job["kind"] == "single" and job["title"].startswith("單張・TripoSG 草稿 × 4"), job
    os.remove(img)                                   # Gradio 的暫存檔不見了也沒關係（已經複製）
    j = app.JOBS.wait(job["id"], 60)
    assert j["status"] == "done" and len(j["entries"]) == 4, j
    r = app.render_single()
    assert len(r) == 15 and r[14].endswith("input.png"), r[14]
    assert app.render_single(None, "/some/new.png")[14] == {"__type__": "update"}, "換了新照片就不動"
    assert r[0] and r[0].endswith(".glb") and r[10] == j["entries"][-1], r
    assert r[9]["ids"] == j["entries"] and len(r[8]["value"]) == 4 and r[8]["visible"], r[8]
    assert "一次 4 個" in r[2] and r[3] == 7 and r[4].endswith(".png"), r[2]
    assert not os.path.exists(os.path.join(app.OUT_DIR, "_jobs", job["id"], "in")), "做完就刪輸入的複本"
    md = app.batch_keep(j["entries"][1], r[9])[1]
    assert "已保留" in md
    r2 = app.render_single()
    assert sum(1 for _p, c in r2[8]["value"] if c.startswith("✓")) == 1, "保留過的打 ✓（照作品庫重畫）"
    # 程式重開：從紀錄畫回來一模一樣
    app.JOBS.stop()
    app.setup_jobs()
    r3 = app.render_single()
    assert r3[0] == r[0] and r3[9] == r[9] and r3[10] == r[10]
    st = app.job_status_html(("single",))
    assert "上一次" in st and "花了" in st, st
    h = app.history_html()
    assert "4 件進作品庫" in h and h.count("job-open") == 4 and "完成" in h, h
    # 作品刪掉了：畫面不能指到不存在的檔案
    store.delete_entry(app.OUT_DIR, j["entries"][-1])
    r4 = app.render_single()
    assert r4[0] is None and len(r4[8]["value"]) == 3, r4[0]


def test_jobs_failure_cancel_and_partial_cleanup():
    import gradio as gr
    app = _job_app("jfail", secs=0.6)
    img = _gimg("jfail.png")
    app.AVAILABLE.remove("trellis2")
    try:
        app.submit_single(img, "trellis2", 0, 80, 12, 7.5, 256, "512", True, 1, False, "draft", 1,
                          True, 0, False, 0, True)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 30)
    finally:
        app.AVAILABLE.append("trellis2")
    assert j["status"] == "failed" and "沒有安裝" in j["error"] and j["entries"] == [], j
    st = app.job_status_html(("single",))
    assert "失敗" in st and "沒有安裝" in st, st
    try:
        app.submit_single(None, "triposg", 0, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                          True, 0, False, 0, True)
        raise AssertionError("沒有圖要馬上說")
    except gr.Error as e:
        assert "上傳" in e.message
    # 進行中取消：做完目前這一個種子就停；做一半的資料夾要清掉
    app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "fine", 4,
                      True, 0, False, 0, True)
    job = app.JOBS.list()[0]
    for _ in range(300):
        if app.JOBS.get(job["id"])["made"]:
            break
        time.sleep(0.02)
    out = app.cancel_tab("single")
    assert len(out) == 16
    j = app.JOBS.wait(job["id"], 60)
    assert j["status"] == "cancelled" and 0 <= len(j["entries"]) < 4, j
    for gid in j["made"]:
        d = os.path.join(app.OUT_DIR, gid)
        assert (gid in j["entries"]) == os.path.isdir(d), (gid, j)
    assert all(store.read_meta(os.path.join(app.OUT_DIR, g)) for g in j["entries"])
    # 排隊中的取消
    app.JOBS.stop()
    app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 3, False, "draft", 1,
                      True, 0, False, 0, True)
    q = app.JOBS.list()[0]
    assert q["status"] == "queued" and "排隊中" in app.job_status_html(("single",))
    assert app.history_cmd("cancel:%s|1" % q["id"]) and app.JOBS.get(q["id"])["status"] == "cancelled"
    assert "重跑" in app.history_html()
    app.history_cmd("rerun:%s|2" % q["id"])
    assert app.JOBS.list()[0]["status"] == "queued" and app.JOBS.list()[0]["id"] != q["id"]
    app.history_cmd("remove:%s|3" % q["id"])
    assert app.JOBS.get(q["id"]) is None
    app.JOBS.start()
    assert app.JOBS.wait(app.JOBS.list()[0]["id"], 30)["status"] == "done"


def test_jobs_restart_app_level():
    """程式在生成中途被關掉 → 重開後「中斷」、可以重跑，重跑會用當初複製的那張圖。"""
    app = _job_app("jrestart", secs=0.5)
    img = _gimg("jrestart.png")
    app.JOBS.stop()                  # 「程式被關掉」時還在排隊（進行中的情況見 test_jobs_restart_interrupted_and_rerun）
    app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 2,
                      True, 0, False, 0, True)
    job = app.JOBS.list()[0]
    app.setup_jobs(start=False)
    j = app.JOBS.get(job["id"])
    assert j["status"] == "interrupted", j
    assert "中斷" in app.job_status_html(("single",)) and "重跑" in app.history_html()
    app.JOBS.start()
    app.history_cmd("rerun:%s|1" % job["id"])
    nj = app.JOBS.list()[0]
    assert nj["id"] != job["id"] and nj["args"]["image_path"].endswith(".png") and nj["args"]["image_path"] != img
    assert app.JOBS.wait(nj["id"], 60)["status"] == "done"


def test_jobs_other_kinds():
    """多張、比較、精細重做、文字轉圖片→3D、作品庫的精細重做／列印分析都走背景工作，畫面畫得回來。"""
    app = _job_app("jkinds")
    front = _gimg("jk-front.png")
    left = _gimg("jk-left.png", (200, 100, 40))
    app.submit_multi(front, left, None, None, 0, 80, 25, 5.0, 256, 3, False, "draft", True, 0, False, 0, False)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert j["status"] == "done" and j["slot"] == "multi" and len(j["entries"]) == 1, j
    r = app.render_multi()
    assert r[0].endswith(".glb") and len(r[4]) == 2 and r[4][0][1] == "正面", r
    app.submit_compare(front, 5000, 80, 5, False, True, 0, False, 0, True)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert j["status"] == "done" and len(j["entries"]) == 3, j
    r = app.render_single()
    assert set(r[7]) == {"triposg", "hunyuan21", "trellis2"} and r[6]["visible"] and r[9] is None, r[6]
    # 一批 → 保留並精細重做：上面那一批照樣顯示
    app.submit_single(front, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 2,
                      True, 0, False, 0, True)
    jb = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    st = {"ids": jb["entries"]}
    app.submit_refine(jb["entries"][0], 80, st)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert j["status"] == "done" and j["kind"] == "refine", j
    r = app.render_single()
    assert r[10] == j["entries"][0] and r[9] == st and len(r[8]["value"]) == 2 and "精細模式重做" in r[2], r
    # 作品庫：精細重做 → 新的一筆排第一個並顯示；列印分析 → 顯示在那件作品下面
    app.submit_grefine(jb["entries"][1], 80)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    out = app.render_gallery("x", "all", False, 60, None, None)
    assert len(out) == 21 and out[5] == j["entries"][0] and out[-1] == j["id"], (out[5], j["entries"])
    assert out[1][out[0]["selected_index"]] == j["entries"][0], "反白的就是新的那一筆"
    again = app.render_gallery("x", "all", False, 60, 3, j["id"])
    assert again[19] == 3 and again[-1] == j["id"], "看過的不再跳"
    app.submit_analyse(out[5], 80)
    ja = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert ja["status"] == "done", ja
    # 假模式一秒內做好幾件，同一秒建的作品排序不固定：用 id 找位置，不要假設是第 0 個
    pos = app.gallery_list("all", False, 60)[1].index(ja["args"]["gid"])
    out = app.render_gallery("y", "all", False, 60, pos, j["id"])
    assert out[5] == ja["args"]["gid"] and "列印分析（80 mm）" in out[17], out[17]
    # 文字轉圖片 → 挑一張 → 3D
    app.submit_t2i("一隻戴安全帽的柴犬", "公仔／玩具", 2, 3, False, False, None)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert j["status"] == "done", j
    r = app.render_t2i()
    assert len(r) == 8 and len(r[0]) == 2 and r[1]["seeds"] == [3, 4], r[1]
    app.submit_t2i3d(r[1], 1, "auto", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", True, 0)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    assert j["status"] == "done" and j["slot"] == "t3d", j
    r = app.render_t3d()
    m = store.read_meta(os.path.join(app.OUT_DIR, j["entries"][0]))
    assert r[0].endswith(".glb") and m["text"]["t2i_seed"] == 4 and m["mode"] == "text", m["text"]
    h = app.history_html()
    for word in ("多張", "模型比較", "精細重做", "列印分析", "文字→圖片", "文字→3D"):
        assert word in h, word
    assert "生成紀錄" in app.history_label()


def test_jobs_idle_guard_and_notifications():
    """排隊／進行中的工作 = 忙（不會自動停機）；完成、失敗的 Telegram 每個工作只傳一次；取消不傳。"""
    import idle_guard as ig
    import notify
    import prefs
    app = _job_app("jguard", secs=0.3)
    fd = os.path.join(TMP, "jguard-tg")
    os.makedirs(fd)
    app.NOTE = notify.Notifier("", "", base_url="https://abc-7860.proxy.runpod.net", fake_dir=fd)
    prefs.save(app.PREFS_PATH, {"telegram": {"min_secs": 0}})
    clk = _Clock()
    app.GUARD = ig.IdleGuard(60, ig.FakeStopper(), clock=clk, busy_fn=app.guard_busy, log=lambda *a: None)
    try:
        app.JOBS.stop()
        img = _gimg("jguard.png")
        app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                          True, 0, False, 0, True)
        clk.t += 1000
        assert not app.GUARD.check() and app.GUARD.state == "armed", "排隊中也算忙"
        assert app.GUARD.status()["busy"]
        app.JOBS.start()
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
        assert j["status"] == "done" and not app.guard_busy()
        assert app.NOTE.drain(5)
        assert sorted(os.listdir(fd)) == ["001-sendPhoto.json"], os.listdir(fd)
        app.render_single()
        app.jobs_tick()
        app.history_html()
        assert app.NOTE.drain(5) and len(os.listdir(fd)) == 1, "重畫、輪詢不會再傳"
        app.AVAILABLE.remove("hunyuan21")
        try:
            app.submit_single(img, "hunyuan21", 0, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                              True, 0, False, 0, True)
            app.JOBS.wait(app.JOBS.list()[0]["id"], 30)
        finally:
            app.AVAILABLE.append("hunyuan21")
        assert app.NOTE.drain(5)
        names = sorted(os.listdir(fd))
        assert len(names) == 2 and names[1].startswith("002"), names
        with open(os.path.join(fd, names[1]), encoding="utf-8") as fh:
            assert json.load(fh)["text"].startswith("❌ 失敗")
        # 停機中：不能再排
        app.GUARD.state = "stopping"
        import gradio as gr
        try:
            app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 9, False, "draft", 1,
                              True, 0, False, 0, True)
            raise AssertionError("停機中要擋")
        except gr.Error as e:
            assert "停機" in e.message
    finally:
        app.GUARD = None
        app.NOTE = notify.Notifier("", "")


def test_jobs_tick_and_history_open():
    app = _job_app("jtick")
    out = app.jobs_tick()
    assert len(out) == 16 and out[1] == "" and out[-1]["label"].startswith("生成紀錄"), out
    assert "還沒有紀錄" in app.history_html()
    img = _gimg("jtick.png")
    app.submit_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                      True, 0, False, 0, True)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 60)
    out = app.jobs_tick()
    assert out[1] == "%s:%d" % (j["id"], j["rev"]) and "上一次" in out[7] and not out[11]["visible"]
    h1 = app._hist_sig()
    assert h1 == app._hist_sig()
    r = app.history_open(j["entries"][0] + "|123", "trellis2", True, 60)
    assert len(r) == 25 and r[1] == "all" and r[2] is False, r[:4]
    assert r[4]["selected_index"] == 0 and r[9] == j["entries"][0] and r[-1]["value"] == 80, r[9]


def test_gallery_zip():
    import zipfile
    app = _fake_app("zip")
    img = _gimg("zip.png")
    list(app.generate_single(img, "triposg", 5000, 80, 25, 7.0, 256, "512", True, 1, False, "draft", 1,
                             True, 0, False, 0, True, progress=_noprog))
    gid = store.list_entries(app.OUT_DIR)[0]["id"]
    app.gallery_restl(gid, 120)
    app.gallery_split(gid, 80, "z", 50, True)
    store.update_meta(app.OUT_DIR, gid, title="我的 鴨子/1")
    up = app.gallery_zip(gid)
    assert up["visible"] and up["value"].endswith(".zip") and "鴨子" in os.path.basename(up["value"]), up
    with zipfile.ZipFile(up["value"]) as z:
        names = sorted(n.split("/", 1)[1] for n in z.namelist())
        assert all(n.startswith(gid + "/") for n in z.namelist())
    for want in ("input.png", "cutout.png", gid + ".glb", gid + "-80mm.stl", gid + "-120mm.stl",
                 gid + "-80mm-A.stl", gid + "-80mm-B.stl", "meta.json"):
        assert want in names, (want, names)
    assert not any(n.startswith(".") or n == "preview.glb" for n in names), names
    import gradio as gr
    try:
        app.gallery_zip(None)
        raise AssertionError("沒選要說")
    except gr.Error:
        pass


# ───────────────────────── 第五輪：面數、預覽 ─────────────────────────

def test_face_budget():
    """§5.1：列印用面數跟手機預覽分開；舊的 ui.faces（5 萬）不用；按生成時存 print_faces。"""
    app = _fake_app("r5budget")
    fb = app.face_budget
    assert fb("draft", 400000) == 100000 and fb("draft", 50000) == 50000 and fb("draft", 0) == 100000
    assert fb("fine", 400000) == 400000 and fb("fine", 0) == 0 and fb("fine", 2000000) == app.FACE_MAX
    assert fb("finer", 400000) == 800000 and fb("finer", 700000) == 1000000 and fb("ultra", 300000) == 600000
    assert fb("finer", 0) == 0
    with open(app.PREFS_PATH, "w", encoding="utf-8") as fh:
        json.dump({"ui": {"faces": 50000, "count": 2}}, fh)
    app._PREFS_CACHE.update(mtime=None, data=None)
    ui = app.P()["ui"]
    assert app.ui_faces(ui) == 400000 and ui["count"] == 2, ui
    assert app.ui_values(ui)[5] == 400000
    app.remember_ui("triposg", "fine", 1, 80, 600000, 0, True, False)
    with open(app.PREFS_PATH, encoding="utf-8") as fh:
        raw = json.load(fh)
    assert raw["ui"]["print_faces"] == 600000 and raw["ui"]["faces"] == 50000, "舊的 faces 不再寫"
    p = app.model_params("triposg", 25, 7.0, 384, "512", True, 400000, 1, "draft")
    assert p["faces"] == 100000 and p["faces_ui"] == 400000, p
    p = app.fine_params("hunyuan21", 1, 400000)
    assert p["faces"] == 400000 and p["preset"] == "fine"


def test_preview_and_master():
    """§5.1：30 萬面的網格 → 主網格保留面數、preview.glb ≤ 10 萬、縮圖有做；說明有「手機預覽」。"""
    import trimesh
    app = _fake_app("r5preview")
    big = trimesh.creation.icosphere(subdivisions=7, radius=0.8)          # 327,680 面
    big.apply_scale([1.0, 1.3, 0.8])
    for preset in ("fine",):
        d, meta = app.new_entry("single", "hunyuan21")
        meta["params"] = {"seed": 1, "preset": preset, "faces": 0}
        meta["files"]["thumb"] = "thumb.jpg"
        Image.new("RGBA", (64, 64), (200, 50, 50, 255)).save(os.path.join(d, "cutout.png"))
        app.write_outputs(d, meta, big.copy(), {"longest": 80, "repair": False, "score": False}, 1.0,
                          {"faces_raw": len(big.faces)})
        m = store.read_meta(d)
        assert m["result"]["faces"] == len(big.faces), m["result"]
        pv = trimesh.load(os.path.join(d, m["files"]["preview"]), force="mesh")
        assert len(pv.faces) <= app.PREVIEW_FACES and m["result"]["faces_preview"] == len(pv.faces)
        assert m["thumb_kind"] == "render" and os.path.exists(os.path.join(d, "thumb.jpg"))
        assert app.entry_view(d, m).endswith("preview.glb")
        md = app.result_md(m)
        assert "手機預覽 %s" % format(len(pv.faces), ",") in md and "327,680" in md, md
        assert m["files"]["detail"] == "detail.jpg", m["files"]
        im = Image.open(os.path.join(d, "detail.jpg"))
        assert im.size == (1536, 768), im.size
    d, meta = app.new_entry("single", "hunyuan21")
    meta["params"] = {"seed": 1, "preset": "draft", "faces": 0}
    small = trimesh.creation.icosphere(subdivisions=3)
    app.write_outputs(d, meta, small, {"longest": 80, "repair": False, "score": False}, 1.0, {})
    m = store.read_meta(d)
    assert "detail" not in m["files"] and not m["result"].get("faces_preview"), m["files"]
    pv = trimesh.load(os.path.join(d, m["files"]["preview"]), force="mesh", process=False)      # 小的也有一份帶法線的
    assert len(pv.faces) == m["result"]["faces"]
    with open(os.path.join(d, m["files"]["preview"]), "rb") as fh:
        assert b'"NORMAL"' in fh.read(4000)


def test_detail_sheet_and_strip():
    """§5.5：細節圖左右兩半（右半是上面放大）、不同的視角；比較圖把幾張的右半邊排成一排；zoom=None 跟以前一樣。"""
    import render
    import trimesh
    m = _figure()
    a = render.render_view(m, 0, 10, 128)
    b = render.render_view(m, 0, 10, 128, zoom=None)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    z = render.render_view(m, 0, 10, 128, zoom=(0.5, 0.3, 2.2))
    assert not np.array_equal(np.asarray(a), np.asarray(z))
    p1 = os.path.join(TMP, "r5det1.jpg")
    assert render.detail_sheet(m, p1, {"az": 0, "el": 10}, size=256) == "r5det1.jpg"
    im = np.asarray(Image.open(p1).convert("L")).astype(float)
    assert im.shape == (256, 512)
    left, right = im[:, :256], im[:, 256:]
    bg = render.BG[0]
    assert (right < bg - 20).mean() > (left < bg - 20).mean(), "右半邊是放大的：模型佔的比例比較大"
    p2 = os.path.join(TMP, "r5det2.jpg")
    render.detail_sheet(trimesh.creation.icosphere(subdivisions=3), p2, None, size=256)
    out = render.compare_strip([p1, p2, os.path.join(TMP, "沒有這個.jpg")], os.path.join(TMP, "r5strip.jpg"), size=128)
    s = Image.open(out)
    assert s.size == (128 * 2 + 4, 128), s.size
    assert render.compare_strip([], os.path.join(TMP, "r5strip2.jpg")) is None


def test_simplify_flags():
    """§5.1：保護拓樸的簡化：封閉的網格簡化後還是封閉，外框差不到 1%。"""
    import trimesh
    app = _fake_app("r5simp")
    m = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
    m.apply_scale([1.0, 1.6, 0.7])
    s = app.simplify(m, 8000)
    assert len(s.faces) <= 8200 and s.is_watertight, (len(s.faces), s.is_watertight)
    assert np.allclose(s.extents, m.extents, rtol=0.01), (s.extents, m.extents)


# ───────────────────────── 第五輪：取樣一次、解碼幾次 ─────────────────────────

def _hy21_entry(app, name, seed=44, preset="fine"):
    """假模式的 Hunyuan3D-2.1 一筆（單張、精細），回傳 (資料夾, meta)。"""
    img = _gimg(name + ".png")
    rgba, _ck, pinfo = app.prep_single(img, False, 0, True)
    d, meta = app.new_entry("single", "hunyuan21")
    meta["prep"] = pinfo
    app.store_input(img, d, rgba)
    p = app.fine_params("hunyuan21", seed, 400000) if preset == "fine" else app.auto_params("hunyuan21", preset,
                                                                                          400000, seed)
    app.generate_one("hunyuan21", d, meta, rgba, p, app.print_opts(80, True, 0), None)
    return d, store.read_meta(d)


def test_latent_roundtrip():
    """§5.2：Hunyuan3D-2.1 存 latent.npy＋meta.latent；「再細一級」= 同一組的新一筆、面數比較多、差距 > 0；
    IMG3D_FAKE_FINER_SAME=1 → 說「幾乎一樣」。"""
    import hy21
    app = _fake_app("r5latent")
    d, m = _hy21_entry(app, "r5lat")
    assert m["files"]["latent"] == "latent.npy" and os.path.exists(os.path.join(d, "latent.npy"))
    assert m["latent"]["shape"] == [4096, 64] and m["latent"]["seed"] == 44 and m["latent"]["frame"] == "square435"
    assert m["prep"]["frame"]["mode"] == "square435" and m["params"]["decoder"] == hy21.FINE_DECODER
    assert "sample" in m["metrics"]["stages_s"] and "decode" in m["metrics"]["stages_s"], m["metrics"]
    st = m["metrics"]["stages_s"]
    assert abs(st["generate"] - st["sample"] - st["decode"]) < 0.02
    assert app.can_redecode(m)
    view, files, info, nid = app.redecode_entry(m["id"], "finer", None, None)
    n = store.read_meta(store.entry_dir(app.OUT_DIR, nid))
    assert n["group"] == m["id"] and n["refined_from"] == m["id"] and n["params"]["preset"] == "finer"
    assert n["params"]["octree"] == 768 and n["params"]["decoder"] == "hier" and n["params"]["faces"] == 800000
    assert n["result"]["faces"] > m["result"]["faces"], (n["result"]["faces"], m["result"]["faces"])
    assert n["redecode"]["delta"]["p95_mm"] > 0 and n["redecode"]["better"], n["redecode"]
    assert os.path.exists(os.path.join(store.entry_dir(app.OUT_DIR, nid), "latent.npy")) and n["files"]["latent"]
    assert "再細一級" in info and "最多差" in info, info
    assert not app.can_redecode(n), "更細的那一筆不再顯示「再細一級」"
    old = _env(IMG3D_FAKE_FINER_SAME="1")
    try:
        _v, _f, info2, nid2 = app.redecode_entry(m["id"], "finer", None, None)
    finally:
        _restore(old)
    assert "幾乎一樣" in info2, info2
    n2 = store.read_meta(store.entry_dir(app.OUT_DIR, nid2))
    assert n2["redecode"]["delta"]["p95_mm"] < 0.05 and not n2["redecode"]["better"]
    # 草稿（flash 384）有 latent 但不能直接「再細一級」；TripoSG 不行
    _dd, dm = _hy21_entry(app, "r5lat2", 45, "draft")
    assert dm["params"]["decoder"] == "flash" and dm["files"].get("latent") and not app.can_redecode(dm)
    import gradio as gr
    try:
        app.redecode_entry(dm["id"])
        raise AssertionError("草稿要說先做精細")
    except gr.Error as e:
        assert "精細" in str(e.message)
    # 背景工作：單張分頁的「再細一級」
    app2 = _job_app("r5latjob")
    d3, m3 = _hy21_entry(app2, "r5lat3")
    app2.submit_redecode(m3["id"], 80)
    j = app2.JOBS.wait(app2.JOBS.list()[0]["id"], 60)
    assert j["kind"] == "redecode" and j["status"] == "done" and len(j["entries"]) == 1, j
    r = app2.render_single()
    assert r[10] == j["entries"][0] and "再細一級" in r[2], r[2]
    det, fin = app2.entry_extras(m3["id"])[:2]
    assert fin["visible"] and not app2.entry_extras(j["entries"][0])[1]["visible"]


def test_decode_guards():
    """§5.2：碰到不是有限數頂點的面剛好刪掉那些；load_latent 擋形狀不對的；呼叫點都有合約標記。"""
    import trimesh
    import hy21
    m = trimesh.creation.icosphere(subdivisions=2)
    v = np.asarray(m.vertices).copy()
    v[[0, 5]] = np.nan
    bad = trimesh.Trimesh(v, m.faces, process=False)
    touching = int(np.isin(np.asarray(m.faces), [0, 5]).any(axis=1).sum())
    out, n = hy21.drop_nonfinite(bad)
    assert n == touching and len(out.faces) == len(m.faces) - touching and np.isfinite(out.vertices).all()
    same, n0 = hy21.drop_nonfinite(m.copy())
    assert n0 == 0 and len(same.faces) == len(m.faces)
    d = os.path.join(TMP, "r5lat-guard")
    os.makedirs(d, exist_ok=True)
    assert hy21.load_latent(d) is None
    meta = hy21.save_latent(d, hy21.fake_latent(3), {"seed": 3})
    assert meta["shape"] == [4096, 64] and meta["seed"] == 3
    assert hy21.load_latent(d).shape == (4096, 64)
    np.save(os.path.join(d, "latent.npy"), np.zeros((2048, 64), np.float16))
    try:
        hy21.load_latent(d)
        raise AssertionError("形狀不對要擋")
    except ValueError:
        pass
    a, b = hy21.fake_decode(None, 512, 7), hy21.fake_decode(None, 512, 7)
    assert np.allclose(a.vertices, b.vertices) and len(hy21.fake_decode(None, 768, 7).faces) > len(a.faces)
    with open(os.path.join(POD, "hy21.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert src.count("合約：upstream_contract.py") >= 3


# ───────────────────────── 第五輪：前處理（裁好、去掉細長的支架） ─────────────────────────

def test_frame_square():
    """§5.3：主體長邊 435 ± 1、在 512 畫布正中間、邊緣有抗鋸齒；照上游 recenter 的算法縮放倍數離 1 不到 0.5 %。"""
    import preprocess as prep
    im = Image.new("RGBA", (1800, 1200), (0, 0, 0, 0))
    from PIL import ImageDraw
    ImageDraw.Draw(im).ellipse((300, 100, 1500, 1100), fill=(200, 40, 40, 255))
    out, info = prep.frame_square(im)
    a = np.asarray(out)[..., 3]
    assert out.size == (512, 512) and info["mode"] == "square435", info
    ys, xs = np.nonzero(a > 0)
    long_side = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    assert abs(long_side - 435) <= 1, long_side
    assert abs((xs.min() + xs.max()) / 2 - 255.5) <= 1.5 and abs((ys.min() + ys.max()) / 2 - 255.5) <= 1.5
    assert ((a > 0) & (a < 255)).sum() > 100, "邊緣要有半透明（抗鋸齒）"
    import cv2
    inner = cv2.erode((a == 255).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rgb = np.asarray(out)[..., :3][inner]
    assert np.abs(rgb.astype(int) - [200, 40, 40]).max() <= 2, "顏色不能被透明度弄暗"
    # 上游 ImageProcessorV2.recenter：scale = int(size·(1 - 0.15)) / max(h, w)，h = max - min（不加 1）
    h, w = ys.max() - ys.min(), xs.max() - xs.min()
    scale = int(512 * (1 - 0.15)) / float(max(h, w))
    assert abs(scale - 1) < 0.005, scale


def _thin_mask():
    """合成的「公仔＋燈架」遮罩：身體、底座、從底座立起來的燈架（桿子＋橫桿＋燈）、四根短手指、貼著身體的鍊子。"""
    import cv2
    m = np.zeros((600, 600), np.uint8)
    cv2.ellipse(m, (300, 300), (90, 150), 0, 0, 360, 255, -1)          # 身體
    cv2.rectangle(m, (180, 440), (440, 480), 255, -1)                 # 底座
    cv2.rectangle(m, (430, 80), (436, 440), 255, -1)                  # 燈架的桿子（站在底座上）
    cv2.rectangle(m, (380, 78), (436, 84), 255, -1)                   # 橫桿
    cv2.circle(m, (380, 96), 15, 255, -1)                             # 燈
    for y in (250, 268, 286, 304):                                    # 手指（從身體左邊伸出來）
        cv2.rectangle(m, (192, y), (215, y + 8), 255, -1)
    cv2.ellipse(m, (300, 300), (93, 153), 0, -50, 50, 255, 4)         # 鍊子（貼著身體右邊）
    parts = {"pole": (slice(90, 420), slice(428, 439)), "lamp": (slice(82, 112), slice(366, 396)),
             "fingers": (slice(250, 312), slice(192, 205)), "base": (slice(442, 479), slice(182, 425)),
             "chain": [(300 + int(94 * np.cos(t)), 300 + int(154 * np.sin(t))) for t in np.radians([-40, 0, 40])]}
    return m, parts


def test_drop_thin():
    """§5.3：強度 2（和 1）把燈架整個去掉、手指／鍊子／底座留著，外框長邊短 ≥ 15 %；強度 0 不動；
    「細長的東西」提醒只在去掉之前出現。"""
    import preprocess as prep
    m, parts = _thin_mask()
    for strength in (2, 1):
        out, info = prep.drop_thin(m, strength)
        o = out > 127
        assert info["dropped"] >= 1 and info["bbox_gain"] >= 0.15, (strength, info)
        assert not o[parts["pole"]].any() and not o[parts["lamp"]].any(), "燈架要整個去掉（不留殘根）"
        fk = o[parts["fingers"]][m[parts["fingers"]] > 127]
        assert fk.mean() > 0.97, ("手指要留著", strength, fk.mean())
        assert o[parts["base"]].mean() > 0.99, ("底座不能被切", strength, o[parts["base"]].mean())
        for x, y in parts["chain"]:
            assert o[y, x], ("鍊子要留著", strength, x, y)
    same, info0 = prep.drop_thin(m, 0)
    assert (same == m).all() and info0["dropped"] == 0
    plain = np.zeros_like(m)
    import cv2
    cv2.ellipse(plain, (300, 300), (90, 150), 0, 0, 360, 255, -1)
    assert prep.drop_thin(plain, 2)[1]["dropped"] == 0 and prep.thin_reach(plain) == 0.0
    assert prep.thin_reach(m) >= 0.15
    # 檢查：去背之前提醒；打開「去掉細長的支架」之後不提醒
    rgb = Image.new("RGB", (600, 600), (255, 255, 255))
    prep.set_checks(None)
    codes = [c["code"] for c in prep.checks(rgb, m)]
    assert "thin" in codes, codes
    r = {"rgb": rgb, "mask": m, "model": "測試", "src_size": [600, 600]}
    _rgba, ck, info = prep.apply(r, False, 0, 2)
    assert "thin" not in [c["code"] for c in ck] and info["drop_thin"]["dropped"] >= 1, info
    assert info["measures"]["thin_reach"] < 0.05
    app = _fake_app("r5thin")
    assert "去掉細長的支架（強" in app.prep_line(info), app.prep_line(info)
    assert app.CHECK_ZH["thin"] == "細長的東西"
    # 單張分頁：上傳後改強度 → 去背預覽跟著變、提醒消失
    p = os.path.join(TMP, "r5thin.png")
    im = Image.new("RGB", (600, 600), (255, 255, 255))
    arr = np.asarray(im).copy()
    arr[m > 127] = (60, 60, 160)
    Image.fromarray(arr).save(p)
    _c, adv0 = app.prep_preview(p, False, 0, False, 0)
    _c, adv2 = app.prep_preview(p, False, 0, False, 2)
    assert "細長的東西伸得很遠" in adv0 and "細長的東西伸得很遠" not in adv2, (adv0, adv2)


# ───────────────────────── 第五輪：自動評分 ─────────────────────────

def _figure(stand=True, wide=1.0):
    """合成的「公仔＋燈架」網格：身體、頭、一隻手、底座、細的桿子和橫桿（在身體左邊）。"""
    import trimesh
    tf = trimesh.transformations
    parts = []
    body = trimesh.creation.capsule(height=0.7, radius=0.16, count=[24, 24])
    body.apply_transform(tf.rotation_matrix(np.pi / 2, [1, 0, 0]))
    parts.append(body)
    head = trimesh.creation.icosphere(subdivisions=3, radius=0.17)
    head.apply_translation([0, 0.62, 0.02])
    parts.append(head)
    arm = trimesh.creation.capsule(height=0.45, radius=0.05)
    arm.apply_transform(tf.rotation_matrix(np.pi / 2 + 0.6, [0, 0, 1]))
    arm.apply_translation([0.25, 0.2, 0.05])
    parts.append(arm)
    base = trimesh.creation.cylinder(radius=0.4, height=0.08, sections=48)
    base.apply_transform(tf.rotation_matrix(np.pi / 2, [1, 0, 0]))
    base.apply_translation([0, -0.55, 0])
    parts.append(base)
    if stand:
        pole = trimesh.creation.cylinder(radius=0.012, height=1.5, sections=12)
        pole.apply_transform(tf.rotation_matrix(np.pi / 2, [1, 0, 0]))
        pole.apply_translation([-0.6, 0.15, 0])
        parts.append(pole)
        boom = trimesh.creation.cylinder(radius=0.012, height=0.6, sections=12)
        boom.apply_transform(tf.rotation_matrix(np.pi / 2, [0, 1, 0]))
        boom.apply_translation([-0.3, 0.9, 0])
        parts.append(boom)
    m = trimesh.util.concatenate(parts)
    if wide != 1.0:
        m.apply_scale([wide, 1.0, 1.0])
    return m


def _photo(mesh, az=0, el=0, size=600, color=(90, 60, 50)):
    """模型的輪廓當成「去背照片」（RGBA，主體是一個顏色）。"""
    import score
    m = score.silhouette(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces), az, el, size=size)
    a = np.zeros((size, size, 4), np.uint8)
    a[..., :3] = color
    a[..., 3] = m * 255
    return Image.fromarray(a)


def test_score_identity():
    """§8.2-8：同一個網格 → 輪廓 ≥ 97、細的地方 ≥ 0.9；細分過的同一個形狀差不到 1 分。"""
    import score
    fig = _figure()
    ph = _photo(fig, 0, 10)
    a = score.score_mesh(fig, ph, "hunyuan21", 80)
    assert not a.get("error") and a["sil"] >= 97 and a["thin_keep"] >= 0.9, a
    assert a["view"]["az"] in (0, 15, 345) and not a["view"]["searched"], a["view"]
    b = score.score_mesh(fig.subdivide(), ph, "hunyuan21", 80)
    assert abs(a["total"] - b["total"]) <= 1.0, (a["total"], b["total"])
    assert set(a) >= {"v", "total", "sil", "missing", "extra", "thin_keep", "detail", "pen", "pen_why", "view", "facts",
                      "weights", "secs"}
    json.dumps(a)


def test_score_missing_prop():
    """§8.2-9：燈架沒做出來 → 細的地方 < 0.5、缺的 > 4 %、總分低超過「差不多」的門檻。"""
    import score
    ph = _photo(_figure(), 0, 0)
    full = score.score_mesh(_figure(), ph, "hunyuan21", 80)
    bare = score.score_mesh(_figure(stand=False), ph, "hunyuan21", 80)
    assert bare["thin_keep"] < 0.5 and bare["missing"] > 0.04, bare
    assert full["total"] - bare["total"] > score.DEFAULTS["tie"], (full["total"], bare["total"])
    assert score.better(full, bare) == 1 and score.better(bare, full) == -1


def test_score_shape_error():
    """§8.2-10：寬了 12 % → 輪廓至少低 5 分。"""
    import score
    ph = _photo(_figure(), 0, 0)
    a = score.score_mesh(_figure(), ph, "hunyuan21", 80)
    b = score.score_mesh(_figure(wide=1.12), ph, "hunyuan21", 80)
    assert a["sil"] - b["sil"] >= 5, (a["sil"], b["sil"])


def test_view_search():
    """§8.2-11：照片從方位角 15°、仰角 10° 拍 → 照方向找就找到（差一格以內）；不知道方向（None）→ 360° 找，
    落在正確角度或差 180°（輪廓分不出前後）以內 15°；躺著的網格（IoU < 0.55）也會改成 360° 找。"""
    import score
    import trimesh
    fig = _figure()
    v, f = np.asarray(fig.vertices, dtype=np.float64), np.asarray(fig.faces)
    fr = score.photo_frame(_photo(fig, 15, 10))
    r = score.view_search(fr["P"], v, f, 0.0)
    assert r["az"] in (0, 15, 30) and abs(r["el"] - 10) <= 10 and not r["searched"] and r["iou"] > 0.9, r
    fr2 = score.photo_frame(_photo(fig, 120, 10))
    r2 = score.view_search(fr2["P"], v, f, None)
    d = min(abs((r2["az"] - 120 + 180) % 360 - 180), abs((r2["az"] - 300 + 180) % 360 - 180))
    assert r2["searched"] and d <= 15 and r2["iou"] >= 0.90, r2
    lying = fig.copy()
    lying.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    r3 = score.view_search(score.photo_frame(_photo(fig, 0, 0))["P"], np.asarray(lying.vertices, dtype=np.float64),
                           np.asarray(lying.faces), 0.0)
    assert r3["searched"], r3
    assert score.prior_for("trellis2") is None and score.prior_for("hunyuan21") == 0.0
    assert score.prior_for("hunyuan21", {"view": {"hunyuan21": 180}}) == 180.0


def test_penalties_and_total():
    """§8.2-12：每一項扣分單獨看；沒有的那一項權重加到輪廓；rescore 跟重新算的一樣。"""
    import score
    base = {"watertight": True, "shells": 1, "thin_below": 0.0, "depth_ratio": 0.5}
    assert score.penalties(base) == (0.0, [])
    assert score.penalties(dict(base, watertight=False)) == (3.0, ["open"])
    assert score.penalties(dict(base, shells=3)) == (4.0, ["shells:3"])
    assert score.penalties(dict(base, shells=9))[0] == 6.0
    assert score.penalties(dict(base, thin_below=0.2)) == (2.0, ["thin:0.20"])
    assert score.penalties(dict(base, thin_below=0.9))[0] == 6.0
    assert score.penalties(dict(base, depth_ratio=0.05)) == (10.0, ["flat:0.05"])
    assert score.penalties({"watertight": False, "shells": 9, "thin_below": 1.0, "depth_ratio": 0.0})[0] == 25.0
    cfg = score.config()
    assert score.total({"sil": 90, "thin_keep": 0.5, "detail": None, "pen": 2}, cfg) == round(0.85 * 90 + 7.5 - 2, 1)
    assert score.total({"sil": 90, "thin_keep": None, "detail": None, "pen": 0}, cfg) == 90.0
    s = {"total": 0, "sil": 80.0, "thin_keep": 0.6, "detail": 40.0, "pen": 1.0}
    cfg2 = score.config({"w_sil": 0.7, "w_thin": 0.1, "w_detail": 0.2, "junk": 3, "tie": "x"})
    assert cfg2["tie"] == 1.5 and "junk" not in cfg2
    assert score.rescore(s, cfg2)["total"] == score.total(s, cfg2) == round(0.7 * 80 + 6 + 8 - 1, 1)
    assert score.better({"total": 80}, {"total": 79}) == 0 and score.better({"total": 82}, {"total": 80}) == 1
    assert score.better({"error": "x"}, {"total": 1}) == -1
    assert "分成 2 塊" in score.line({"total": 83, "sil": 91, "thin_keep": 0.74, "pen": 2, "pen_why": ["shells:2"]})


def test_geom_delta():
    """§8.2-13：一樣的網格 → p95 < 0.01 mm；半徑大 1 %、最長邊 100 mm → p95 ≈ 0.5 mm。"""
    import score
    import trimesh
    a = trimesh.creation.icosphere(subdivisions=5)
    assert score.geom_delta(a, a.copy(), 100)["p95_mm"] < 0.01
    b = a.copy()
    b.apply_scale(1.01)
    p95 = score.geom_delta(a, b, 100)["p95_mm"]
    assert 0.35 <= p95 <= 0.65, p95


def test_score_in_outputs():
    """§5.4（4b）：單張生成存 meta.score；一次 4 個的表格和縮圖說明有分數、只有一個 ★；
    分數一樣（差不多）時說「差不多」；比較表有評分欄；說明有固定的那句。"""
    import hy21
    app = _fake_app("r5score")
    # 照片 = 種子 44 的假形狀（Hunyuan3D-2.1 精細）的輪廓 → 種子 44 一定最高
    ph = _photo(hy21.fake_decode(None, 512, 44), 0, 10, color=(40, 40, 40))
    p = os.path.join(TMP, "r5score.png")
    bg = Image.new("RGBA", ph.size, (255, 255, 255, 255))
    bg.alpha_composite(ph)
    bg.convert("RGB").save(p)
    outs = list(app.generate_single(p, "hunyuan21", 400000, 80, 50, 5.0, 512, "1024_cascade", True, 42, False,
                                    "fine", 4, True, 0, False, 0, False, 0, progress=_noprog))
    last = outs[-1]
    md = last[2]
    assert "| 種子 | 結果 | 評分 |" in md and "自動評分最高：種子 44" in md, md
    caps = [c for _p, c in last[8]["value"]]
    assert sum(1 for c in caps if "★" in c) == 1 and any(c.startswith("種子 44") and "★" in c for c in caps), caps
    assert all("分" in c for c in caps), caps
    ids = last[9]["ids"]
    m = store.read_meta(store.entry_dir(app.OUT_DIR, ids[0]))
    assert m["score"]["total"] > 0 and abs((m["score"]["view"]["az"] + 180) % 360 - 180) <= 19, m["score"]
    assert "自動評分：" in app.result_md(m) and "看不出臉細不細" in app.result_md(m)
    assert "分" in app.caption(m)
    # 草稿的假形狀每個種子都一樣 → 差不多
    outs = list(app.generate_single(p, "hunyuan21", 400000, 80, 30, 5.0, 384, "1024_cascade", True, 1, False,
                                    "draft", 2, True, 0, False, 0, False, 0, progress=_noprog))
    assert "差不多" in outs[-1][2], outs[-1][2]
    assert sum(1 for _p, c in outs[-1][8]["value"] if "★" in c) == 1
    # 比較：評分欄
    outs = list(app.compare_single(p, 400000, 80, 42, False, True, 0, False, 0, False, 0, progress=_noprog))
    assert "| 模型 | 結果 | 評分 |" in outs[-1][2], outs[-1][2]
    # 可以關掉（selftest、假作品庫）
    d, meta = app.new_entry("single", "triposg")
    meta["params"] = {"seed": 1, "preset": "fine"}
    Image.open(p).convert("RGBA").save(os.path.join(d, "cutout.png"))
    import trimesh
    app.write_outputs(d, meta, trimesh.creation.icosphere(), {"longest": 80, "score": False}, 1.0, {})
    assert "score" not in store.read_meta(d)


def test_score_agreement():
    """§5.4：每組 ≥ 2 件有分數、你保留（或評分最高）剛好一件 → 那件的分數在最高分的 tie 以內就算一致。"""
    def e(group, total, picked=False, rating=None):
        m = {"group": group, "score": {"total": total}}
        if picked:
            m["picked"] = True
        if rating:
            m["rating"] = rating
        return m
    ents = [e("a", 80, picked=True), e("a", 70),                 # 一致
            e("b", 60, picked=True), e("b", 75),                 # 不一致
            e("c", 74, rating=5), e("c", 75, rating=3),          # 一致（差 1，在 tie 以內）
            e("d", 90, picked=True), e("d", 80, picked=True),    # 保留了兩件：不算
            e("e", 50, picked=True),                             # 只有一件：不算
            {"group": "f", "picked": True}, e("f", 70)]          # 一件沒分數：不算
    assert store.score_agreement(ents) == (2, 3), store.score_agreement(ents)
    assert store.score_agreement([]) == (0, 0)


# ───────────────────────── 第五輪：自動優化（直接跑 autoopt 的產生器） ─────────────────────────

def _auto_app(name, secs=0.02, refiner=False):
    """自動優化的測試用 app。refiner：有沒有裝二次精修（第二階段）；第一階段的測試都是沒裝的情況。"""
    app = _fake_app(name)
    app.FAKE_SECS = secs
    app.set_refiner(refiner)
    import autoopt
    import score
    if not hasattr(autoopt, "_shipped_standard"):
        # 出貨的設定（實驗 E1，2026-11-30 實機）：768 那一級近看沒有差別，不放在「標準」，只在「徹底」
        autoopt._shipped_standard = list(autoopt.MODES["standard"]["rungs"])
        assert autoopt._shipped_standard == ["fine"], autoopt._shipped_standard
        assert autoopt.MODES["thorough"]["rungs"][:2] == ["fine", "finer"]
        assert score.DEFAULTS["same_mm"] == 0.10
    # 這裡的測試要走完「精細 → 更細」的判斷，所以把標準模式暫時改回有「更細」
    autoopt.MODES["standard"]["rungs"] = ["fine", "finer"]
    return app


def _auto_photo(name, seed=44):
    """「照片」= 種子 seed 的假形狀（草稿）從正面、仰角 10° 看的輪廓：那個種子一定是對的。"""
    import hy21
    ph = _photo(hy21.fake_decode(None, 256, seed), 0, 10, color=(40, 40, 40))
    bg = Image.new("RGBA", ph.size, (255, 255, 255, 255))
    bg.alpha_composite(ph)
    p = os.path.join(TMP, name + ".png")
    bg.convert("RGB").save(p)
    return p


def _ui(**kw):
    u = {"longest": 80, "faces_ui": 400000, "repair": True, "flat": 0, "keep_largest": False, "grow": 0,
         "upscale": False, "thin": 0, "seed": 42}
    u.update(kw)
    return u


class _TCtx(object):
    """測試用的 Ctx：stop_after = 做完幾個候選之後說「按了停止」。"""

    def __init__(self, run_id=None, stop_after=None):
        self.run_id, self.stop_after, self.prog, self.entries = run_id, stop_after, [], []

    def progress(self, frac, text):
        self.prog.append((frac, text))

    def cancelled(self):
        if self.stop_after is None:
            return False
        import autoopt
        r = autoopt.load(self.run_id)
        return sum(1 for c in r["cands"] if c.get("status") in ("done", "failed")) >= self.stop_after

    def add_entry(self, gid):
        self.entries.append(gid)


def _auto_run(app, mode, photo, ctx=None, **ui):
    import autoopt
    run = autoopt.create(photo, mode, _ui(**ui))
    ctx = ctx or _TCtx()
    ctx.run_id = run["id"]
    pays = list(autoopt.run(run["id"], ctx))
    return autoopt.load(run["id"]), pays, ctx


def test_auto_picks_best():
    """§8.2-16：快速模式：照著做的那個種子（44）贏；run.json 完整；作品庫只多一筆（精細，auto.best），候選不是作品。"""
    import autoopt
    app = _auto_app("r5auto1")
    r, pays, ctx = _auto_run(app, "quick", _auto_photo("r5a1"))
    assert r["state"] == "done" and r["stop"] == "max_rounds" and "這個模式的上限" in r["stop_text"], r["stop_text"]
    assert len(r["cands"]) == 4 and all(c["status"] == "done" for c in r["cands"]), r["cands"]
    assert r["pick"]["k"] == 2 and _seed_of(r, r["pick"]["k"]) == 44 and r["pick"]["by"] == "score", r["pick"]
    assert not r["pick"]["tie"] and r["pick"]["margin"] > 1.5, r["pick"]
    assert [x["rung"] for x in r["rungs"]] == ["fine"] and r["rungs"][0]["verdict"] == "base"
    for key in ("sample", "draft", "print", "prep", "rounds", "secs_total", "group", "best_gid"):
        assert r.get(key) is not None, key
    ents = store.list_entries(app.OUT_DIR)
    assert len(ents) == 1 and ents[0]["id"] == r["best_gid"] == ctx.entries[0], [e["id"] for e in ents]
    m = ents[0]
    assert m["auto"]["best"] and m["auto"]["rung"] == "fine" and m["auto"]["seed"] == 44 and not m["candidate"]
    assert m["auto"]["tried"] == 4 and m["files"]["latent"] and m["params"]["preset"] == "fine"
    assert m["params"]["faces"] == 400000 and m["group"] == m["id"] and m["score"]["total"] > 0
    assert "自動★" in app.caption(m) and "自動優化：試了 4 個" in app.detail_md(m)
    d = autoopt.run_dir(r["id"])
    for f in ("run.json", "input.png", "cutout.png", "model-input.png", "cutout-preview.jpg"):
        assert os.path.exists(os.path.join(d, f)), f
    for c in r["cands"]:
        for f in ("latent.npy", "draft.glb", "thumb.jpg"):
            assert os.path.exists(os.path.join(d, "c%02d" % c["k"], f)), (c["k"], f)
    assert not os.path.basename(d) in [e["id"] for e in ents] and "_auto" not in [e["id"] for e in ents]
    assert pays[-1]["state"] == "done" and pays[-1]["best"]["gid"] == r["best_gid"]
    assert sum(1 for c in pays[-1]["cands"] if c["star"]) == 1 and "**完成**" in pays[-1]["md"]
    assert len(pays) >= 6 and ctx.prog, "每個候選之後都要 yield"
    assert "試 4 個種子" in autoopt.plan("quick", app.OUT_DIR)["text"]


def _seed_of(r, k):
    return [c for c in r["cands"] if c["k"] == k][0]["seed"]


def test_auto_stops_no_gain():
    """§8.2-17：標準模式：第 2 輪贏不了第 1 輪 → no_gain，8 個候選，中文的停止原因。"""
    app = _auto_app("r5auto2")
    r, pays, _ = _auto_run(app, "standard", _auto_photo("r5a2"))
    assert r["stop"] == "no_gain" and len(r["cands"]) == 8, (r["stop"], len(r["cands"]))
    assert "第 2 輪最好的還是" in r["stop_text"] and "沒有比第 1 輪進步" in r["stop_text"], r["stop_text"]
    assert r["rounds"][1]["gain"] is not None and r["rounds"][1]["gain"] < 1.5, r["rounds"]
    assert r["pick"]["k"] == 2, "同分時種子小的優先（種子 49 跟 44 一樣）"


def test_auto_budget_and_cancel():
    """§8.2-18：時間上限 → budget（第一個候選做完就停，精細照做）；按停止（做完第 2 個）→ stopped、
    沒有越做越細、2 個候選留著；之後「改用」第 1 個 → 做出精細，pick.by == "user"。"""
    import autoopt
    app = _auto_app("r5auto3")
    old = autoopt.MODES["quick"]["budget_min"]
    autoopt.MODES["quick"]["budget_min"] = 0.0002
    try:
        r, _p, _ = _auto_run(app, "quick", _auto_photo("r5a3"))
    finally:
        autoopt.MODES["quick"]["budget_min"] = old
    assert r["stop"] == "budget" and len(r["cands"]) == 1 and "時間到了" in r["stop_text"], (r["stop"], r["cands"])
    assert r["state"] == "done" and [x["rung"] for x in r["rungs"]] == ["fine"]
    n0 = len(store.list_entries(app.OUT_DIR))
    r, pays, ctx = _auto_run(app, "standard", _auto_photo("r5a3b"), ctx=_TCtx(stop_after=2))
    assert r["state"] == "stopped" and r["stop"] == "cancel" and len(r["cands"]) == 2 and not r["rungs"], r
    assert "你按了停止。做好的 2 個候選都留著" in r["stop_text"] and len(store.list_entries(app.OUT_DIR)) == n0
    assert pays[-1]["state"] == "stopped" and pays[-1]["can_more"]
    out = list(autoopt.promote(r["id"], 1, _TCtx()))
    r2 = autoopt.load(r["id"])
    assert r2["pick"]["by"] == "user" and r2["pick"]["k"] == 1 and r2["state"] == "done", r2["pick"]
    assert [x["rung"] for x in r2["rungs"]] == ["fine", "finer"] and out[-1]["best"]["gid"] == r2["best_gid"]
    assert "你挑了種子 43" in out[-1]["md"], out[-1]["md"]


def test_auto_failures():
    """§8.2-19：一個種子失敗 → 跳過、做完；連續兩個失敗 → all_failed、run failed、作品庫沒有做一半的資料夾。"""
    app = _auto_app("r5auto4")
    old = _env(IMG3D_FAKE_FAIL_SEEDS="43")
    try:
        r, _p, _ = _auto_run(app, "quick", _auto_photo("r5a4"))
    finally:
        _restore(old)
    assert r["state"] == "done" and [c["status"] for c in r["cands"]] == ["done", "failed", "done", "done"]
    assert "取樣失敗" in r["cands"][1]["error"] and "失敗" in _p[-1]["md"]
    n0 = len(os.listdir(app.OUT_DIR))
    old = _env(IMG3D_FAKE_FAIL_SEEDS="42,43")
    try:
        r, pays, _ = _auto_run(app, "quick", _auto_photo("r5a4b"))
    finally:
        _restore(old)
    assert r["state"] == "failed" and r["stop"] == "all_failed" and r["stop_text"].startswith("連續失敗，先停下來：")
    assert len(r["cands"]) == 2 and not r["rungs"] and pays[-1]["state"] == "failed"
    assert len(os.listdir(app.OUT_DIR)) == n0, "作品庫不能多出做一半的資料夾"


def test_auto_resume():
    """§8.2-20：做第 3 個（k=2）的時候程式死掉 → 標成中斷 → 接著做：前兩個不重做（秒數一樣）、做完；
    做完的再接著做一次什麼都不會多。"""
    import autoopt
    app = _auto_app("r5auto5")
    run = autoopt.create(_auto_photo("r5a5"), "quick", _ui())
    old = _env(IMG3D_FAKE_CRASH_AT="2")
    try:
        try:
            list(autoopt.run(run["id"], _TCtx()))
            raise AssertionError("應該要死掉")
        except autoopt.Crash:
            pass
    finally:
        _restore(old)
    r = autoopt.load(run["id"])
    assert [c["status"] for c in r["cands"]] == ["done", "done", "running"], r["cands"]
    before = [dict(c["secs"]) for c in r["cands"][:2]]
    assert autoopt.mark_interrupted(run["id"]) and autoopt.load(run["id"])["state"] == "interrupted"
    pays = list(autoopt.run(run["id"], _TCtx()))
    r = autoopt.load(run["id"])
    assert r["state"] == "done" and len(r["cands"]) == 4 and [c["secs"] for c in r["cands"][:2]] == before
    assert any(p.get("resumable") is False for p in pays)
    n = len(store.list_entries(app.OUT_DIR))
    again = list(autoopt.run(run["id"], _TCtx()))
    assert len(again) == 1 and again[0]["state"] == "done" and len(store.list_entries(app.OUT_DIR)) == n
    assert not autoopt.mark_interrupted(run["id"]), "做完的不會變成中斷"


def test_auto_ladder_verdicts():
    """§8.2-21：標準模式 → 更細比較好、最好的是更細；IMG3D_FAKE_FINER_SAME=1 → 「幾乎一樣」、最好的是精細、更細是候選。"""
    import autoopt
    app = _auto_app("r5auto6")
    r, pays, _ = _auto_run(app, "standard", _auto_photo("r5a6"))
    fine, finer = r["rungs"]
    assert finer["verdict"] == "better" and r["best_gid"] == finer["gid"], r["rungs"]
    assert finer["delta"]["p95_mm"] >= 0.05 and "用這個" in pays[-1]["md"]
    mf = store.read_meta(store.entry_dir(app.OUT_DIR, fine["gid"]))
    mr = store.read_meta(store.entry_dir(app.OUT_DIR, finer["gid"]))
    assert mf["candidate"] and not mf["auto"]["best"] and mr["auto"]["best"] and not mr["candidate"]
    assert mr["group"] == mf["id"] and mr["params"]["octree"] == 768 and mr["params"]["faces"] == 800000
    assert os.path.exists(os.path.join(autoopt.run_dir(r["id"]), "strip.jpg")) and pays[-1]["strip"]
    old = _env(IMG3D_FAKE_FINER_SAME="1")
    try:
        r, pays, _ = _auto_run(app, "standard", _auto_photo("r5a6b"))
    finally:
        _restore(old)
    fine, finer = r["rungs"]
    assert finer["verdict"] == "same" and "幾乎一樣" in finer["why"] and r["best_gid"] == fine["gid"], r["rungs"]
    assert store.read_meta(store.entry_dir(app.OUT_DIR, finer["gid"]))["candidate"]
    assert "幾乎一樣" in pays[-1]["md"]


def test_auto_payload_json():
    """§8.2-23：每份 payload 都能 json.dumps；auto_view 只拿到 kind／run／state 也能畫；排程文字。"""
    import autoopt
    app = _auto_app("r5auto7")
    r, pays, _ = _auto_run(app, "quick", _auto_photo("r5a7"))
    for p in pays:
        json.dumps(p)
    v = app.auto_view({"kind": "auto", "run": "x", "state": "new"})
    assert len(v) == 17 and v[0]["visible"] and "排隊中" in v[1] and v[7] is None
    v = app.auto_view(pays[-1])
    assert v[15] == r["best_gid"] and v[7] and v[7].endswith(".glb") and v[6]["visible"] is False or v[6]["value"]
    assert v[16] == r["id"] and len(v[2]["value"]) == 4
    pl = autoopt.plan("standard", app.OUT_DIR, 0.69, 32.0)
    assert "第一次，時間是估的" in pl["text"] and "US$" in pl["text"] and "NT$" in pl["text"], pl
    assert "再做更細" in pl["text"] and "超細" not in pl["text"]
    t = autoopt.plan("thorough", app.OUT_DIR)["text"]
    assert "沒有裝『超細』" in t and "最多試 16 個種子" in t, t
    # 做過兩次以上 → 用自己的紀錄
    _auto_run(app, "quick", _auto_photo("r5a7b"))
    assert "依你之前 2 次" in autoopt.plan("quick", app.OUT_DIR)["text"]


def test_auto_cleanup():
    """§8.2-24：超過 keep_days 的執行：候選資料夾刪掉、run.json 留著；作品庫不動。"""
    import autoopt
    app = _auto_app("r5auto8")
    r, _p, _ = _auto_run(app, "quick", _auto_photo("r5a8"))
    d = autoopt.run_dir(r["id"])
    n = len(store.list_entries(app.OUT_DIR))
    assert autoopt.cleanup(app.OUT_DIR, days=14, log=lambda *a: None) == 0
    old = time.time() - 20 * 86400
    os.utime(os.path.join(d, "run.json"), (old, old))
    assert autoopt.cleanup(app.OUT_DIR, days=14, log=lambda *a: None) == 1
    assert os.path.exists(os.path.join(d, "run.json")) and not os.path.exists(os.path.join(d, "c00"))
    assert len(store.list_entries(app.OUT_DIR)) == n
    assert autoopt.latest_runs(app.OUT_DIR)[0].endswith("run.json")


def test_auto_job_adapter():
    """§8.2-25：背景工作：排 → 每個候選一份畫面 → 停止（做完這一個）→ 紀錄「已取消」、run 停下來；
    「接著做」做完；程式重開時進行中的 → 中斷（run.json 也是）→「接著做」做完。"""
    import autoopt
    app = _job_app("r5autojob", secs=0.02)
    photo = _auto_photo("r5aj")
    out = app.submit_auto(photo, "standard", 80, 400000, True, 0, False, 0, False, 0, 42, False)
    assert len(out) == 16
    job = app.JOBS.list()[0]
    assert job["kind"] == "auto" and job["slot"] == "single" and job["title"].startswith("自動優化（標準）"), job
    t0 = time.time()
    while time.time() - t0 < 60:
        j = app.JOBS.get(job["id"])
        p = app.job_payload(j)
        if isinstance(p, dict) and sum(1 for c in p.get("cands") or [] if c["status"] == "done") >= 2:
            break
        time.sleep(0.05)
    ext = app.render_single_extra()
    assert ext[0]["visible"] and "自動優化（標準）" in ext[1] and ext[3]["visible"], ext[:4]
    app.cancel_tab("single")
    j = app.JOBS.wait(job["id"], 60)
    assert j["status"] == "cancelled", j["status"]
    rid = j["extra"]["ref"]
    r = autoopt.load(rid)
    assert r["state"] == "stopped" and r["stop"] == "cancel" and 2 <= len(r["cands"]) < 8, (r["state"], len(r["cands"]))
    ext = app.render_single_extra()
    assert "你按了停止" in ext[1] and not ext[3]["visible"] and ext[7] == rid, ext[1]
    rs = app.render_single()
    assert rs[4].endswith("cutout-preview.jpg") and os.path.exists(rs[14]) and rs[0].endswith("draft.glb"), rs
    h = app.history_html()
    assert "resume:%s" % j["id"] in h and "接著做" in h, h
    # 點候選：預覽它的草稿，可以改用
    import gradio as gr
    v, md, k, use = app.auto_select(rid, gr.SelectData(None, {"index": 0, "value": None}))
    assert v.endswith("draft.glb") and "種子 42" in md and k == 0, (v, md, k)
    app.history_cmd("resume:%s|1" % j["id"])
    j2 = app.JOBS.list()[0]
    assert j2["id"] != j["id"] and j2["extra"]["resume_of"] == j["id"] and j2["args"] == {"resume": rid}, j2
    j2 = app.JOBS.wait(j2["id"], 120)
    assert j2["status"] == "done" and len(j2["entries"]) == 2, (j2["status"], j2.get("error"), j2["entries"])
    r = autoopt.load(rid)
    assert r["state"] == "done" and len(r["cands"]) == 8 and r["best_gid"] in j2["entries"]
    rs = app.render_single()
    assert rs[10] == r["best_gid"] and rs[0].endswith(".glb"), rs[10]
    # 程式重開：進行中的自動優化 → 中斷（工作紀錄和 run.json）→ 接著做
    run2 = autoopt.create(photo, "quick", _ui())
    r2 = autoopt.load(run2["id"])
    r2["state"] = "sampling"
    autoopt.save(r2)
    fake = dict(j2, id="j20261130-000000-beef", status="running", args={"resume": run2["id"]}, entries=[], made=[],
                extra={"ref": run2["id"]}, created=time.time(), payload=None)
    with open(os.path.join(app.JOBS.root, fake["id"] + ".json"), "w", encoding="utf-8") as fh:
        json.dump(fake, fh)
    app.JOBS.stop()
    app.setup_jobs()
    assert app.JOBS.get(fake["id"])["status"] == "interrupted"
    assert autoopt.load(run2["id"])["state"] == "interrupted"
    assert "接著做" in app.job_status_html(("single",)) or "接著做" in app.history_html()
    new, _why = app.resume_job(fake["id"])
    j3 = app.JOBS.wait(new["id"], 120)
    assert j3["status"] == "done" and autoopt.load(run2["id"])["state"] == "done", j3.get("error")
    # 生成紀錄的縮圖、作品庫的說明
    assert "自動★" in app.caption(store.read_meta(store.entry_dir(app.OUT_DIR, r["best_gid"])))
    # 再多試 4 個（做完的 run）
    app.submit_auto_extend(rid)
    j4 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j4["kind"] == "auto_extend" and j4["status"] == "done", j4.get("error")
    assert len(autoopt.load(rid)["cands"]) == 12
    # 改用另一個候選
    app.submit_auto_promote(rid, 0)
    j5 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j5["status"] == "done" and autoopt.load(rid)["pick"]["by"] == "user", j5.get("error")


# ───────────────────────── 第二階段：二次精修（超細，UltraShape） ─────────────────────────

def _setup_block(start, end):
    with open(os.path.join(POD, "setup.sh"), encoding="utf-8") as fh:
        src = fh.read()
    i = src.index(start)
    return src[i:src.index(end, i)]


def _refine_install_tree(name, state):
    """二次精修安裝那一段（setup.sh 裡抄出來）＋替身的 python／pip／git。state = 第二套環境現在的版本。"""
    import stat
    root = os.path.join(TMP, name)
    app = os.path.join(root, "img-to-3d")
    venv2 = os.path.join(root, "img3d-venv2")
    for d in (app, os.path.join(venv2, "bin"), os.path.join(root, "weights"), os.path.join(root, "ext")):
        os.makedirs(d, exist_ok=True)
    open(os.path.join(venv2, ".installed-v1"), "w").close()
    with open(os.path.join(root, "state.txt"), "w") as fh:
        fh.write("".join("%s==%s\n" % kv for kv in state.items()))
    with open(os.path.join(app, "constraints2.txt"), "w") as fh:
        fh.write("torch==%s\n" % state.get("torch", "2.6.0+cu126"))
    # pins-a／pins-b 用 setup.sh 的 write_pins 產生
    pins = _setup_block("write_pins() {", "\n}\n") + "\n}\n"
    fake_py = r"""#!/usr/bin/env bash
ST=__ROOT__/state.txt
echo "python $*" >> __ROOT__/calls.log
if [ "$1" = "-" ]; then
  shift; body=$(cat)
  if echo "$body" | grep -q "metadata.version"; then
    for n in "$@"; do grep -E "^$n==" "$ST" || true; done; exit 0
  fi
  if echo "$body" | grep -q "snapshot_download"; then echo "（假）下載權重"; exit "${STUB_DL_RC:-0}"; fi
  exit 0
fi
if [ "$1" = "-c" ]; then
  v=$(grep -E '^numpy==' "$ST" | cut -d= -f3); echo "numpy $v"; case "$v" in 1.*) exit 0;; *) exit 1;; esac
fi
case "$*" in *"probe refine"*) exit "${STUB_PROBE_RC:-0}";; *"probe cubvh"*) exit 0;; esac
exit 0
"""
    fake_pip = r"""#!/usr/bin/env bash
ST=__ROOT__/state.txt
echo "pip $*" >> __ROOT__/calls.log
[ "$1" = "check" ] && exit 0
# 照 -c 的固定版本「裝」：要求裡提到的套件，固定檔有寫就換成那個版本
cons=(); reqs=(); prev=""
for a in "$@"; do
  if [ "$prev" = "-c" ]; then cons+=("$a"); fi
  case "$a" in -*) ;; *) [ "$prev" = "-c" ] || reqs+=("$a");; esac
  prev=$a
done
for r in "${reqs[@]}"; do
  n=$(echo "$r" | sed -E 's/[<>=].*//')
  for c in "${cons[@]}"; do
    v=$(grep -E "^$n==" "$c" 2>/dev/null | head -1)
    if [ -n "$v" ]; then grep -v -E "^$n==" "$ST" > "$ST.tmp"; echo "$v" >> "$ST.tmp"; mv "$ST.tmp" "$ST"; break; fi
  done
done
if [ -n "${STUB_MOVE:-}" ]; then n=${STUB_MOVE%%==*}; grep -v -E "^$n==" "$ST" > "$ST.tmp"; echo "$STUB_MOVE" >> "$ST.tmp"; mv "$ST.tmp" "$ST"; fi
exit 0
"""
    for f, body in (("python", fake_py), ("pip", fake_pip)):
        p = os.path.join(venv2, "bin", f)
        with open(p, "w") as fh:
            fh.write(body.replace("__ROOT__", root))
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    block = _setup_block("# ───────────────────────── 選裝：二次精修", 'optional "二次精修')
    script = "\n".join([
        "set -euo pipefail",
        'WS=%s; APP=$WS/img-to-3d; VENV2=$WS/img3d-venv2; WEIGHTS=$WS/weights; EXT=$WS/ext' % root,
        'PY2=$VENV2/bin/python; PIP2=$VENV2/bin/pip; CC_CAP=8.6; export TORCH_CUDA_ARCH_LIST="8.6;8.9"',
        'ULTRASHAPE=$WS/UltraShape-1.0; ULTRASHAPE_COMMIT=x; CUBVH_COMMIT=y; ULTRASHAPE_CKPT_BYTES=7366231254',
        'warn() { echo "!!! $*"; }',
        'need_gb() { [ "${STUB_DISK_RC:-0}" = 0 ] || { warn "硬碟不夠 $1"; return 1; }; }',
        'clone_pin() { echo "clone $1 $2 $3" >> $WS/calls.log; mkdir -p "$2"; }',
        'img3d_arch_ok() { grep -q "${2}" "$1" 2>/dev/null; }',
        pins, "write_pins", block,
        'set +e; ( set -e; step_ultrashape ); echo "RC $?"'])
    with open(os.path.join(root, "run.sh"), "w") as fh:
        fh.write(script + "\n")
    return root


def test_refine_install_constraints():
    """第二階段：setup.sh 的二次精修安裝（替身的 pip／python，不會真的裝）。實驗 R1 之後的機器（numpy 2.5.5）
    → 拉回 1.26.4、其他套件不動、每個 pip 都有三個 -c、沒有「裝最新版」的退路、寫完成標記；
    有套件被動到 → 失敗、沒有完成標記；硬碟不夠 → 失敗、沒有下載。"""
    import subprocess
    if not _bash():
        print("      （沒有 bash，跳過）")
        return
    with open(os.path.join(POD, "setup.sh"), encoding="utf-8") as fh:
        src = fh.read()
    # 靜態：步驟有排、版本固定、沒有不固定的退路
    assert 'optional "二次精修（超細，UltraShape；選裝）" step_ultrashape' in src
    assert src.index("step_ultrashape") > src.index('optional "TRELLIS.2')
    block = _setup_block("# ───────────────────────── 選裝：二次精修", 'optional "二次精修')
    assert 'warn "固定版本裝不起來' not in block and "pip_b " not in block and "--low_vram" not in block
    assert '"$PIP2" install' not in block.replace('"$PIP2" install -q -c "$APP/constraints2.txt" -c "$APP/pins-b.txt" '
                                                  '-c "$APP/constraints-refine.txt"', ""), "每個 pip 都要經過固定版本"
    assert "FORCE_CUDA=1 pip_r --no-build-isolation --no-deps" in block and "need_gb 12" in block
    assert 'touch "$VENV2/.installed-refine"' in block and 'touch "$WEIGHTS/.done-ultrashape"' in block
    state = {"torch": "2.6.0+cu126", "transformers": "4.57.6", "diffusers": "0.36.0", "numpy": "2.5.5",
             "scipy": "1.18.1", "safetensors": "0.5.3"}

    def run(name, **env):
        root = _refine_install_tree(name, state)
        e = {k: v for k, v in os.environ.items() if not k.startswith(("STUB_", "IMG3D_"))}
        e.update({k: str(v) for k, v in env.items()})
        r = subprocess.run(["bash", os.path.join(root, "run.sh")], capture_output=True, text=True, env=e, timeout=60)
        with open(os.path.join(root, "state.txt")) as fh:
            st = dict(l.strip().split("==") for l in fh if "==" in l)
        calls = open(os.path.join(root, "calls.log")).read() if os.path.exists(os.path.join(root, "calls.log")) else ""
        return root, r, st, calls

    root, r, st, calls = run("ref-ok")
    assert "RC 0" in r.stdout, (r.stdout, r.stderr)
    assert st["numpy"] == "1.26.4" and st["scipy"] == "1.17.1", st
    assert st["transformers"] == "4.57.6" and st["torch"] == "2.6.0+cu126" and st["diffusers"] == "0.36.0", st
    assert st.get("pytorch-lightning") == "1.9.5" and st.get("timm") == "1.0.15", st
    pips = [l for l in calls.splitlines() if l.startswith("pip install")]
    assert len(pips) == 3 and all(l.count(" -c ") == 3 and "constraints-refine.txt" in l for l in pips), pips
    assert "--no-deps" in pips[1] and "--no-build-isolation --no-deps --force-reinstall" in pips[2], pips
    assert "UltraShape-1.0.git" in calls and "cubvh.git" in calls and "probe cubvh" in calls and "probe refine" in calls
    with open(os.path.join(root, "img-to-3d", "constraints-refine.txt")) as fh:
        cons = fh.read()
    assert "transformers==4.57.6" in cons and "numpy" not in cons and "scipy" not in cons, cons
    with open(os.path.join(root, "img-to-3d", "pins-b.txt")) as fh:
        pb = fh.read()
    assert "numpy==1.26.4" in pb and "pytorch-lightning==1.9.5" in pb and "trimesh==" in pb, pb
    chk = open(os.path.join(root, "img-to-3d", "refine-check.txt")).read()
    assert "== 裝之前" in chk and "numpy==2.5.5" in chk and "== 裝之後" in chk and "numpy==1.26.4" in chk, chk
    for f in ("img3d-venv2/.installed-refine", "img3d-venv2/.build-arch-refine", "weights/.done-ultrashape"):
        assert os.path.exists(os.path.join(root, f)), f
    # 依賴把 transformers 拉走了 → 失敗、沒有完成標記
    root, r, st, _c = run("ref-moved", STUB_MOVE="transformers==5.1.0")
    assert "RC 0" not in r.stdout and "被動到了" in r.stdout, r.stdout
    assert not os.path.exists(os.path.join(root, "img3d-venv2", ".installed-refine"))
    # 套件檢查沒過 → 失敗
    root, r, _s, _c = run("ref-probe", STUB_PROBE_RC=1)
    assert "RC 0" not in r.stdout and not os.path.exists(os.path.join(root, "img3d-venv2", ".installed-refine"))
    # 硬碟不夠 → 沒有 clone、沒有下載
    root, r, _s, calls = run("ref-disk", STUB_DISK_RC=1)
    assert "RC 1" in r.stdout and "硬碟不夠" in r.stdout and "clone" not in calls, (r.stdout, calls)
    # 權重下載失敗 → 套件裝好、權重沒有完成標記
    root, r, _s, _c = run("ref-dl", STUB_DL_RC=1)
    assert "RC 0" not in r.stdout and os.path.exists(os.path.join(root, "img3d-venv2", ".installed-refine"))
    assert not os.path.exists(os.path.join(root, "weights", ".done-ultrashape"))


def test_refine_worker_protocol():
    """第二階段：worker_refine.py --fake 的通訊：載入、精修（輸出比輸入細、不封閉）、顯示記憶體不足分兩種；
    flash_attn 的替身只在真的沒有時才加、加在 sys.path 最後面。"""
    import subprocess
    import trimesh
    src = os.path.join(TMP, "refine-in.glb")
    trimesh.creation.icosphere(3).export(src)
    img = rgba_png(os.path.join(TMP, "refine-in.png"))
    w = worker("refine", "worker_refine.py", env={"IMG3D_FAKE_SECS": "0.05"})
    w.start()
    try:
        assert w.call("load")["ok"]
        prog = []
        out = os.path.join(TMP, "refine-out.ply")
        r = w.call("run", on_progress=lambda f, d="": prog.append(f), image=img, mesh=src, out=out, seed=3, steps=30,
                   num_latents=32768, octree=1024, chunk=8000)
        m = trimesh.load(out, process=False)
        assert r["ok"] and len(m.faces) > 60000 and not r["watertight_raw"] and prog, (r, len(m.faces))
        assert r["settings"] == {"steps": 30, "num_latents": 32768, "octree": 1024, "chunk": 8000, "scale": 0.99,
                                 "seed": 3}, r["settings"]
        assert abs(float(max(m.extents)) - 2 * 0.99) < 0.05, m.extents     # 跟官方的讀檔一樣正規化
        try:
            w.call("run", image=os.path.join(TMP, "c-opaque.png") if os.path.exists(os.path.join(TMP, "c-opaque.png"))
                   else rgba_png(os.path.join(TMP, "c-opaque.png"), alpha=False), mesh=src, out=out)
            raise AssertionError("沒有透明背景要拒絕")
        except gpu.WorkerError as e:
            assert "透明" in str(e) and not e.oom
    finally:
        w.stop()
    for mode, ok_reduced in (("1", True), ("2", False)):
        w = worker("refine", "worker_refine.py", env={"IMG3D_FAKE_REFINE_OOM": mode, "IMG3D_FAKE_SECS": "0.05"})
        w.start()
        try:
            try:
                w.call("run", image=img, mesh=src, out=out, num_latents=32768)
                raise AssertionError("應該要 OOM")
            except gpu.WorkerError as e:
                assert e.oom and not e.died and w.poisoned, e
            try:
                r = w.call("run", image=img, mesh=src, out=out, num_latents=16384, octree=768, chunk=2048)
                assert ok_reduced and r["settings"]["num_latents"] == 16384
            except gpu.WorkerError as e:
                assert not ok_reduced and e.oom
        finally:
            w.stop()
    # flash_attn 替身：沒有 → 寫在指定的資料夾、加在 sys.path 最後；有真的（PYTHONPATH 上）→ 不寫
    code = ("import sys; sys.argv = ['w']; import worker_refine as w; w._paths(); import flash_attn; "
            "print('FILE', flash_attn.__file__); print('LAST', sys.path[-1] == w.STUB_DIR); print('ST', w.STUBBED)")
    for real in (False, True):
        sd = os.path.join(TMP, "stubs-%d" % real)
        env = {k: v for k, v in os.environ.items() if not k.startswith("IMG3D_")}
        env.update(IMG3D_REFINE_STUBS=sd, ULTRASHAPE_DIR=os.path.join(TMP, "no-ultrashape"))
        if real:
            rd = os.path.join(TMP, "realfa")
            os.makedirs(os.path.join(rd, "flash_attn"), exist_ok=True)
            open(os.path.join(rd, "flash_attn", "__init__.py"), "w").close()
            env["PYTHONPATH"] = rd
        r = subprocess.run([sys.executable, "-c", code], cwd=POD, capture_output=True, text=True, env=env, timeout=60)
        txt = r.stdout + r.stderr          # workerlib 把 stdout 轉去 stderr
        if real:
            assert "realfa" in txt and "ST []" in txt and not os.path.exists(sd), txt
        else:
            assert os.path.join(sd, "flash_attn.py") in txt and "LAST True" in txt and "ST ['flash_attn']" in txt, txt
    with open(os.path.join(POD, "worker_refine.py"), encoding="utf-8") as fh:
        wsrc = fh.read()
    assert "enable_model_cpu_offload()" not in wsrc.split('"""', 2)[2], "固定的那版 --low_vram 會壞（實驗 R1）"
    assert "weights_only=True" in wsrc and wsrc.count("合約：upstream_contract.py") >= 4


def test_refine_arbiter_exclusive():
    """第二階段：二次精修要整張顯卡：主程式的模型搬回 CPU、其他背景程式關掉、常駐的小模型（hook）搬走；
    系統記憶體不夠時（RAM_LOAD["refine"]）放在 CPU 的模型直接放掉。"""
    assert gpu.RAM_LOAD["refine"] >= 20 and "refine" in gpu.EXCLUSIVE
    arb = gpu.Arbiter(fake=True, log=lambda *a: None)
    arb.register_inproc("hunyuan21", lambda: gpu.FakePipe("hunyuan21"))
    tw = worker("trellis", "worker_trellis.py")
    rw = worker("refine", "worker_refine.py")
    arb.register_worker("trellis", tw)
    arb.register_worker("refine", rw)
    parked = []
    arb.exclusive_hooks.append(lambda: parked.append(1))
    try:
        with arb.use("trellis"):
            pass
        assert tw.alive() and not parked
        arb.events.clear()
        with arb.use("refine") as w:
            assert w is rw and rw.loaded and not tw.alive()
        ev = list(arb.events)
        assert ("stop", "trellis") in ev and ("exclusive", "refine") in ev and parked == [1], ev
        with arb.use("hunyuan21"):
            pass
        assert not rw.alive() and ("stop", "refine") in arb.events, "回到 Hunyuan：精修的背景程式關掉"
        arb.events.clear()
        with arb.use("refine") as w:
            assert arb.on_gpu is None and arb.inproc["hunyuan21"].device == "cpu"
        ev = list(arb.events)
        assert ev[:2] == [("to", "hunyuan21", "cpu"), ("exclusive", "refine")] and parked == [1, 1], ev
        # 記憶體上限：剩 20 GB → 精修要 24＋3 → 放在 CPU 的 Hunyuan 直接放掉
        free = {"gb": 20.0}
        arb2 = gpu.Arbiter(fake=True, log=lambda *a: None, ram_free=lambda: free["gb"])
        arb2.register_inproc("hunyuan21", lambda: gpu.FakePipe("hunyuan21"))
        arb2.register_worker("refine", worker("refine", "worker_refine.py"))
        with arb2.use("hunyuan21"):
            pass
        with arb2.use("refine"):
            pass
        assert ("drop", "hunyuan21") in arb2.events and "hunyuan21" not in arb2.inproc, list(arb2.events)
        arb2.workers["refine"].stop()
    finally:
        tw.stop()
        rw.stop()


def test_refine_guard_verdicts():
    """第二階段：把關（autoopt.ultra_guard）的每一條。"""
    import autoopt
    cfg = {"guard_drop": 3.0}

    def meta(sil, shells=1, steps=()):
        return {"score": {"sil": sil, "total": sil} if sil is not None else {}, "result": {"print": {"shells": shells}},
                "metrics": {"repair_steps": list(steps)}}
    v, why = autoopt.ultra_guard(meta(90), meta(88), cfg)
    assert v == "better" and "90 → 88" in why, why
    v, why = autoopt.ultra_guard(meta(90), meta(86.5), cfg, "精細")
    assert v == "worse" and "−3.5" in why and "留精細" in why, why
    v, why = autoopt.ultra_guard(meta(90), meta(None), cfg)
    assert v == "worse" and "量不到" in why
    v, why = autoopt.ultra_guard(meta(90), meta(91, steps=["clean", "voxel"]), cfg)
    assert v == "worse" and "重建外殼" in why
    v, why = autoopt.ultra_guard(meta(90, shells=1), meta(91, shells=3), cfg)
    assert v == "worse" and "多了 2 塊" in why
    assert autoopt.ultra_guard(meta(90, shells=1), meta(91, shells=2), cfg)[0] == "better", "多 1 塊還可以"
    assert autoopt.ultra_guard(meta(None), meta(70), cfg)[0] == "better"
    assert autoopt.ultra_guard(meta(90), meta(87.5), {"guard_drop": 1.0})[0] == "worse", "prefs 可以調嚴"


def _ultra_app(name):
    app = _job_app(name, secs=0.02)
    app.set_refiner(True)
    app.GPU = {}
    w = app.ARB.workers["refine"]
    w.stop()
    w.env = dict(w.env or {}, IMG3D_FAKE_SECS="0.05")
    return app


def _ultra_src(app, model="hunyuan21", photo=None, faces=400000):
    """單張圖片做一個精細的（背景工作），回傳作品編號。"""
    photo = photo or _auto_photo("ultra-src-%s" % model)
    app.submit_single(photo, model, faces, 80, 50, 5.0, 512, "1024_cascade", True, 44, False, "fine", 1, True, 0,
                      False, 0, False)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j["status"] == "done", j.get("error")
    return j["entries"][0]


def _worker_env(app, **kv):
    w = app.ARB.workers["refine"]
    w.stop()
    w.poisoned = False
    env = dict(w.env or {})
    for k, v in kv.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    w.env = env


def test_refine_postprocess():
    """第二階段：二次精修的結果 → 簡化到列印面數、修補（輸出不封閉）、報告、評分、細節圖、同一組的新一筆（超細）、
    前後比較圖；原本那筆不動（只記 ultra_last）。輪廓跑掉 → 只當候選、畫面留在原本那件。
    顯示記憶體不足 → 背景程式重開、省記憶體的設定；兩次都不足 → 中文錯誤、沒有做一半的資料夾。小卡一開始就省。"""
    app = _ultra_app("ultra-post")
    gid = _ultra_src(app, faces=30000)
    d0 = store.entry_dir(app.OUT_DIR, gid)
    m0 = store.read_meta(d0)
    view, files, info, nid, verdict = app.refine_ultra(gid, 80, None)
    m = store.read_meta(store.entry_dir(app.OUT_DIR, nid))
    assert verdict == "better" and not m["candidate"] and m["refined_from"] == gid and m["group"] == (m0["group"] or gid)
    assert m["params"]["preset"] == "ultra" and m["params"]["refiner"] == "ultrashape" and m["params"]["faces"] == 60000
    assert m["params"]["num_latents"] == 32768 and m["params"]["octree"] == 1024 and m["params"]["seed"] == 44
    assert m["result"]["faces"] <= 60000 * 1.05 and m["result"]["faces_raw"] > 60000, m["result"]
    assert m["ultra"]["watertight_raw"] is False and m["result"]["watertight"], "不封閉的輸出要修好"
    assert m["files"]["detail"] and m["files"]["compare"] and m["score"]["sil"] > 0
    assert m["ultra"]["verdict"] == "better" and m["ultra"]["score_before"] is not None and m["ultra"]["lowered"] is None
    assert "latent" not in m["files"], "超細不是同一個 latent，不能再細一級"
    assert "超細 · " in app.caption(m) and "二次精修自" in app.detail_md(m) and "二次精修（超細）" in info
    m0b = store.read_meta(d0)
    assert m0b["ultra_last"]["gid"] == nid and m0b["files"] == m0["files"] and m0b["params"] == m0["params"]
    ex = app.entry_extras(gid)
    assert ex[2]["visible"] and ex[3]["visible"] and "二次精修（超細）" in ex[3]["value"] and ex[4]["value"].endswith(
        "compare.jpg"), ex
    ex = app.entry_extras(nid)
    assert not ex[2]["visible"] and ex[4]["visible"], "超細的不能再精修；比較圖還在"
    assert not app.can_redecode(m) and app.can_ultra(m)[0] is False
    # 輪廓跑掉
    _worker_env(app, IMG3D_FAKE_REFINE_DRIFT=1)
    out = app.ultra_current(gid, 80)
    _worker_env(app, IMG3D_FAKE_REFINE_DRIFT=None)
    bad = [e for e in store.list_entries(app.OUT_DIR) if e.get("refined_from") == gid and e["id"] != nid][0]
    assert bad["candidate"] and bad["ultra"]["verdict"] == "worse" and "輪廓" in bad["ultra"]["why"], bad["ultra"]
    assert out[3] == gid and out[0] == app.entry_view(d0, m0b) and "原本那件" in out[2], out[3]
    assert store.read_meta(d0)["ultra_last"]["verdict"] == "worse"
    # 預設 OOM → 重開、省記憶體
    _worker_env(app, IMG3D_FAKE_REFINE_OOM=1)
    app.ARB.events.clear()
    _v, _f, _i, n3, _vd = app.refine_ultra(gid, 80, None)
    m3 = store.read_meta(store.entry_dir(app.OUT_DIR, n3))
    assert m3["ultra"]["lowered"] == "oom" and m3["params"]["num_latents"] == 16384 and m3["params"]["octree"] == 768
    assert ("restart", "refine") in app.ARB.events, list(app.ARB.events)
    assert "省記憶體" in app.detail_md(m3)
    # 兩次都不夠 → 中文、沒有做一半的資料夾
    _worker_env(app, IMG3D_FAKE_REFINE_OOM=2)
    n_before = len(os.listdir(app.OUT_DIR))
    import gradio as gr
    try:
        app.refine_ultra(gid, 80, None)
        raise AssertionError("應該失敗")
    except gr.Error as e:
        assert "顯示記憶體不足" in str(e.message if hasattr(e, "message") else e) and "原本那一件還在" in str(e)
    assert len(os.listdir(app.OUT_DIR)) == n_before
    # 小卡（16 GB）：一開始就用省記憶體的、只跑一次。
    # （2026-11-30 實測預設那一級高峰約 17 GB，所以 20 GB 的卡先試預設的：REFINE_MIN_GB = 19）
    assert app.refine_settings(20.0) == (app.REFINE_DEFAULT, None)
    assert app.refine_settings(16.0)[0] == app.REFINE_REDUCED and "省記憶體" in app.refine_settings(16.0)[1]
    _worker_env(app, IMG3D_FAKE_REFINE_OOM=None)
    app.GPU = {"total_gb": 16.0}
    try:
        app.ARB.events.clear()
        _v, _f, _i, n4, _vd = app.refine_ultra(gid, 80, None)
        m4 = store.read_meta(store.entry_dir(app.OUT_DIR, n4))
        assert m4["ultra"]["lowered"] == "small_card" and m4["params"]["num_latents"] == 16384
        assert ("restart", "refine") not in app.ARB.events and "還沒實測過" in app.ultra_plan_md(m0)
    finally:
        app.GPU = {}
    # TripoSG、TRELLIS.2 的結果也可以；多張圖片的不行
    for model in ("triposg", "trellis2"):
        g = _ultra_src(app, model)
        assert app.can_ultra(store.read_meta(store.entry_dir(app.OUT_DIR, g)))[0], model
    assert not app.can_ultra({"id": "x", "mode": "multi", "model": "hunyuan2mv", "params": {}, "files": {"glb": "a"}})[0]


def test_refine_jobs():
    """第二階段：「二次精修（超細）」是背景工作：排 → 離開網頁 → 回來看得到結果和前後比較圖；排隊中可以取消；
    程式重開 → 中斷 → 重跑做完；作品庫的按鈕（gultra）→ 新的一筆被選起來；沒裝 → 按鈕不見、說怎麼裝。"""
    import gradio as gr
    app = _ultra_app("ultra-jobs")
    gid = _ultra_src(app)
    gid2 = _ultra_src(app, "triposg")
    _worker_env(app, IMG3D_FAKE_SECS="3")
    out = app.submit_ultra(gid, 80, None)
    assert len(out) == 16
    j1 = app.JOBS.list()[0]
    assert j1["kind"] == "ultra" and j1["slot"] == "single" and j1["title"].startswith("二次精修（超細）"), j1
    app.submit_ultra(gid2, 80, None)
    j2 = app.JOBS.list()[0]
    assert j2["id"] != j1["id"] and j2["status"] == "queued"
    app.JOBS.cancel(j2["id"])
    j1 = app.JOBS.wait(j1["id"], 120)
    j2 = app.JOBS.wait(j2["id"], 30)
    assert j1["status"] == "done" and j2["status"] == "cancelled" and not j2["entries"], (j1.get("error"), j2["status"])
    _worker_env(app, IMG3D_FAKE_SECS="0.05")
    # 「離開網頁再回來」= 沒有任何畫面狀態，重畫單張分頁
    rs = app.render_single()
    nid = j1["entries"][0]
    assert rs[10] == nid and rs[0].endswith(".glb") and "二次精修（超細）" in rs[2], rs[10]
    ex = app.entry_extras(rs[10])
    assert ex[4]["visible"] and ex[4]["value"].endswith("compare.jpg")
    assert "二次精修" in app.history_html()
    # 程式重開：進行中的 → 中斷 → 重跑
    fake = dict(j1, id="j20261130-000001-ab12", status="running", entries=[], made=[], created=time.time(),
                payload=None, args={"gid": gid2, "longest_mm": 80})
    with open(os.path.join(app.JOBS.root, fake["id"] + ".json"), "w", encoding="utf-8") as fh:
        json.dump(fake, fh)
    app.JOBS.stop()
    app.setup_jobs()
    assert app.JOBS.get(fake["id"])["status"] == "interrupted"
    assert "rerun:%s" % fake["id"] in app.history_html()
    app.history_cmd("rerun:%s|1" % fake["id"])
    j3 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j3["kind"] == "ultra" and j3["status"] == "done" and j3["entries"], j3.get("error")
    # 作品庫
    app.submit_gultra(gid, 80)
    j4 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j4["kind"] == "gultra" and j4["status"] == "done", j4.get("error")
    g = app.render_gallery("x", "all", False, 60, None, None)
    assert g[5] == j4["entries"][0] and "二次精修（超細）做好了" in g[8], (g[5], g[8])
    # 超細的那筆不能再按；做不了的會說原因
    try:
        app.submit_gultra(j4["entries"][0], 80)
        raise AssertionError("超細不能再精修")
    except gr.Error as e:
        assert "已經是二次精修" in str(e.message if hasattr(e, "message") else e)
    # 沒裝
    app.set_refiner(False)
    try:
        ex = app.entry_extras(gid)
        assert not ex[2]["visible"] and ex[3]["visible"] and "start.ps1" in ex[3]["value"], ex
        try:
            app.submit_ultra(gid, 80, None)
            raise AssertionError("沒裝要擋")
        except gr.Error as e:
            assert "沒有裝" in str(e.message if hasattr(e, "message") else e)
        assert "二次精修（超細）" in app.auto_plan_md("standard") and "start.ps1" in app.auto_plan_md("standard")
    finally:
        app.set_refiner(True)
    assert "start.ps1" not in app.auto_plan_md("standard")
    # 指令列：app.py --refine <作品編號>（同一個函式）
    import subprocess
    e = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_"))}
    e.update(OUT_DIR=app.OUT_DIR, IMG3D_LOG_DIR=app.LOG_DIR, IMG3D_PREFS=app.PREFS_PATH, IMG3D_FAKE_SECS="0.05")
    r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--refine", gid], capture_output=True,
                       text=True, env=e, timeout=300)
    assert r.returncode == 0 and "VERDICT better" in r.stdout, (r.stdout[-1500:], r.stderr[-1500:])
    new = r.stdout.split("NEW ", 1)[1].split()[0]
    assert store.read_meta(store.entry_dir(app.OUT_DIR, new))["refined_from"] == gid
    r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--refine", new], capture_output=True,
                       text=True, env=e, timeout=300)
    assert r.returncode == 1 and "已經是二次精修" in r.stdout, r.stdout[-500:]


def test_auto_ladder_refiner():
    """第二階段：有裝二次精修 → 快 = 精細；標準 = 精細 → 超細；徹底 = 多試種子＋精細 → 超細（沒有「更細」）；
    超細過了把關 → 它是最好的；輪廓跑掉 → 留精細、超細是候選；顯示記憶體不足 → 超細失敗、精細還在、run 完成。
    沒裝 → 跟第一階段一樣（標準只有精細、徹底是精細 → 更細，計畫寫沒有裝）。"""
    import autoopt
    app = _auto_app("r5ultra", refiner=True)
    assert autoopt.rungs_for("quick") == ["fine"] and autoopt.rungs_for("standard") == ["fine", "ultra"]
    assert autoopt.rungs_for("thorough") == ["fine", "ultra"] and autoopt.MODES["thorough"]["max_rounds"] > \
        autoopt.MODES["standard"]["max_rounds"]
    assert "含超細" in autoopt.mode_label("standard") and "超細" in autoopt.plan("standard", app.OUT_DIR)["text"]
    pl = autoopt.plan("standard", app.OUT_DIR)
    assert pl["secs"] >= autoopt.GUESS["ultra"] and "更細" not in pl["text"], pl
    w = app.ARB.workers["refine"]
    w.stop()
    w.env = dict(w.env or {}, IMG3D_FAKE_SECS="0.05")
    r, pays, ctx = _auto_run(app, "standard", _auto_photo("r5u1"))
    assert [x["rung"] for x in r["rungs"]] == ["fine", "ultra"] and r["rungs_plan"] == ["fine", "ultra"], r["rungs"]
    fine, ultra = r["rungs"]
    assert ultra["verdict"] == "better" and r["best_gid"] == ultra["gid"] and r["budget_min"] == 25, ultra
    mu = store.read_meta(store.entry_dir(app.OUT_DIR, ultra["gid"]))
    mf = store.read_meta(store.entry_dir(app.OUT_DIR, fine["gid"]))
    assert mu["auto"]["rung"] == "ultra" and mu["auto"]["best"] and not mu["candidate"] and mu["refined_from"] == fine["gid"]
    assert mf["candidate"] and not mf["auto"]["best"] and mu["group"] == mf["group"]
    assert "超細" in pays[-1]["md"] and "用這個" in pays[-1]["md"] and pays[-1]["strip"]
    assert any("超細：" in t for _f, t in ctx.prog), "精修的進度要傳到工作上"
    assert sorted(ctx.entries) == sorted([fine["gid"], ultra["gid"]])
    for p in pays:
        json.dumps(p)
    # 輪廓跑掉
    w.stop()
    w.env = dict(w.env, IMG3D_FAKE_REFINE_DRIFT="1")
    r, pays, _ = _auto_run(app, "standard", _auto_photo("r5u2"))
    fine, ultra = r["rungs"]
    assert ultra["verdict"] == "worse" and r["best_gid"] == fine["gid"] and "輪廓" in ultra["why"], ultra
    assert store.read_meta(store.entry_dir(app.OUT_DIR, ultra["gid"]))["candidate"]
    # 顯示記憶體不足（兩級都不夠）
    w.stop()
    w.env = dict(w.env, IMG3D_FAKE_REFINE_DRIFT="0", IMG3D_FAKE_REFINE_OOM="2")
    r, pays, _ = _auto_run(app, "quick", _auto_photo("r5u3"))
    assert [x["rung"] for x in r["rungs"]] == ["fine"], "快：不做超細"
    r, pays, _ = _auto_run(app, "standard", _auto_photo("r5u4"))
    fine, ultra = r["rungs"]
    assert ultra["status"] == "failed" and "記憶體" in ultra["why"] and r["state"] == "done" and r["best_gid"] == fine["gid"]
    w.stop()
    w.env = {k: v for k, v in w.env.items() if not k.startswith("IMG3D_FAKE_REFINE")}
    # 沒裝
    app.set_refiner(False)
    assert autoopt.rungs_for("thorough") == ["fine", "finer"] and autoopt.mode_label("standard") == "標準（約 7 分鐘）"
    assert "沒有裝『超細』" in autoopt.plan("thorough", app.OUT_DIR)["text"]
    assert "超細" not in autoopt.plan("standard", app.OUT_DIR)["text"]
    run = autoopt.create(_auto_photo("r5u5"), "standard", _ui())
    assert "ultra" not in run["rungs_plan"] and run["budget_min"] == 15
    # 有裝時做的紀錄不拿來估沒裝的時間（反過來也是）
    assert autoopt.typical("standard", app.OUT_DIR, rungs=["fine"])[1] == 0
    assert autoopt.typical("standard", app.OUT_DIR, rungs=["fine", "ultra"])[1] >= 2


def test_refine_detect():
    """第二階段：正式模式的「有沒有裝」：第二套環境＋兩個完成標記＋原始碼才算；cubvh 不是替這張卡編譯的 → 不能用、
    最上面寫原因；autoopt.REFINER_ON 跟著變。"""
    import app
    import autoopt
    root = os.path.join(TMP, "refine-detect")
    v1, v2, w, us = (os.path.join(root, x) for x in ("venv", "venv2", "weights", "UltraShape-1.0"))
    for d in (v1, os.path.join(v2, "bin"), w, os.path.join(us, "ultrashape")):
        os.makedirs(d, exist_ok=True)
    for f in (os.path.join(v2, "bin", "python"), os.path.join(v2, ".installed-v1")):
        open(f, "w").close()
    saved = {k: getattr(app, k) for k in ("FAKE", "VENV_DIR", "VENV2_DIR", "VENV2_PY", "WEIGHTS_DIR", "ULTRASHAPE_DIR",
                                          "AVAILABLE", "T2I_OK", "GPU", "REFINE_OK")}
    old = _env(IMG3D_GPU_CAP="8.6")
    try:
        app.FAKE = False
        app.VENV_DIR, app.VENV2_DIR, app.WEIGHTS_DIR, app.ULTRASHAPE_DIR = v1, v2, w, us
        app.VENV2_PY = os.path.join(v2, "bin", "python")
        app.GPU = {}
        app.detect_models()
        assert not app.REFINE_OK and not autoopt.REFINER_ON, "沒有完成標記"
        open(os.path.join(v2, ".installed-refine"), "w").close()
        app.detect_models()
        assert not app.REFINE_OK, "權重還沒下載完"
        open(os.path.join(w, ".done-ultrashape"), "w").close()
        app.detect_models()
        assert app.REFINE_OK and autoopt.REFINER_ON and "二次精修（超細）可用" in app.status_line()
        with open(os.path.join(v2, ".build-arch-refine"), "w") as fh:
            fh.write("8.6;8.9\n")
        os.environ["IMG3D_GPU_CAP"] = "8.0"
        app.detect_models()
        assert not app.REFINE_OK and any("cubvh" in n for n in app.ARCH_NOTES), app.ARCH_NOTES
        assert "二次精修（超細）沒裝" in app.status_line()
    finally:
        for k, v in saved.items():
            setattr(app, k, v)
        app.set_refiner(saved["REFINE_OK"])
        del app.ARCH_NOTES[:]
        _restore(old)


def test_doctor_refine_rows():
    """第二階段：自我檢查的二次精修：I01 完成標記、I07 權重大小、I12 cubvh 的編譯目標、I15 套件（numpy 1.x）、
    I16 cubvh 在顯卡上；沒裝 → 略過；E08 20 GB 的卡說會用省記憶體的；紀錄包多了精修的檔案。"""
    import copy
    import doctor
    import upstream_contract as uc
    fx = copy.deepcopy(FX_RUNPOD)
    fx["run"]["probe:refine"] = [0, '{"numpy": "1.26.4"}\nOK 二次精修的套件：numpy 1.26.4、pytorch_lightning 1.9.5、cubvh；'
                                     'flash_attn 替身（推理用不到）\n']
    fx["run"]["probe:cubvh"] = [0, "OK cubvh 在顯卡上算出 1234 點 2464 面\n"]
    ws = os.path.join(TMP, "doc-refine")
    for d in ("img3d-venv", "img3d-venv2", "weights/UltraShape", "img-to-3d", "hf-cache/hub/models--facebook--dinov2-large"):
        os.makedirs(os.path.join(ws, d), exist_ok=True)
    for st in ("img3d-venv/.installed-v1", "img3d-venv2/.installed-v1"):
        open(os.path.join(ws, st), "w").close()
    os.environ.pop("HF_HOME", None)
    ctx = doctor.FakeCtx(fx, ws=ws)
    ctx.hf_home = os.path.join(ws, "hf-cache")
    assert doctor.check_I15(ctx).status == "skip" and "沒裝" in doctor.check_I15(ctx).text
    assert doctor.check_I16(ctx).status == "skip"
    for st in ("img3d-venv2/.installed-refine", "weights/.done-ultrashape"):
        open(os.path.join(ws, st), "w").close()
    with open(os.path.join(ws, "img3d-venv2", ".build-arch-refine"), "w") as fh:
        fh.write("8.6;8.9\n")
    ck = os.path.join(ws, "weights", "UltraShape", "ultrashape_v1.pt")
    with open(ck, "wb") as fh:
        fh.truncate(7366231254)          # 稀疏檔，不佔空間
    r15, r16 = doctor.check_I15(ctx), doctor.check_I16(ctx)
    assert r15.status == "ok" and "numpy 1.26.4" in r15.text and r16.status == "ok" and "cubvh" in r16.text
    i01 = doctor.check_I01(ctx)
    assert "二次精修套件" in i01.text and "二次精修權重" in i01.text.split("沒有")[0], i01.text
    i07 = [r for r in doctor.check_I07(ctx) if "UltraShape" in r.text][0]
    assert i07.status == "ok" and "大小對" in i07.text and "DINOv2" in i07.text, i07.text
    with open(ck, "r+b") as fh:
        fh.truncate(1000)
    i07 = [r for r in doctor.check_I07(ctx) if "UltraShape" in r.text][0]
    assert i07.status == "fail" and "沒下載完" in i07.text and ".done-ultrashape" in i07.hint, i07.line()
    i12 = [r for r in doctor.run_checks(ctx, [doctor.check_I12]) if "cubvh" in r.text]
    assert i12 and i12[0].status == "ok", [r.line() for r in doctor.run_checks(ctx, [doctor.check_I12])]
    fx["run"]["probe:refine"] = [1, '{"numpy": "2.5.5"}\n壞掉：numpy 2.5.5（要 1.x）\n']
    r15 = doctor.check_I15(doctor.FakeCtx(fx, ws=ws))
    assert r15.status == "fail" and "numpy 2.5.5" in r15.text and "start.ps1" in r15.hint, r15.line()
    # 每一行的代碼都在、I 的順序
    codes = [fn.__name__[-3:] for fn in doctor.I_CHECKS]
    assert codes[-2:] == ["I15", "I16"] and codes == sorted(codes)
    # E08：20 GB 的卡
    srv = doctor.FakeCtx(FX_SERVER, ws=ws)
    # 實測（2026-11-30）二次精修高峰約 17 GB → 20 GB 的卡不用警告二次精修（TRELLIS.2 的 24 GB 還是要）；16 GB 的卡要
    e08 = [r for r in doctor.check_E08(srv) if r.status == "warn"]
    assert e08 and all("二次精修" not in r.text and "512" in r.hint for r in e08), [r.line() for r in e08]
    assert doctor.VRAM_MEASURED_GB["ultrashape"] == 18 and app_refine_min() == 19.0
    small = dict(FX_SERVER, run=dict(FX_SERVER["run"], **{"nvidia-smi": [0, "0, NVIDIA GeForce RTX 4080, 16376, 8.9, 575.51\n"]}))
    w = [r for r in doctor.check_E08(doctor.FakeCtx(small, ws=ws)) if r.status == "warn"]
    assert w and "二次精修（超細） 實測用到 18 GB" in w[0].text and "省記憶體" in w[0].hint, [r.line() for r in w]
    rp = doctor.check_E08(doctor.FakeCtx(FX_RUNPOD, ws=ws))
    assert rp[0].status == "ok" and "二次精修" in rp[0].text, rp[0].line()
    # 紀錄包
    for f in ("worker-refine.log", "refine-check.txt", "constraints-refine.txt"):
        with open(os.path.join(ws, "img-to-3d", f), "w", encoding="utf-8") as fh:
            fh.write("%s 的內容 HF_TOKEN=hf_%s\n" % (f, "q" * 30))
    import tarfile
    p = doctor.make_bundle(ctx, os.path.join(TMP, "doc-refine-bundle"))
    with tarfile.open(p) as tar:
        names = [os.path.basename(m.name) for m in tar.getmembers()]
        blob = "".join(tar.extractfile(m).read().decode("utf-8") for m in tar.getmembers() if m.isfile())
    for f in ("worker-refine.log", "refine-check.txt", "constraints-refine.txt", "build-arch-refine.txt"):
        assert f in names, (f, names)
    assert "q" * 30 not in blob
    # 合約：新的 repo、呼叫點有標記、假的上游改了參數會被抓到
    assert {"ultrashape", "cubvh"} <= set(uc.REPOS)
    root = os.path.join(TMP, "fake-ultrashape")
    os.makedirs(os.path.join(root, "ultrashape", "utils"), exist_ok=True)
    with open(os.path.join(root, "ultrashape", "utils", "voxelize.py"), "w") as fh:
        fh.write("def voxelize_from_point(num_latents, pc, resolution=128):\n    pass\n")
    rows = {n: (ok, msg) for n, ok, msg in uc.check({"ultrashape": root})}
    ok, msg = rows["ultrashape voxelize_from_point"]
    assert not ok and "順序不對" in msg, msg
    assert not rows["ultrashape UltraShapePipeline.__call__"][0]


# ───────────────────────── 第六輪：臉部修平、換個種子再精修、照片大小、抹平彩繪 ─────────────────────────

def _r6_head(R=10.0, sub=6):
    """合成的頭（spec-round6 §5.1 的原型）：半徑 10 mm、鼻子凸 1.5 mm、兩圈 0.4 mm 的溝（畫的眼睛被刻出來）、
    瞳孔 0.3 mm 的坑、嘴巴 0.8 mm 的洞。回傳 (網格, 量測函式)。"""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=sub, radius=R)
    v = m.vertices.copy()
    n0 = v / np.linalg.norm(v, axis=1, keepdims=True)

    def ang(p):
        p = np.asarray(p, float)
        p = p / np.linalg.norm(p)
        return R * np.arccos(np.clip(n0 @ p, -1, 1))
    h = 1.5 * np.exp(-(ang([0, -0.15, 1]) / 1.6) ** 2)
    for sx in (-1, 1):
        d = ang([0.38 * sx, 0.25, 1])
        h -= 0.40 * np.exp(-((d - 2.0) / 0.30) ** 2) + 0.30 * np.exp(-(d / 0.6) ** 2)
    h -= 0.80 * np.exp(-(ang([0, -0.50, 1]) / 0.45) ** 2)
    mesh = trimesh.Trimesh(v + n0 * h[:, None], m.faces, process=False)

    def facts(V, ref=None):
        """量溝、鼻子、嘴巴的高度。哪一點是哪裡用 ref（同一個順序的原本頂點；預設 = V 自己）的方向決定，
        所以頂點被推動之後還是量同一批點。只看頭（離中心 13 mm 以內）。"""
        V = np.asarray(V, float)
        ref = V if ref is None else np.asarray(ref, float)
        head = np.linalg.norm(ref, axis=1) < 1.3 * R
        V, ref = V[head], ref[head]
        nv = ref / np.linalg.norm(ref, axis=1, keepdims=True)

        def a2(p):
            p = np.asarray(p, float)
            p = p / np.linalg.norm(p)
            return R * np.arccos(np.clip(nv @ p, -1, 1))
        r = np.linalg.norm(V, axis=1) - R
        ring = np.abs(a2([0.38, 0.25, 1]) - 2.0) < 0.15
        return {"ring": float(r[ring].min()), "nose": float(r[a2([0, -0.15, 1]) < 0.3].max()),
                "mouth": float(r[a2([0, -0.50, 1]) < 0.15].min())}
    return mesh, facts


def test_facefix_pick_and_relax():
    """第六輪 A1（facefix.py）：點正面圖 → 最前面的那一點；點背景 → None。只填凹痕：眼睛的溝填掉 7 成以上、
    鼻子幾乎不動、範圍外的點完全不動、還是封閉的；整個磨平會把鼻子壓平（兩種方式真的不一樣）；
    只動點的那一塊（另一個重疊的球不動）；範圍太大 → 請縮小；面反了也是填（不是削）。"""
    import trimesh
    import facefix
    import render
    sph = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    edge = float(sph.edges_unique_length.mean())
    pt, vd = facefix.pick_point(sph, 0, 0, 512, 256, 256)
    assert np.linalg.norm(pt - [0, 0, 1]) <= edge * 1.01 and np.allclose(vd, [0, 0, 1]), (pt, vd)
    pt, vd = facefix.pick_point(sph, 90, 0, 512, 256, 256)
    assert pt[0] > 0.99, "從右邊看（az 90）→ +X 那一極"
    assert facefix.pick_point(sph, 0, 0, 512, 4, 4) is None, "點到角落（背景）"
    head, facts = _r6_head()
    f0 = facts(head.vertices)
    c, vd = facefix.pick_point(head, 0, 0, 768, 384, 384)
    radius = 10.0          # 整張臉在內圈（全力的那 6 成）裡
    nv, st = facefix.relax(head, c, radius, vd, "fill", facefix.ROUNDS["normal"])
    f1 = facts(nv, head.vertices)
    assert f1["ring"] > f0["ring"] * 0.3 and f1["mouth"] > f0["mouth"] * 0.3, (f0, f1)
    assert abs(f1["nose"] - f0["nose"]) < 0.02 * f0["nose"], (f0, f1)
    out = np.linalg.norm(head.vertices - c, axis=1) > radius
    assert np.array_equal(nv[out], np.asarray(head.vertices)[out]), "範圍外的點一個都不能動"
    assert st["moved"] > 100 and 0 < st["max"] < 1.0 and st["k"] >= 2 and st["roi_verts"] > st["moved"], st
    assert trimesh.Trimesh(nv, head.faces, process=False).is_watertight
    sm, _st = facefix.relax(head, c, radius, vd, "smooth", facefix.ROUNDS["normal"])
    assert facts(sm, head.vertices)["nose"] < 0.5 * f0["nose"], "整個磨平：鼻子會被壓平"
    # 面反了（法線朝內）：自動翻回來，還是填
    inv = trimesh.Trimesh(head.vertices, head.faces[:, ::-1], process=False)
    nv2, st2 = facefix.relax(inv, c, radius, vd, "fill", facefix.ROUNDS["normal"])
    assert st2["flipped"] and facts(nv2, head.vertices)["ring"] > f0["ring"] * 0.3
    # 沒有凹痕（光滑的球）→ 動 0 個、原封不動
    nv3, st3 = facefix.relax(sph, [0, 0, 1], 0.3, [0, 0, 1], "fill", 8)
    assert st3["moved"] == 0 and np.array_equal(nv3, sph.vertices)
    # 只動點的那一塊：另一個（沒連在一起的）球跟範圍重疊，也有凹痕，不能被動到
    other = head.copy()
    other.apply_translation([0, 0, 2 * 10.0 + 4.0])           # 擋在臉前面（像手）
    both = trimesh.util.concatenate([head, other])
    act, w = facefix.region(both, c, radius * 1.2, vd)
    assert len(act) and act.max() < len(head.vertices), "範圍只在點的那一塊"
    nv4, _ = facefix.relax(both, c, radius * 1.2, vd, "fill", 8)
    assert np.array_equal(nv4[len(head.vertices):], np.asarray(other.vertices))
    # 範圍太大
    old = facefix.ROI_MAX
    facefix.ROI_MAX = 500
    try:
        facefix.relax(head, c, radius, vd)
        raise AssertionError("範圍太大要擋")
    except facefix.FacefixError as e:
        assert "範圍太大，縮小一點" in str(e)
    finally:
        facefix.ROI_MAX = old
    # 範圍的圈：畫在點的地方
    im = render.render_view(head, 0, 0, 256)
    ov = np.asarray(facefix.ring_overlay(im, head, 0, 0, c, radius)).astype(int)
    red = (ov[..., 0] > 180) & (ov[..., 1] < 80) & (ov[..., 2] < 80)
    ys, xs = np.nonzero(red)
    assert red.sum() > 50 and abs(xs.mean() - 128) < 8 and abs(ys.mean() - 128) < 8, (red.sum(), xs.mean(), ys.mean())
    assert 2.0 <= facefix.closeup_zoom(head, radius) <= 8.0
    cn = facefix.normalise_centre(head, c)
    assert np.allclose(facefix.denormalise_centre(head, cn), c)


def test_closeup_and_detail_centre():
    """第六輪：render.closeup（以一點為中心放大）；detail_sheet(centre=…) 的右半邊放大那一點，不是頭頂。"""
    import render
    head, _f = _r6_head(sub=4)
    im = render.closeup(head, {"az": 0, "el": 0}, [0, 0, 10.0], zoom=5.0, size=200)
    a = np.asarray(im.convert("L")).astype(float)
    assert im.size == (200, 200) and (a < render.BG[0] - 20).mean() > 0.9, "放大五倍：整個畫面都是臉"
    p0, p1 = os.path.join(TMP, "r6det0.jpg"), os.path.join(TMP, "r6det1.jpg")
    render.detail_sheet(head, p0, {"az": 0, "el": 0}, size=200)
    render.detail_sheet(head, p1, {"az": 0, "el": 0}, size=200, centre=[0, -6.0, 8.0])
    s0, s1 = np.asarray(Image.open(p0).convert("L")), np.asarray(Image.open(p1).convert("L"))
    assert s0.shape == s1.shape == (200, 400)
    assert np.array_equal(s0[:, :180], s1[:, :180]), "左半邊一樣"
    assert np.abs(s0[:, 220:].astype(int) - s1[:, 220:].astype(int)).mean() > 2, "右半邊放大的地方不一樣"


def _r6_figure(head):
    """頭＋身體（分開的兩塊、都封閉）：最長邊約 70 mm，範圍 10 % ≈ 7 mm（跟原型一樣）。"""
    import trimesh
    body = trimesh.creation.box(extents=[18.0, 48.0, 12.0])
    body.apply_translation([0, -10.5 - 24.0, 0])
    return trimesh.util.concatenate([head, body])


def _ff_entry(app, mesh, name, preset="fine", photo=True):
    """把一個網格直接存成作品庫的一筆（單張、Hunyuan3D-2.1），評分的方向固定成正面（az 0、el 10）。"""
    d, meta = app.new_entry("single", "hunyuan21", None)
    if photo:
        import render
        render_photo = render.render_view(mesh, 0, 10, 300)
        a = np.asarray(render_photo.convert("L")) < render.BG[0] - 8
        im = render_photo.convert("RGBA")
        im.putalpha(Image.fromarray((a * 255).astype(np.uint8)))
        im.save(os.path.join(d, "cutout.png"))
        im.convert("RGB").save(os.path.join(d, "input.png"))
    meta["params"] = {"seed": 7, "preset": preset, "faces": 0, "faces_ui": 0}
    app.write_outputs(d, meta, mesh, app.print_opts(80, True, 0), 1.0, {"stages": {}})
    store.update_meta(app.OUT_DIR, meta["id"], score={"view": {"az": 0.0, "el": 10.0}, "total": 80.0, "sil": 80.0})
    return meta["id"]


def _ff_tap(app, gid, p3=(0.0, 0.0, 10.0)):
    """3D 的一點 → 768 px 正面圖上的位置（跟 app 一樣用手機預覽／主網格的相機）。"""
    import render
    d, meta, _ = app._detail(gid)
    v = app._facefix_view(meta)
    cam = app._ff_camera_mesh(d, meta)
    project = render._camera(np.asarray(cam.vertices), v["az"], v["el"], app.FACEFIX_FRONT)[0]
    x, y = project(np.asarray([p3], float))[0][:2]
    return [float(x), float(y)]


def test_facefix_app_and_jobs():
    """第六輪 A1（app）：正面圖（存起來）→ 點臉 → 範圍預覽 → 背景工作 facefix → 同一組的新一筆（fixed_from）、
    原本那筆不動（只記 facefix_last）、STL 重新產生而且跟原本不一樣、前後比較圖、細節圖放大點的地方；
    沒有要填的 → 不存新的；點到背景 → 中文提示；作品庫（gfacefix）→ 新的一筆被選起來；生成紀錄重跑；草稿不行。"""
    import gradio as gr
    import facefix
    app = _job_app("r6ff", secs=0.02)
    head, facts = _r6_head(sub=6)
    fig = _r6_figure(head)
    gid = _ff_entry(app, fig, "head")
    d0 = store.entry_dir(app.OUT_DIR, gid)
    m0 = store.read_meta(d0)
    assert app.can_facefix(m0)[0]
    front = app.facefix_front(gid)
    assert front and front.endswith("facefix-front.jpg") and Image.open(front).size == (768, 768)
    assert app.facefix_front(gid) == front
    tap = _ff_tap(app, gid)
    ov = app.facefix_preview(gid, tap, 7)
    assert ov.size == (768, 768)
    try:
        app.facefix_preview(gid, [3, 3], 7)
        raise AssertionError("點到背景要擋")
    except gr.Error as e:
        assert app.FACEFIX_MISS in str(e.message if hasattr(e, "message") else e)
    ex = app.entry_extras(gid)
    assert len(ex) == 45 and ex[5]["visible"] and not ex[11]["visible"] and not ex[13]["visible"], ex[5]
    stl0 = open(os.path.join(d0, m0["files"]["stl"][0]), "rb").read()
    out = app.submit_facefix(gid, tap, 15, "normal", "fill", 80, None)
    assert len(out) == 16
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j["kind"] == "facefix" and j["slot"] == "single" and j["status"] == "done", j.get("error")
    nid = j["entries"][0]
    dn = store.entry_dir(app.OUT_DIR, nid)
    mn = store.read_meta(dn)
    assert mn["fixed_from"] == gid and mn["group"] == (m0["group"] or gid) and mn["params"]["preset"] == "fine"
    ff = mn["facefix"]
    print("臉部修平各階段（秒）：%s，總共 %s" % (mn["metrics"]["stages_s"], ff.get("secs_total")))
    assert ff["from"] == gid and ff["mode"] == "fill" and ff["strength"] == "normal" and ff["radius_pct"] == 15
    assert ff["stats"]["moved"] > 100 and 0 < ff["stats"]["max_mm"] < 5 and not ff["repaired"], ff
    assert mn["files"]["facefix_compare"] and os.path.exists(os.path.join(dn, "facefix-compare.jpg"))
    assert not os.path.exists(os.path.join(dn, "facefix-before.jpg"))
    assert mn["result"]["watertight"] and mn["files"]["detail"]
    stl1 = open(os.path.join(dn, mn["files"]["stl"][0]), "rb").read()
    assert stl1 != stl0, "STL 要重新產生"
    import trimesh
    g1 = trimesh.load(os.path.join(dn, mn["files"]["glb"]), force="mesh", process=False)
    g0 = trimesh.load(os.path.join(d0, m0["files"]["glb"]), force="mesh", process=False)
    assert len(g1.vertices) == len(g0.vertices), "沒有修補（原本就封閉）：同一組頂點"
    fa, fb = facts(g0.vertices), facts(g1.vertices, g0.vertices)
    assert fb["ring"] > fa["ring"] * 0.3 and fb["mouth"] > fa["mouth"] * 0.3, ("真的填了", fa, fb)
    assert abs(fb["nose"] - fa["nose"]) < 0.02 * fa["nose"], (fa, fb)
    body = g0.vertices[:, 1] < -12
    assert body.any() and np.array_equal(g1.vertices[body], g0.vertices[body]), "身體不動"
    m0b = store.read_meta(d0)
    assert m0b["facefix_last"]["gid"] == nid and m0b["files"] == m0["files"] and m0b["params"] == m0["params"]
    assert open(os.path.join(d0, m0["files"]["stl"][0]), "rb").read() == stl0, "原本那筆不動"
    assert "修平 · " in app.caption(mn) and "臉部修平自" in app.detail_md(mn)
    rs = app.render_single()
    assert rs[10] == nid and "臉部修平" in rs[2], rs[10]
    ex = app.entry_extras(nid)
    assert not ex[9]["visible"] and ex[10]["value"].endswith("facefix-compare.jpg"), ex[9]
    assert "動了" in app.detail_md(mn) and "範圍 15 %" in app.facefix_md_line(mn)
    ex0 = app.entry_extras(gid)
    assert ex0[10]["visible"] and nid in ex0[9]["value"], "原本那筆：指到修平的那件、看得到前後比較"
    # 細節圖：放大點的地方（跟一般的「頭頂」不一樣）
    import render
    assert app.detail_centre(mn, g1) is not None and app.detail_centre(m0b, g1) is None
    # 沒有要填的（光滑的球）→ 不存新的
    ball = _ff_entry(app, trimesh.creation.icosphere(subdivisions=5, radius=10.0), "ball")
    n_before = len(store.list_entries(app.OUT_DIR))
    try:
        app.face_fix(ball, _ff_tap(app, ball), 7, "normal", "fill", 80)
        raise AssertionError("沒有凹痕要擋")
    except gr.Error as e:
        assert app.FACEFIX_NOTHING in str(e.message if hasattr(e, "message") else e)
    try:
        app.face_fix(ball, [2, 2], 7, "normal", "fill", 80)
        raise AssertionError("點到背景要擋")
    except gr.Error as e:
        assert app.FACEFIX_MISS in str(e.message if hasattr(e, "message") else e)
    assert len(store.list_entries(app.OUT_DIR)) == n_before
    # 作品庫（gfacefix）：整個磨平、強
    app.submit_gfacefix(gid, tap, 12, "strong", "smooth", 80)
    j2 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j2["kind"] == "gfacefix" and j2["status"] == "done", j2.get("error")
    g = app.render_gallery("x", "all", False, 60, None, None)
    assert g[5] == j2["entries"][0] and "臉部修平做好了" in g[8], (g[5], g[8])
    m2 = store.read_meta(store.entry_dir(app.OUT_DIR, j2["entries"][0]))
    assert m2["facefix"]["mode"] == "smooth" and m2["facefix"]["stats"]["rounds"] == facefix.ROUNDS["strong"]
    # 生成紀錄：重跑 → 再一筆
    app.history_cmd("rerun:%s|1" % j["id"])
    j3 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j3["kind"] == "facefix" and j3["status"] == "done" and j3["entries"] and j3["entries"][0] != nid
    # 修平過的那筆還可以再修平；草稿不行；沒點就按 → 中文
    assert app.can_facefix(mn)[0]
    assert not app.can_facefix(dict(m0, params={"preset": "draft"}))[0]
    try:
        app.submit_facefix(gid, None, 7, "normal", "fill", 80, None)
        raise AssertionError("沒點要擋")
    except gr.Error as e:
        assert "點一下臉" in str(e.message if hasattr(e, "message") else e)
    assert "facefix-front.jpg" in app.ZIP_SKIP


def test_reroll_ultra():
    """第六輪 A2：超細那筆的「換個種子再精修一次」→ 精修前那一筆用 種子 + 1 再精修（第三筆、同一組）；
    超細那筆本身還是不能再精修（A3）；精修前那筆刪掉 → 不顯示。"""
    import gradio as gr
    app = _ultra_app("r6reroll")
    gid = _ultra_src(app, faces=30000)
    _v, _f, _i, u1, _vd = app.refine_ultra(gid, 80, None)
    mu = store.read_meta(store.entry_dir(app.OUT_DIR, u1))
    assert mu["params"]["seed"] == 44 and mu["ultra"]["engine"] == "ultrashape" and not mu["ultra"]["reroll"]
    assert not app.can_ultra(mu)[0] and app.can_reroll(mu)[0]
    ex = app.entry_extras(u1)
    assert ex[11]["visible"] and app.REROLL_LINE in ex[12]["value"], ex[12]
    assert not app.entry_extras(gid)[11]["visible"], "精修前那筆沒有這個鈕"
    out = app.submit_reroll(u1, 80, None)
    assert len(out) == 16
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j["kind"] == "ultra" and j["status"] == "done" and j["args"]["gid"] == gid and j["args"]["seed"] == 45, \
        (j.get("error"), j["args"])
    assert j["title"].startswith("換個種子再精修")
    u2 = j["entries"][0]
    m2 = store.read_meta(store.entry_dir(app.OUT_DIR, u2))
    assert m2["refined_from"] == gid and m2["params"]["seed"] == 45 and m2["params"]["seed_from"] == 44
    assert m2["ultra"]["reroll"] and "換了種子（45）" in app.ultra_md_line(m2)
    group = [e for e in store.list_entries(app.OUT_DIR) if e.get("group") == (mu["group"])]
    assert len({e["id"] for e in group} | {gid}) >= 3, "三件都在同一組"
    # 作品庫：從第二件再換 → 種子 46
    app.submit_greroll(u2, 80)
    j2 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j2["kind"] == "gultra" and j2["status"] == "done" and j2["args"]["seed"] == 46, j2.get("error")
    try:
        app.submit_reroll(gid, 80, None)
        raise AssertionError("精修前那筆不能換種子")
    except gr.Error as e:
        assert "只有二次精修" in str(e.message if hasattr(e, "message") else e)
    try:
        app.refine_ultra(gid, 80, None, engine="nope")
        raise AssertionError("沒有的引擎")
    except gr.Error as e:
        assert "精修引擎" in str(e.message if hasattr(e, "message") else e)
    # 精修前那筆刪掉 → 不能換種子
    store.delete_entry(app.OUT_DIR, gid)
    assert not app.can_reroll(mu)[0] and not app.entry_extras(u1)[11]["visible"]


def test_refine_subject_px_line():
    """第六輪 A4：二次精修的說明多一句「精修會用到照片的多少」：主體 ≥ 870 px 不說；600–869 說照片再大一點；
    < 600 再加「偏小，臉容易做成凹痕」。"""
    app = _ultra_app("r6px")
    assert app.subject_px_line(900) == "" and app.subject_px_line(None) == ""
    s = app.subject_px_line(700)
    assert "700 px" in s and "870 px" in s and "偏小" not in s
    assert "偏小" in app.subject_px_line(500)
    gid = _ultra_src(app, faces=30000)
    d = store.entry_dir(app.OUT_DIR, gid)
    meta = store.read_meta(d)
    for side, want in ((1000, None), (700, "700 px"), (400, "偏小")):
        im = Image.new("RGBA", (side + 40, side + 40), (0, 0, 0, 0))
        im.paste((200, 100, 50, 255), (20, 20, 20 + side, 20 + side // 2))
        im.save(os.path.join(d, "cutout.png"))
        assert app.subject_px(d) == side
        plan = app.ultra_plan_md(meta)
        if want is None:
            assert "精修模型最多用到" not in plan, plan
        else:
            assert want in plan and "精修模型最多用到 870 px" in plan, plan


def _r6_face_img(w=200, h=200):
    """合成的臉：膚色的圓、兩個深色的眼睛、一張嘴、上面一排瀏海（碰到框的上緣）、外面透明。"""
    from PIL import ImageDraw
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    skin, dark = (236, 200, 170, 255), (40, 30, 30, 255)
    d.ellipse([10, 10, w - 10, h - 10], fill=skin)
    d.ellipse([60, 80, 80, 100], fill=dark)
    d.ellipse([120, 80, 140, 100], fill=dark)
    d.rectangle([80, 140, 120, 148], fill=(150, 40, 50, 255))
    d.rectangle([0, 0, w, 40], fill=(60, 40, 20, 255))        # 瀏海：碰到框的上緣
    return im, skin


def test_flatten_paint():
    """第六輪 A5：preprocess.flatten_paint：眼睛、嘴巴換成膚色（ΔE 6 以內），碰到框邊的瀏海不動；
    整片都是皮膚 → 原樣＋原因；開關打開時，精修拿到的是 cutout-refine.png、評分還是用 cutout.png。"""
    import cv2
    import preprocess as prep
    im, skin = _r6_face_img()
    box = (0, 0, 200, 200)
    out, frac, why = prep.flatten_paint(im, box)
    assert not why and 0 < frac < 0.5, (frac, why)
    a = np.asarray(out)

    def lab(rgb):          # OpenCV 的 8 位元 Lab → CIE Lab（L 0–100、a／b 以 0 為中心）
        L8, a8, b8 = cv2.cvtColor(np.uint8([[rgb[:3]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        return np.array([L8 * 100 / 255, a8 - 128, b8 - 128])
    ref = lab(skin)
    for (x, y) in ((70, 90), (130, 90), (100, 144)):
        de = np.linalg.norm(lab(a[y, x]) - ref)
        assert de < 6, (x, y, a[y, x], de)
    assert tuple(a[5, 100][:3]) == (60, 40, 20), "瀏海碰到框邊，不是被皮膚包住的，不能動"
    assert np.array_equal(a[..., 3], np.asarray(im)[..., 3]), "透明度不變"
    plain = Image.new("RGBA", (120, 120), skin)
    o2, f2, why2 = prep.flatten_paint(plain, (0, 0, 120, 120))
    assert f2 == 0 and why2 and np.array_equal(np.asarray(o2), np.asarray(plain))
    # app：開關打開 → 精修收到抹平的那張
    app = _ultra_app("r6flat")
    gid = _ultra_src(app, faces=30000)
    d = store.entry_dir(app.OUT_DIR, gid)
    big = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    big.paste(im, (100, 100))
    big.save(os.path.join(d, "cutout.png"))
    seen = []
    orig = app._run_refiner

    def spy(mesh_path, cut, *a, **k):
        seen.append(cut)
        return orig(mesh_path, cut, *a, **k)
    app._run_refiner = spy
    old = app.FLATTEN_PAINT_ON
    try:
        assert app.entry_extras(gid)[13]["visible"] is False, "開關關著：看不到勾選"
        app.FLATTEN_PAINT_ON = True
        assert app.entry_extras(gid)[13]["visible"] is True
        strip, md = app.flatten_preview(gid, [200, 190], 30)
        assert strip.size == (516, 256) and "抹掉" in md, md
        app.submit_ultra(gid, 80, None, True, [200, 190], 30)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
        assert j["status"] == "done" and "抹平" in j["title"], j.get("error")
        nid = j["entries"][0]
        dn = store.entry_dir(app.OUT_DIR, nid)
        mn = store.read_meta(dn)
        assert seen[-1] == os.path.join(dn, "cutout-refine.png"), seen
        assert mn["ultra"]["image"] == "flattened" and mn["files"]["refine_input"] == "cutout-refine.png"
        assert np.array_equal(np.asarray(Image.open(os.path.join(dn, "cutout.png"))), np.asarray(big)), \
            "評分用的 cutout.png 是原本的"
        assert not np.array_equal(np.asarray(Image.open(os.path.join(dn, "cutout-refine.png"))), np.asarray(big))
        assert "抹平臉上彩繪" in app.ultra_md_line(mn)
        try:
            app.submit_ultra(gid, 80, None, True, None, 30)
            raise AssertionError("勾了沒點要擋")
        except Exception as e:   # noqa: BLE001
            assert "點一下臉" in str(getattr(e, "message", e))
        # 關著：勾了也不理（照舊用 cutout.png）
        app.FLATTEN_PAINT_ON = False
        app.submit_ultra(gid, 80, None, True, [200, 190], 30)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
        assert j["status"] == "done" and seen[-1] == os.path.join(d, "cutout.png"), seen[-1]
    finally:
        app.FLATTEN_PAINT_ON = old
        app._run_refiner = orig


# ───────────────────────── 第七輪：同一個種子同一個結果、臉多試幾次 ─────────────────────────

_R7_SEEDING = r'''
import sys, types
sys.argv = ["w"]
import worker_refine as w
import numpy as np, torch, trimesh

def draws(seed, mesh):
    with w._seeded_numpy(seed):
        return (np.random.rand(50), np.random.rand(50, 1), np.random.default_rng().choice(1000, 40, replace=False),
                np.random.default_rng().random(5), w._sample_pointcloud(mesh, 200)[0].numpy(),
                w._sample_pointcloud(mesh, 200)[0].numpy())

same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(a, b))
mesh = trimesh.creation.icosphere(3)
orig = np.random.default_rng
np.random.seed(123)
before = np.random.get_state()
a, b = draws(0, mesh), draws(0, mesh)
after = np.random.get_state()
assert np.random.default_rng is orig, "離開之後要還原"
assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:], "全域亂數狀態要還原"
assert same(a, b), "兩次進去要一樣"
assert not np.array_equal(a[2][:5], a[3]) and not np.array_equal(a[4], a[5]), "同一次裡面的第二次抽樣要不一樣"
assert not np.array_equal(a[0], draws(1, mesh)[0]), "別的種子要不一樣"
with w._seeded_numpy(0):
    assert np.array_equal(np.random.default_rng(7).random(3), orig(7).random(3)), "有給種子的不動"
try:
    with w._seeded_numpy(0):
        raise KeyError("x")
except KeyError:
    pass
assert np.random.default_rng is orig, "中途出錯也要還原"

# 長得像 ultrashape.surface_loaders 的替身：三種沒有種子的亂數
mod = types.ModuleType("fake_surface_loaders")
exec("""
import numpy as np, torch, trimesh
def sample_pointcloud(mesh, num=200000):
    points, face_idx = mesh.sample(num, return_index=True)
    normals = mesh.face_normals[face_idx]
    return torch.from_numpy(points.astype(np.float32)), torch.from_numpy(normals.astype(np.float32))
class SharpEdgeSurfaceLoader:
    def __call__(self, path, normalize_scale=0.9999):
        mesh = trimesh.load(path, force="mesh", process=False)
        p, n = sample_pointcloud(mesh, num=3000)
        r = np.random.rand(3000)
        i = np.searchsorted(np.linspace(0, 1, len(mesh.vertices)), r)
        s = torch.from_numpy(mesh.vertices[i % len(mesh.vertices)].astype(np.float32))
        rng = np.random.default_rng()
        a = rng.choice(3000, 1000, replace=False)
        b = rng.choice(3000, 1000, replace=False)
        return torch.cat([p[a], s[b]])
""", mod.__dict__)
path = sys.stdin.read().strip()
mesh.export(path)
ld = mod.SharpEdgeSurfaceLoader()
assert not torch.equal(ld(path), ld(path)), "沒有固定之前：每次不一樣（這就是以前的問題）"
w._seed_loader(mod)
x, y = w._load_surface(ld, path, 0.99), w._load_surface(ld, path, 0.99)
assert torch.equal(x, y), "固定之後：同一個網格兩次一模一樣"
p, n = w._sample_pointcloud(mesh, 500)
assert p.shape == (500, 3) and n.shape == (500, 3) and p.dtype == n.dtype == torch.float32
assert abs(float(p.norm(dim=1).mean()) - 1) < 0.02 and float((p * n).sum(1).min()) > 0.9, "點在表面上、法線是那一面的"
try:
    w._seed_loader(types.ModuleType("empty"))
    raise AssertionError("上游沒有這個函式要說")
except RuntimeError as e:
    assert "sample_pointcloud" in str(e)
# 實驗 E3 的體素：頭的球裡面是 256 格、外面是 128 格 × 2、沒有重複、種子決定順序
pc = torch.from_numpy(np.asarray(trimesh.sample.sample_surface(mesh, 200000, seed=1)[0]).astype(np.float32)) * 0.9
head = {"c": [0, 0, 0.9], "r": 0.3}
v = w._head_fine(pc, head, 45, 10 ** 6)[0]
assert len(torch.unique(v, dim=0)) == len(v) and int(v.max()) < 256
far = v[(((v.float() + 1) / 128 - 1) - torch.tensor(head["c"])).norm(dim=1) > 0.35]
near = v[(((v.float() + .5) / 128 - 1) - torch.tensor(head["c"])).norm(dim=1) < 0.25]
assert len(far) and bool((far % 2 == 0).all()) and bool((near % 2 == 1).any())
plain = torch.unique(w._cells(pc, 128), dim=0)
assert len(v) > len(plain)
assert torch.equal(v, w._head_fine(pc, head, 45, 10 ** 6)[0]) and not torch.equal(v, w._head_fine(pc, head, 46, 10 ** 6)[0])
assert w._head_fine(pc, head, 45, 1000).shape == (1, 1000, 3)
print("SEEDING OK")
'''


def test_refine_seeded_sampling():
    """第七輪 §2.1：二次精修的表面取樣固定種子 → 同一個網格得到同一組點（以前每次都不一樣，種子等於沒用）。
    在另一個程序裡跑：worker_refine 一 import 就會把 stdout 改掉。"""
    import subprocess
    r = subprocess.run([sys.executable, "-c", _R7_SEEDING], cwd=POD, capture_output=True, text=True, timeout=120,
                       input=os.path.join(TMP, "r7-seed.ply"))
    assert r.returncode == 0 and "SEEDING OK" in r.stdout + r.stderr, (r.stdout + r.stderr)[-3000:]
    with open(os.path.join(POD, "worker_refine.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "_seed_loader(surface_loaders)" in src.split("def load_real", 1)[1].split("\ndef ", 1)[0], "載入時就要換掉"
    assert "_load_surface(loader" in src.split("def _surface_voxels", 1)[1].split("\ndef ", 1)[0]


def _r7_worker(**env):
    w = worker("refine", "worker_refine.py", env=dict({"IMG3D_FAKE_SECS": "0.05"}, **env))
    w.start()
    return w


def test_refine_worker_sample_decode():
    """第七輪 §2.2：sample 只存 latent 檔、decode 再解成網格（整個或一個方塊）；壞檔是乾淨的錯誤；OOM 照回報。"""
    import trimesh
    src = os.path.join(TMP, "r7-in.glb")
    trimesh.creation.icosphere(4).export(src)
    img = rgba_png(os.path.join(TMP, "r7-in.png"))
    lat = lambda s: os.path.join(TMP, "r7-%s.lat" % s)
    out = os.path.join(TMP, "r7-out.ply")

    def dec(seed, **kw):
        r = w.call("decode", latents=lat(seed), out=out, octree=kw.pop("octree", 1024), chunk=8000, **kw)
        return r, (trimesh.load(out, process=False) if not r.get("empty") else None)
    w = _r7_worker()
    try:
        w.call("load")
        for s in (45, 46):
            r = w.call("sample", image=img, mesh=src, seed=s, steps=30, num_latents=32768, scale=0.99, latents=lat(s))
            assert os.path.exists(lat(s)) and {"secs", "vram_peak_gb", "settings", "voxels", "voxels_sha",
                                               "tokens"} <= set(r) and r["settings"]["seed"] == s, r
        r, a = dec(45)
        assert abs(float(max(a.extents)) - 2 * 0.99) < 0.05 and r["actual"] == 1008 and r["n_faces_raw"] > 0
        assert not r["watertight_raw"]
        assert np.array_equal(dec(45)[1].vertices, a.vertices), "同一個檔案、同一個結果"
        assert not np.array_equal(dec(46)[1].vertices, a.vertices), "種子不一樣，結果不一樣"
        box = [-0.4, -0.4, 0.3, 0.4, 0.4, 1.0]
        r, m = dec(45, bounds=box, octree=448)
        assert len(m.faces) and (m.vertices >= np.array(box[:3]) - 1e-6).all() and (
            m.vertices <= np.array(box[3:]) + 1e-6).all(), m.bounds
        assert r["actual"] == 444 and r["watertight_raw"] is None
        r, m = dec(45, bounds=[-0.1, -0.1, -0.1, 0.1, 0.1, 0.1], octree=192)
        assert r["ok"] and r["empty"] is True and m is None, "方塊裡沒有表面不是錯誤"
        with open(lat("bad"), "wb") as fh:
            fh.write(b"\x00\x01nope")
        for name, kw in (("gone", {}), ("bad", {}), ("45", {"bounds": [0, 0, 0, 0, 1, 1]})):
            try:
                dec(name, **kw)
                raise AssertionError("%s 要是錯誤" % name)
            except gpu.WorkerError as e:
                assert not e.died and not e.oom and ("候選的資料檔" in str(e) or "bounds" in str(e)), e
        assert w.call("ping")["pong"], "壞檔之後背景程式還活著"
    finally:
        w.stop()
    w = _r7_worker(IMG3D_FAKE_REFINE_OOM="1")
    try:
        try:
            w.call("sample", image=img, mesh=src, seed=1, latents=lat("oom"))
            raise AssertionError("應該要 OOM")
        except gpu.WorkerError as e:
            assert e.oom and not e.died and not os.path.exists(lat("oom")), e
        r = w.call("sample", image=img, mesh=src, seed=1, num_latents=16384, latents=lat("oom"))
        assert r["settings"]["num_latents"] == 16384
    finally:
        w.stop()


def test_refine_run_unchanged():
    """第七輪：一般的二次精修（run）回傳的東西跟以前一樣，只多了 voxels、voxels_sha；形狀也跟以前一樣（跟種子無關）。"""
    import trimesh
    src = os.path.join(TMP, "r7-run.glb")
    trimesh.creation.icosphere(4).export(src)
    img = rgba_png(os.path.join(TMP, "r7-run.png"))
    w = _r7_worker()
    try:
        got = []
        for seed in (3, 4):
            out = os.path.join(TMP, "r7-run-%d.ply" % seed)
            r = w.call("run", image=img, mesh=src, out=out, seed=seed, steps=30, num_latents=32768, octree=1024, chunk=8000)
            assert set(r) - {"id"} == {"ok", "n_faces_raw", "watertight_raw", "secs", "vram_peak_gb", "settings", "fake",
                                       "voxels", "voxels_sha"}, sorted(r)
            assert r["settings"] == {"steps": 30, "num_latents": 32768, "octree": 1024, "chunk": 8000, "scale": 0.99,
                                     "seed": seed}
            got.append(trimesh.load(out, process=False).vertices)
        assert np.array_equal(got[0], got[1])
    finally:
        w.stop()


def _r7_head(seed, strap=False, blob=False):
    """合成的頭（半徑 1）：鼻子＋12 個跟種子有關的小起伏；strap = 前面橫一條、blob = 頭上長出一大塊（spec-round7 的原型）。"""
    import trimesh
    rng = np.random.default_rng(seed)
    m = trimesh.creation.icosphere(5, 1.0)
    n = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)

    def bump(c, s, a):
        c = np.asarray(c, float) / np.linalg.norm(c)
        return a * np.exp(-((n - c) ** 2).sum(1) / (2 * s * s))
    r = 1 + bump([0, -0.1, 1], 0.12, 0.16 + 0.03 * rng.standard_normal())
    for _ in range(12):
        r += bump(rng.standard_normal(3), 0.25, 0.02 * rng.standard_normal())
    parts = [trimesh.Trimesh(n * r[:, None], m.faces, process=False)]
    if strap:
        s = trimesh.creation.capsule(height=1.6, radius=0.09)
        s.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.6, [0, 0, 1]))
        s.apply_translation([0, 0.1, 1.02])
        parts.append(s)
    if blob:
        b = trimesh.creation.icosphere(3, 0.55)
        b.apply_translation([0.2, 0.75, 0.75])
        parts.append(b)
    return trimesh.util.concatenate(parts)


def _r7_scene():
    """頭（偏右）＋身體：回傳 (網格, 頭的中心, 頭的半徑)。正面朝 +Z、沒有對稱軸，照片的方向不會認錯。"""
    import trimesh
    head = _r7_head(1)
    head.apply_scale(0.55)
    head.apply_translation([0.35, 1.45, 0.1])
    body = trimesh.creation.box(extents=[1.3, 2.0, 0.6])
    for _ in range(4):
        body = body.subdivide()
    arm = trimesh.creation.box(extents=[0.9, 0.3, 0.3])
    arm.apply_translation([-0.9, 0.5, 0.0])
    return trimesh.util.concatenate([head, body, arm]), np.array([0.35, 1.45, 0.1]), 0.55


def _r7_photo(mesh, size=600, az=0, el=10):
    """模型從 (az, el) 看過去的「去背圖」＋把模型上的點變成照片像素的函式。"""
    import render
    ex = {}
    im = render.render_view(mesh, az, el, size, ss=1, extra=ex)
    a = np.where(np.isfinite(ex["depth"]), 255, 0).astype(np.uint8)
    im = im.convert("RGBA")
    im.putalpha(Image.fromarray(a))
    return im, lambda p: ex["project"](np.asarray([p], float))[0][:2]


def test_facepick_detect():
    """第七輪 §2.3：分類器檔案在、內容對、授權寫在裡面；物品的圖找不到臉；檔案壞了／不見了 → None、不會出錯；
    自己點：點在背景 → None、點在主體 → 要求的大小。（沒有「找得到」的測試：儲存庫不放人物照片，那是上顯卡的 GD。）"""
    import hashlib
    import re
    import facepick
    from PIL import ImageDraw
    with open(facepick.CASCADE, "rb") as fh:
        raw = fh.read()
    assert hashlib.sha256(raw).hexdigest() == facepick.CASCADE_SHA256 and b"The MIT License" in raw[:600]
    im = Image.new("RGBA", (600, 800), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([100, 250, 500, 600], fill=(60, 70, 90, 255))
    d.ellipse([220, 330, 380, 490], fill=(200, 200, 205, 255))
    d.ellipse([260, 370, 340, 450], fill=(20, 20, 30, 255))
    d.rectangle([130, 200, 210, 250], fill=(160, 60, 50, 255))
    assert facepick._cascade() is not None, "分類器要讀得進來"
    assert facepick.detect(im) is None
    old = facepick.CASCADE
    try:
        bad = os.path.join(TMP, "r7-cascade.xml")
        with open(bad, "wb") as fh:
            fh.write(raw.replace(b"stage", b"stagE", 1))
        for p in (bad, os.path.join(TMP, "r7-no-such.xml")):
            facepick.CASCADE = p
            assert facepick._cascade() is None and facepick.detect(im) is None
    finally:
        facepick.CASCADE = old
        facepick._CASCADE.update(path=None, obj=None)
    # 幾種大小要對得上：只有一種大小找到的不算；中心在背景的不算
    a = np.asarray(im)[..., 3]
    hit = [(768, (200., 300., 100., 100.)), (1024, (205., 303., 98., 98.)), (1024, (420., 400., 40., 40.))]
    assert facepick._agree(hit, a) == (202, 302, 99, 99), facepick._agree(hit, a)
    assert facepick._agree(hit[1:], a) is None
    assert facepick._agree([(768, (0., 0., 50., 50.)), (1024, (0., 0., 50., 50.))], a) is None
    # 自己點
    assert facepick.box_from_tap(im, 5, 5, 8) is None and facepick.box_from_tap(im, 900, 300, 8) is None
    x, y, w, h = facepick.box_from_tap(im, 300, 410, 10)
    assert w == h and abs(w - 40.1) <= 1 and abs(x + w / 2 - 300) <= 1 and abs(y + h / 2 - 410) <= 1, (x, y, w, h)
    assert abs(facepick.box_pct(im, (0, 0, 40, 40)) - 10) < 0.5
    # 部署：start.ps1 要把 pod\data 也傳上去（以前只傳 *.py、*.sh）
    with open(os.path.join(os.path.dirname(POD), "start.ps1"), encoding="utf-8-sig") as fh:
        st = fh.read()
    assert "Join-Path $src 'data'" in st and "$appDir/data/" in st and re.search(r"mkdir -p \$appDir/data", st)
    with open(os.path.join(os.path.dirname(POD), ".gitattributes"), encoding="utf-8") as fh:
        assert "pod/data/*.xml -text" in fh.read(), "Windows checkout 換行被改掉的話 sha256 就不對了"


def test_facepick_locate():
    """第七輪 §2.3：照片上的框 → 模型上的位置（頭偏一邊、從仰角 10° 看）；框在空的地方 → None。"""
    import facefix
    import facepick
    mesh, centre, rad = _r7_scene()
    im, to_px = _r7_photo(mesh, 1500)                      # 比 1024 大：會先縮小，位置要換算
    longest = float(max(mesh.extents))
    c2 = to_px(centre)
    from render import _camera
    r_px = abs(_camera(np.asarray(mesh.vertices), 0, 10, 1500)[0]([centre + [rad, 0, 0]])[0][0] - c2[0])
    box = (c2[0] - r_px, c2[1] - r_px, 2 * r_px, 2 * r_px)
    f = facepick.locate(mesh, im, {"az": 0, "el": 10}, box)
    assert f, "要找得到"
    got = np.asarray(f["centre"])
    # 找到的是臉的表面（頭中心正前方、沿著看的方向）；側向的偏差要很小，離頭中心大約一個半徑
    R = _camera(np.asarray(mesh.vertices), 0, 10, 100)[3]
    off = (got - centre) @ R.T
    assert np.hypot(off[0], off[1]) < 0.05 * longest and 0.8 * rad < off[2] < 1.35 * rad, (off, rad)
    assert abs(f["radius"] - 2 * rad) < 0.3 * 2 * rad, (f["radius"], rad)     # 半徑 = 框的邊長（這裡框 = 整個頭）
    assert np.allclose(facefix.denormalise_centre(mesh, f["centre_n"]), got)
    assert abs(f["radius_n"] * longest - f["radius"]) < 1e-9 and f["iou"] > 0.9
    assert facepick.locate(mesh, im, {"az": 0, "el": 10}, (20, 20, 60, 60)) is None, "空的地方"
    assert facepick.locate(mesh, Image.new("RGBA", (64, 64), (0, 0, 0, 0)), None, box) is None, "全透明"


def test_facepick_frames():
    """第七輪 §2.3：解碼器的格數、輸出縮了一點的還原、只解頭的方塊。"""
    import facepick
    import trimesh
    assert [facepick.actual_res(o) for o in (1024, 512, 256)] == [1008, 504, 252]
    assert [facepick.actual_res(o) for o in (192, 320, 448)] == [190, 316, 444]
    m = trimesh.creation.box(extents=[2.0, 3.0, 1.0])
    m.apply_translation([5.0, -2.0, 1.0])
    bc, k = facepick.us_frame(m)
    us = (np.asarray(m.vertices) - bc) * k
    assert abs(us.max() - 0.99) < 1e-9 and np.allclose(facepick.to_model(us, m), m.vertices)
    for bounds, octree in ((1.0, 1024), (1.0, 256), ([-0.99, 0.1, -0.5, 0.01, 1.0, 0.5], 512)):
        lo = np.full(3, -bounds) if np.isscalar(bounds) else np.asarray(bounds[:3])
        shrunk = lo + (us - lo) * facepick.actual_res(octree) / (octree + 1.0)      # 上游擷取表面時的縮法
        assert np.abs(facepick.to_model(facepick.fix_frame(shrunk, bounds, octree), m) - m.vertices).max() < 1e-6
    for centre, r in (((5.0, -0.6, 1.4), 0.3), ((6.0, -0.5, 1.5), 0.05), ((5.0, -2.0, 1.0), 2.0), ((5.0, -0.5, 1.0), 0.45)):
        b, o = facepick.head_bounds(m, {"centre": centre, "radius": r})
        b = np.asarray(b)
        side = b[3:] - b[:3]
        assert (b >= -1 - 1e-9).all() and (b <= 1 + 1e-9).all() and np.allclose(side, side[0]), b
        assert o % 64 == 0 and 192 <= o <= 512, o
        assert abs(side[0] / 2 - min(0.5, 1.6 * r * k)) < 1e-9
        if o < 512:
            assert o >= 1024 * side[0] / 2 - 1e-6, "每一格不能比整件用 1024 解的粗"


def test_render_frame():
    """第七輪：render_view(frame=(中心, 半邊)) 剛好框住那麼大；沒給 frame 就跟以前一模一樣。"""
    import hashlib
    import render
    import trimesh
    far = trimesh.creation.icosphere(2, 0.2)
    far.apply_translation([9.0, 0, 0])                    # 畫面的大小不受其他東西影響
    s = trimesh.creation.icosphere(5, 0.7)
    s.apply_translation([1.0, 2.0, 3.0])
    m = trimesh.util.concatenate([s, far])
    for az, el in ((0, 0), (35, 20)):
        ex = {}
        im = render.render_view(m, az, el, 200, ss=1, extra=ex, frame=([1.0, 2.0, 3.0], 0.7))
        ys, xs = np.nonzero(np.isfinite(ex["depth"]))
        assert im.size == (200, 200) and xs.min() <= 2 and ys.min() <= 2 and xs.max() >= 197 and ys.max() >= 197
        assert abs(np.nanmax(np.where(np.isfinite(ex["depth"]), ex["depth"], np.nan)) * ex["unit"] - 0.7) < 0.01
        assert not np.isfinite(ex["depth"][0, 0]), "角落是空的"
    a = render.render_view(m, 35, 20, 160)
    b = render.render_view(m, 35, 20, 160, frame=None)
    assert hashlib.sha1(a.tobytes()).hexdigest() == hashlib.sha1(b.tobytes()).hexdigest()
    p0, c, r, _R = render._camera(np.asarray(m.vertices, float), 35, 20, 160)
    v = np.asarray(m.vertices, float)
    assert np.allclose(c, (v.min(0) + v.max(0)) / 2) and abs(r - np.linalg.norm(v - c, axis=1).max()) < 1e-12


def test_facepick_consensus():
    """第七輪 §1.5：四個正常的頭＋一個長出一大塊的 → 那個跟大家差最多；距離對稱、自己跟自己 0；並排圖的大小、記號。"""
    import facepick
    face = {"centre": [0, 0, 1.0], "radius": 0.8, "az": 0, "el": 10}
    got = [facepick.tiles(m, face) for m in [_r7_head(i) for i in (1, 2, 3, 4)] + [_r7_head(6, blob=True)]]
    depths = [d for _im, d in got]
    assert all(im.size == (384, 384) for im, _d in got) and all(d.shape == (160, 160) for d in depths)
    assert abs(np.nanmax(depths[0])) < 0.5, "單位是頭的半徑、臉的中心大約 0"
    c = facepick.consensus(depths)
    assert int(np.argmax(c)) == 4 and c[4] > 1.5 * max(c[:4]), c
    assert facepick.dist(depths[0], depths[0]) == 0.0
    assert facepick.dist(depths[0], depths[4]) == facepick.dist(depths[4], depths[0]) > 0
    assert facepick.consensus(depths[:1]) == [0.0] and facepick.consensus([]) == []
    empty = np.full((160, 160), np.nan)
    assert facepick.dist(empty, empty) == 0.0 and abs(facepick.dist(empty, np.zeros((160, 160))) - 0.35) < 1e-9
    paths = []
    for i, (im, _d) in enumerate(got[:3]):
        paths.append(os.path.join(TMP, "r7-tile%d.jpg" % i))
        im.save(paths[-1], quality=90)
    out = os.path.join(TMP, "r7-strip.jpg")
    facepick.strip(paths[:2] + [None], 1, out, bad=(0,))
    a = np.asarray(Image.open(out).convert("RGB")).astype(int)
    assert a.shape == (384, 3 * 384 + 2 * 4, 3), a.shape
    blue = (a[..., 2] > 180) & (a[..., 0] < 90)
    red = (a[..., 0] > 180) & (a[..., 1] < 90) & (a[..., 2] < 90)
    t = 384 + 4
    assert blue[:, t:t + 384].sum() > 4000 and blue[:, :384].sum() < 50, "藍框在第 2 個"
    assert red[:, :384].sum() > 800 and red[:, t:].sum() < 50, "紅線在第 1 個"
    assert np.abs(a[200, 2 * t + 200] - [200, 200, 204]).max() < 6, "沒有圖的那格是灰的"


def _r7_app(name, faces=30000):
    """app＋一件精細的（種子 44）＋照片上的一個框＋數背景程式收到幾個指令的清單。"""
    import facepick
    app = _ultra_app(name)
    gid = _ultra_src(app, faces=faces)
    d = store.entry_dir(app.OUT_DIR, gid)
    cut = Image.open(os.path.join(d, "cutout.png")).convert("RGBA")
    ys, xs = np.nonzero(np.asarray(cut)[..., 3] > 127)
    y = int(ys.min() + 0.3 * (ys.max() - ys.min()))
    x = int(np.median(xs[ys == y]))
    box = facepick.box_from_tap(cut, x, y, 20)
    assert box, "測試的框要點在主體上"
    w = app.ARB.workers["refine"]
    calls = []
    orig = type(w).call

    def spy(cmd, *a, **k):
        if cmd in ("run", "sample", "decode"):
            calls.append((cmd, k))
        return orig(w, cmd, *a, **k)
    w.call = spy
    return app, gid, box, calls


def _kinds(calls):
    return {"run": sum(c == "run" for c, _k in calls), "sample": sum(c == "sample" for c, _k in calls),
            "full": sum(c == "decode" and k["octree"] >= 768 for c, k in calls),
            "small": sum(c == "decode" and k["octree"] < 768 for c, k in calls)}


def _meta(app, gid):
    return store.read_meta(store.entry_dir(app.OUT_DIR, gid))


def _msg(e):
    return str(e.message if hasattr(e, "message") else e)


def test_refine_faces_basic():
    """第七輪 §2.6：三個種子只取樣、只看頭，一個做成完整的 → 作品庫只多一件；候選、並排圖、時間都記下來。"""
    import facepick
    app, gid, box, calls = _r7_app("r7basic")
    n0 = len(store.list_entries(app.OUT_DIR))
    seen = []
    view, files, info, nid, verdict = app.refine_faces(gid, 80, lambda f, desc="": seen.append((f, desc)), tries=3, box=box)
    assert _kinds(calls) == {"run": 0, "sample": 3, "full": 1, "small": 6}, _kinds(calls)
    assert len(store.list_entries(app.OUT_DIR)) == n0 + 1 and verdict == "better", info
    m, src = _meta(app, nid), _meta(app, gid)
    fc = m["ultra"]["face"]
    assert fc["n"] == 3 and fc["index"] == 0 and fc["picked"] == 44 and fc["by"] == "default" and len(fc["cands"]) == 3
    assert [c["seed"] for c in fc["cands"]] == [44, 45, 46]
    assert all(c["ok"] and not c["error"] and set(c["drift"]) == {"new", "lost", "max"} and c["consensus"] is not None
               for c in fc["cands"]), fc["cands"]
    rd = app.face_run_dir(fc["run"])
    have = sorted(os.listdir(rd))
    assert [x for x in have if x.endswith(".lat")] == ["cand-%d.lat" % s for s in (44, 45, 46)], have
    assert sum(x.endswith(".jpg") for x in have) == 3 and sum(x.endswith(".npy") for x in have) == 3, have
    assert not [x for x in have if x.endswith((".ply", ".tmp"))], have
    run = app.face_run(fc["run"])
    assert run["from"] == gid and run["results"] == {"44": nid} and run["face"]["by"] == "tap"
    im = Image.open(os.path.join(store.entry_dir(app.OUT_DIR, nid), m["files"]["face_cands"]))
    assert im.size == (3 * facepick.TILE + 2 * facepick.GAP, facepick.TILE)
    assert m["face"]["centre_n"] and m["face"]["run"] == fc["run"] and app.detail_centre(m, app.load_glb(
        os.path.join(store.entry_dir(app.OUT_DIR, nid), m["files"]["glb"]))) is not None
    u = m["ultra"]
    assert all(u.get(k) is not None for k in ("secs_sample", "secs_prev", "secs_decode", "secs_post", "secs_total")), u
    assert u["settings"]["num_latents"] == 32768 and u["settings"]["octree"] == 1024 and u["voxels_sha"] == "fake"
    assert src["face_run"] == fc["run"] and src["ultra_last"]["gid"] == nid and "face" not in src
    assert "臉試了 3 次，用的是第 1 個（種子 44）" in app.ultra_md_line(m)
    assert "臉試了 3 次，這一件用的是第 1 個" in info and "改用這個臉" in info
    assert any("第 2／3 個臉" in t for _f, t in seen) and all(0 <= f <= 1 for f, _t in seen)
    fs = [f for f, _t in seen]
    assert max(b - a for a, b in zip(fs[1:], fs)) < 0.06, "進度不要往回跳"
    left = os.listdir(store.entry_dir(app.OUT_DIR, nid))
    assert "src-detail.tmp.jpg" not in left and "refine-raw.ply" not in left, left
    # 候選的圖真的不一樣、但是同一個相機
    a, b = (np.asarray(Image.open(os.path.join(rd, "cand-%d.jpg" % s))).astype(int) for s in (44, 45))
    assert a.shape == b.shape and np.abs(a - b).mean() > 0.2
    # 換個種子再精修：跳過這三個已經算過的種子
    assert app._reroll_check(nid)[1] == 47
    # 一次的時間不算進「二次精修要多久」
    assert app.ultra_typical()[1] == 0 and app.face_typical()["runs"] == 1


def test_refine_faces_guard_and_fallback():
    """第七輪：做成完整的才發現跑掉 → 自動換下一個候選（只解碼）；FACE_HEAD_GUARD（出貨是開的）→ 一開始就不用那一個；
    全部都跑掉 → 只做一件、原本那件留在畫面上，但是還是可以換別的臉。"""
    app, gid, box, calls = _r7_app("r7guard")
    old = app.FACE_HEAD_GUARD
    try:
        app.FACE_HEAD_GUARD = False
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44")
        n0 = len(store.list_entries(app.OUT_DIR))
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=2, box=box)
        m = _meta(app, nid)
        fc = m["ultra"]["face"]
        assert verdict == "better" and fc["by"] == "fallback" and fc["index"] == 1 and not m["candidate"], fc
        assert "第 1 個臉做成完整的之後量到跑掉了，自動改用第 2 個" in info and "用的是第 2 個" in info
        assert len(store.list_entries(app.OUT_DIR)) == n0 + 2 and _kinds(calls)["full"] == 2 and _kinds(calls)["sample"] == 2
        first = _meta(app, app.face_run(fc["run"])["results"]["44"])
        assert first["candidate"] and first["ultra"]["verdict"] == "worse" and not first["ultra"]["face"]["cands"][0]["ok"]
        assert _meta(app, gid)["ultra_last"]["gid"] == nid
        a = np.asarray(Image.open(os.path.join(store.entry_dir(app.OUT_DIR, nid), "face-cands.jpg"))).astype(int)
        red = (a[..., 0] > 180) & (a[..., 1] < 90) & (a[..., 2] < 90)
        assert red[:, :384].sum() > 800 and red[:, 388:].sum() < 50, "跑掉的那個畫紅線"
        # 先量粗的整體就排除
        app.FACE_HEAD_GUARD = True
        calls.clear()
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=2, box=box)
        fc = _meta(app, nid)["ultra"]["face"]
        assert verdict == "better" and fc["index"] == 1 and fc["by"] == "default" and not fc["cands"][0]["ok"], fc
        assert len(store.list_entries(app.OUT_DIR)) == n0 + 3 and _kinds(calls)["full"] == 1
        # 全部都跑掉（多算兩個也一樣）→ 停下來，不會一直算
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44,45,46,47,48")
        n1 = len(store.list_entries(app.OUT_DIR))
        out = app.uface_current(gid, 80, 2, box)
        assert out[3] == gid and "原本那件" in out[2] and len(store.list_entries(app.OUT_DIR)) == n1 + 1
        src = _meta(app, gid)
        assert src["ultra_last"]["verdict"] == "worse"
        ex = app.entry_extras(gid)
        assert ex[22]["visible"] and ex[23]["visible"] and len(ex[23]["choices"]) == 4, "畫面留在原本那件，還是可以換臉"
    finally:
        app.FACE_HEAD_GUARD = old
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)


def test_face_head_drift():
    """只量頭：眼睛前面多一條帶子，整件一起量幾乎看不出來，只量頭很清楚；正常的細節變化、方塊外面的東西不算。"""
    import facepick
    import score
    import trimesh
    body = trimesh.creation.capsule(height=3.0, radius=0.7, count=[48, 48])
    body.apply_translation([0, -2.2, 0])
    head = trimesh.creation.icosphere(5, 0.3)
    src = trimesh.util.concatenate([body, head])
    face = {"centre": [0.0, 0.0, 0.3], "radius": 0.3}
    fine = head.copy()
    fine.vertices += 0.012 * np.sin(30 * fine.vertices[:, [1, 2, 0]])
    good = facepick.head_drift(fine, src, face)
    assert good["new"] == 0 and good["lost"] == 0, good
    strap = trimesh.creation.box([0.5, 0.06, 0.03])
    strap.apply_translation([0, 0.05, 0.48])
    bad = facepick.head_drift(trimesh.util.concatenate([fine, strap]), src, face)
    assert bad["new"] > 0.02 and bad["max"] > 0.4, bad
    whole = score.drift(src, trimesh.util.concatenate([body, fine, strap]))
    assert whole["new"] < bad["new"] / 5, (whole, bad)
    v, f = np.asarray(fine.vertices), np.asarray(fine.faces)
    hole = trimesh.Trimesh(v, f[~((v[f].mean(1)[:, 2] > 0.1) & (v[f].mean(1)[:, 0] > -0.05))], process=False)
    assert facepick.head_drift(hole, src, face)["lost"] > 0.02, "臉少一塊也要抓到"


def test_refine_faces_single_and_extra():
    """選 1 次：好的 → 只取樣一次、沒有「換臉」；壞掉 → 自動換種子重算到有一個好的為止（最多多 FACE_EXTRA 個）。"""
    import facepick
    app, gid, box, calls = _r7_app("r7one")
    try:
        seen = []
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=1, box=box)
        m = _meta(app, nid)
        assert verdict == "better" and _kinds(calls) == {"run": 0, "sample": 1, "full": 1, "small": 2}, _kinds(calls)
        assert m["ultra"]["face"]["n"] == 1 and "改用這個臉" not in info and "壞掉" not in info, info
        assert app.face_choices(m)[0] == [] and app.pick_plan_md(*app.face_choices(m)[:2]) == ""
        calls.clear()
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44,45")
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, lambda f, desc="": seen.append((f, desc)), tries=1, box=box)
        fc = _meta(app, nid)["ultra"]["face"]
        assert verdict == "better" and fc["n"] == 3 and fc["picked"] == 46 and fc["index"] == 2, fc
        assert _kinds(calls)["sample"] == 3 and _kinds(calls)["full"] == 1, "壞掉的不用做成完整的"
        assert [c["ok"] for c in fc["cands"]] == [False, False, True], fc["cands"]
        assert "第 1、2 個壞掉了" in info and any("再多算一個（第 3 個）" in t for _p, t in seen), info
        fs = [f for f, _t in seen]
        assert all(0 <= f <= 1 for f in fs) and max(b - a for a, b in zip(fs[1:], fs)) < 0.06, "進度不要往回跳"
        calls.clear()
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS="44,45,46,47")
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=1, box=box)
        assert _kinds(calls)["sample"] == 1 + app.FACE_EXTRA and verdict == "worse" and "全部都壞掉" in info
        assert "壞掉才重算" not in app.face_plan_md(_meta(app, gid), 3) and "只算 1 次" in app.face_plan_md(_meta(app, gid), 1)
        # 整件量不出來、只有頭量得到的（眼睛前面的帶子）→ 一樣不用它
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)
        real, n = facepick.head_drift, []

        def strap(*a, **k):
            n.append(1)
            return {"new": 0.067, "lost": 0.0, "max": 1.28} if len(n) == 1 else real(*a, **k)
        facepick.head_drift = strap
        try:
            _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=1, box=box)
        finally:
            facepick.head_drift = real
        fc = _meta(app, nid)["ultra"]["face"]
        assert verdict == "better" and [c["ok"] for c in fc["cands"]] == [False, True] and fc["index"] == 1, fc
        assert fc["cands"][0]["drift"]["new"] <= app._face_limit() and "第 1 個壞掉了" in info
        # 好的候選在粗的整體上「不見了」0.64 %（細的東西粗格子解不出來）不能算壞
        ok = {"lat": "x", "drift": {"new": 0.0, "lost": 0.0064, "max": 0.04}, "head": {"new": 0.0, "lost": 0.0, "max": 0.1}}
        assert app._face_ok(ok) and not app._face_ok(dict(ok, head={"new": 0.067, "lost": 0.0, "max": 1.2}))
    finally:
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)


def test_refine_faces_auto_pick_flag():
    """第七輪：自動挑（FACE_AUTO_PICK）出貨是關的 → 用第一個；打開 → 用跟大家最像的那個。所有實驗的開關出貨都是關的。"""
    import facepick
    app, gid, box, calls = _r7_app("r7auto")
    assert (app.FACE_DETECT_ON, app.FACE_AUTO_PICK, app.HEAD_FINE_ON) == (False,) * 3 and app.FACE_HEAD_GUARD
    assert app.FACE_STEPS is None and app.FACE_GUIDANCE is None
    cs = [{"lat": "x", "drift": None, "consensus": v} for v in (0.3, 0.1, 0.2)]
    assert app.pick_default(cs) == 0 and app.pick_default([dict(cs[0], lat=None), cs[1]]) == 1
    assert app.pick_default([dict(c, lat=None) for c in cs]) is None and app.pick_default([]) is None
    orig = facepick.consensus
    facepick.consensus = lambda depths: [0.3, 0.1, 0.2][:len(depths)]
    try:
        app.FACE_AUTO_PICK = True
        assert app.pick_order(cs) == ([1, 2, 0], "auto") and app.pick_order(cs[:2]) == ([0, 1], "default")
        nid = app.refine_faces(gid, 80, None, tries=3, box=box)[3]
        fc = _meta(app, nid)["ultra"]["face"]
        assert fc["index"] == 1 and fc["by"] == "auto" and fc["picked"] == 45, fc
        assert _meta(app, nid)["params"]["seed_from"] == 44
        assert "最像" in app.face_plan_md(_meta(app, gid), 3) and "由你挑" not in app.face_plan_md(_meta(app, gid), 3)
        # 其他實驗的設定真的會送到背景程式
        app.FACE_AUTO_PICK = False
        app.FACE_STEPS, app.FACE_GUIDANCE, app.HEAD_FINE_ON = 50, 3.0, True
        calls.clear()
        nid = app.refine_faces(gid, 80, None, tries=2, box=box)[3]
        k = [k for c, k in calls if c == "sample"][0]
        assert k["steps"] == 50 and k["guidance"] == 3.0 and k["head_fine"] and k["head"]["r"] > 0 and len(k["head"]["c"]) == 3
        assert _meta(app, nid)["ultra"]["settings"]["steps"] == 50 and _meta(app, nid)["ultra"]["face"]["index"] == 0
    finally:
        facepick.consensus = orig
        app.FACE_AUTO_PICK, app.FACE_STEPS, app.FACE_GUIDANCE, app.HEAD_FINE_ON = False, None, None, False


def test_face_pick_job():
    """第七輪：「改用這個臉」→ 從留著的資料做成完整的一件，不重新取樣；再按一次 → 直接給那一件；
    資料清掉了 → 說清楚；候選超過期限才清、小圖和 run.json 留著；Telegram 多傳一張並排圖。"""
    import gradio as gr
    app, gid, box, calls = _r7_app("r7pick")

    class Note(object):
        enabled, base_url, sent = True, "", []

        def send(self, text, photo=None, button=None, wait=False):
            Note.sent.append((text, photo))
    old_note, old_min = app.NOTE, app._min_secs
    app.NOTE, app._min_secs = Note(), lambda: 0.0
    try:
        app.submit_ultra(gid, 80, None, False, None, None, True, box, 3, 20)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 180)
        assert j["kind"] == "uface" and j["slot"] == "single" and j["status"] == "done", j.get("error")
        assert j["title"].startswith("二次精修（臉試 3 次）・") and j["title"].endswith("種子 44"), j["title"]
        nid = j["entries"][0]
        time.sleep(0.2)
        assert [p for _t, p in Note.sent if p and p.endswith("face-cands.jpg")], Note.sent
        assert _meta(app, gid)["face"] == {"v": 1, "by": "tap", "box": list(box), "pct": 20.0}
        rs = app.render_single()
        assert rs[10] == nid and "改用這個臉" in rs[2]
        ex = app.entry_extras(nid)
        assert len(ex) == 45 and not ex[15]["visible"] and ex[22]["value"].endswith("face-cands.jpg")
        assert ex[23]["choices"] == [("第 2 個（種子 45）", 1), ("第 3 個（種子 46）", 2)] and ex[23]["value"] == 1
        assert ex[24]["visible"] and "不用重算" in ex[25]["value"] and "候選留到 20" in ex[25]["value"], ex[25]
        calls.clear()
        out = app.submit_upick(nid, 2, 80, None)
        assert len(out) == 16
        j2 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
        assert j2["kind"] == "upick" and j2["status"] == "done" and "第 3 個臉" in j2["title"], j2.get("error")
        n2 = j2["entries"][0]
        m2 = _meta(app, n2)
        assert _kinds(calls) == {"run": 0, "sample": 0, "full": 1, "small": 0}, _kinds(calls)
        assert m2["ultra"]["face"]["by"] == "user" and m2["ultra"]["face"]["index"] == 2 and m2["params"]["seed"] == 46
        assert m2["refined_from"] == gid and m2["group"] == _meta(app, nid)["group"] and _meta(app, nid)["files"]["glb"]
        assert m2["ultra"].get("secs_sample") is None and m2["ultra"]["secs_decode"] is not None
        n_before = len(store.list_entries(app.OUT_DIR))
        calls.clear()
        _v, _f, info, again, _vd = app.face_pick(nid, 2, 80)
        assert again == n2 and not calls and len(store.list_entries(app.OUT_DIR)) == n_before and "已經做成完整的一件" in info
        # 作品庫的按鈕
        app.submit_gupick(nid, 1, 80)
        j3 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
        assert j3["kind"] == "gupick" and j3["status"] == "done", j3.get("error")
        g = app.render_gallery("x", "all", False, 60, None, None)
        assert g[5] == j3["entries"][0] and "換了臉的那一件做好了" in g[8], (g[5], g[8])
    finally:
        app.NOTE, app._min_secs = old_note, old_min
    for bad, want in (((nid, None), "先選"), ((nid, 9), "已經清掉"), ((gid, 1), "沒有臉的候選")):
        try:
            app.submit_upick(bad[0], bad[1], 80, None)
            raise AssertionError("要擋：%r" % (bad,))
        except gr.Error as e:
            assert want in _msg(e), _msg(e)
    # 清理：沒到期不動；days=0 → 只清 latent 和深度圖
    run = _meta(app, nid)["ultra"]["face"]["run"]
    rd = app.face_run_dir(run)
    assert app.face_cleanup(app.OUT_DIR, 14, log=lambda *a: None) == 0 and os.path.exists(os.path.join(rd, "cand-45.lat"))
    time.sleep(0.05)
    assert app.face_cleanup(app.OUT_DIR, 0, log=lambda *a: None) == 1
    left = os.listdir(rd)
    assert not [x for x in left if x.endswith((".lat", ".npy"))] and "run.json" in left and "cand-45.jpg" in left, left
    store.delete_entry(app.OUT_DIR, n2)
    try:
        app.face_pick(nid, 2, 80)
        raise AssertionError("資料清掉了要說")
    except gr.Error as e:
        assert "這個候選的資料已經清掉了（只留 14 天）" in _msg(e) and "換個種子再精修一次" in _msg(e)
    store.delete_entry(app.OUT_DIR, j3["entries"][0])
    ex = app.entry_extras(nid)
    assert not ex[23]["visible"] and not ex[24]["visible"] and "候選已經清掉了" in ex[25]["value"] and ex[22]["visible"]


def test_refine_faces_failures():
    """第七輪 §3：臉對不到模型上 → 照一般的做一次、說清楚；中間一個種子失敗 → 用做好的；第一個顯示記憶體不足 → 整批改省記憶體；
    怎樣都不夠 → 中文錯誤、作品庫沒有做一半的東西；頭解不出來 → 灰格子，還是可以用。"""
    import facepick
    import gradio as gr
    app, gid, box, calls = _r7_app("r7fail")
    w = app.ARB.workers["refine"]
    orig = facepick.locate
    facepick.locate = lambda *a, **k: None
    try:
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=3, box=box)
    finally:
        facepick.locate = orig
    assert verdict == "better" and _kinds(calls) == {"run": 1, "sample": 0, "full": 0, "small": 0} and app.FACE_NOT_FOUND in info
    assert "face" not in _meta(app, nid)["ultra"] and not os.path.exists(os.path.join(app.OUT_DIR, "_face"))
    spy = w.call

    def flaky(cmd, *a, **k):
        if cmd == "sample" and k["seed"] == 45:
            raise gpu.WorkerError("假的錯誤")
        if cmd == "decode" and k.get("bounds") and "cand-46" in k["latents"]:
            raise gpu.WorkerError("頭解不出來")
        return spy(cmd, *a, **k)
    w.call = flaky
    try:
        _v, _f, info, nid, verdict = app.refine_faces(gid, 80, None, tries=3, box=box)
    finally:
        w.call = spy
    fc = _meta(app, nid)["ultra"]["face"]
    assert verdict == "better" and fc["index"] == 0 and "第 2 個沒算出來" in info, info
    assert fc["cands"][1]["error"] and not fc["cands"][1]["ok"] and fc["cands"][2]["ok"]
    assert fc["cands"][2]["consensus"] is None and app.face_run(fc["run"])["cands"][2]["tile"] is None
    assert app.entry_extras(nid)[23]["choices"] == [("第 3 個（種子 46）", 2)], "沒算出來的不能選，沒有圖的可以"
    # 顯示記憶體不足
    _worker_env(app, IMG3D_FAKE_REFINE_OOM=1)
    try:
        calls.clear()
        nid = app.refine_faces(gid, 80, None, tries=2, box=box)[3]
        m = _meta(app, nid)
        assert m["ultra"]["lowered"] == "oom" and m["params"]["num_latents"] == 16384 and m["params"]["octree"] == 768
        assert [k["num_latents"] for c, k in calls if c == "sample"] == [32768, 16384, 16384] and len(m["ultra"]["face"]["cands"]) == 2
        assert "省記憶體" in app.ultra_md_line(m)
        _worker_env(app, IMG3D_FAKE_REFINE_OOM=2)
        n0 = len(store.list_entries(app.OUT_DIR))
        try:
            app.refine_faces(gid, 80, None, tries=3, box=box)
            raise AssertionError("應該失敗")
        except gr.Error as e:
            assert "顯示記憶體不足" in _msg(e) and "原本那一件還在" in _msg(e)
        assert len(store.list_entries(app.OUT_DIR)) == n0
    finally:
        _worker_env(app, IMG3D_FAKE_REFINE_OOM=None)
    try:
        app.refine_faces(gid, 80, None, tries=3)
        raise AssertionError("沒有框要擋")
    except gr.Error as e:
        assert "先在照片上點一下臉的中間" in _msg(e)


def test_face_ui_plan_and_submit():
    """第七輪 §2.7：計畫（時間、價錢隨次數變多）、照片上點臉、送出；沒勾 → 跟以前一樣的工作；自動找臉關著就完全不碰分類器。"""
    import facepick
    import gradio as gr
    app, gid, box, calls = _r7_app("r7ui")
    m = _meta(app, gid)
    import prefs
    prefs.save(app.PREFS_PATH, {"price_usd_hr": 0.22})
    detect = facepick.detect
    seen = []
    facepick.detect = lambda im: seen.append(1) or tuple(box)
    queued = []
    acc = app._accepted
    app._accepted = lambda kind, title, args, files=None, extra=None: queued.append((kind, title, args, files, extra))
    try:
        plans = [app.face_plan_md(m, n) for n in (2, 3, 4)]
        assert "算 3 次" in plans[1] and "約 23 分鐘、約 US$0.08" in plans[1] and "時間是估的" in plans[1], plans[1]
        assert "約 4 分鐘，不用重算" in plans[1] and "由你挑" in plans[1]
        secs = [app.face_secs(n) for n in (2, 3, 4)]
        assert secs[0] < secs[1] < secs[2] and app.pick_secs() < secs[0]
        prefs.save(app.PREFS_PATH, {"price_usd_hr": 0})
        assert "US$" not in app.face_plan_md(m, 3) and app.face_plan_md(_meta(app, gid), "x") == app.face_plan_md(m, 3)
        # 關著：不自動找
        assert app.face_of(m) is None and not seen
        ex = app.entry_extras(gid)
        assert len(ex) == 45 and ex[15]["visible"] and ex[15]["value"] is False and not ex[16]["visible"] and not seen
        assert not ex[22]["visible"] and not ex[23]["visible"] and not ex[24]["visible"] and not ex[25]["visible"]
        o = app.face_open(gid, True, 3)
        assert o[0]["visible"] and o[1]["value"] is not None and o[2] is None and o[4] == "請在照片上點一下臉的中間。" and "臉多試" in o[5]
        assert not app.face_open(gid, False)[0]["visible"] and not seen
        # 點：背景 → 提示；主體 → 框；滑桿 → 中心不動
        im = o[1]["value"]
        cut = Image.open(os.path.join(store.entry_dir(app.OUT_DIR, gid), "cutout.png"))
        k = im.width / float(cut.width)
        _im, b, hint = app.face_place(gid, [2, 2], 20)
        assert b is None and hint == app.FACE_MISS
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        pic, b, hint = app.face_place(gid, [cx * k, cy * k], 20)
        assert max(abs(p - q) for p, q in zip(b, box)) <= 2 and "二次精修" in hint, (b, box)
        a = np.asarray(pic["value"]).astype(int)
        assert ((a[..., 0] > 180) & (a[..., 1] < 90) & (a[..., 2] < 90)).sum() > 200, "紅框"
        _im, b2 = app.face_resize(gid, b, 10)
        assert abs(b2[2] - b[2] / 2) <= 2 and abs(b2[0] + b2[2] / 2 - (b[0] + b[2] / 2)) <= 1
        assert app.face_resize(gid, None, 10)[1] is None
        # 送出：沒勾 → 跟以前一模一樣
        app.submit_ultra(gid, 80, None, False, None, 12, False, box, 3, 8)
        app.submit_gultra(gid, 80, False, None, 12, False, box, 3, 8)
        assert queued[0][0] == "ultra" and queued[0][2] == {"gid": gid, "longest_mm": 80} and queued[0][3] is None
        assert queued[0][1].startswith("二次精修（超細）") and queued[1][0] == "gultra" and queued[1][2] == {"gid": gid, "mm": 80}
        assert "face" not in _meta(app, gid)
        try:
            app.submit_ultra(gid, 80, None, False, None, 12, True, None, 3, 8)
            raise AssertionError("勾了沒點要擋")
        except gr.Error as e:
            assert "先在照片上點一下臉的中間" in _msg(e)
        app.submit_ultra(gid, 80, None, False, None, 12, True, box, 4, 20)
        app.submit_gultra(gid, 80, False, None, 12, True, box, 2, 20)
        assert queued[2][0] == "uface" and queued[2][2] == {"gid": gid, "longest_mm": 80, "tries": 4, "box": list(box)}
        assert queued[3][0] == "guface" and queued[3][2] == {"gid": gid, "mm": 80, "tries": 2, "box": list(box)}
        assert _meta(app, gid)["face"]["by"] == "tap"
        ex = app.entry_extras(gid)
        assert ex[15]["value"] is False, "自己點過的不預先勾"
        assert app.face_open(gid, True, 3)[2] == list(box), "下次打開框還在"
        # 打開自動找臉（實驗 GD 過了才會）：預先勾好、只找一次
        store.update_meta(app.OUT_DIR, gid, face=None)
        app.FACE_DETECT_ON = True
        ex = app.entry_extras(gid)
        assert ex[15]["value"] is True and ex[16]["visible"] and ex[18] == list(box) and len(seen) == 1
        app.entry_extras(gid)
        assert len(seen) == 1 and _meta(app, gid)["face"]["by"] == "auto"
        facepick.detect = lambda im: None
        store.update_meta(app.OUT_DIR, gid, face=None)
        ex = app.entry_extras(gid)
        assert ex[15]["value"] is False and "沒有自動找到臉" in app.face_open(gid, True, 3)[4]
        # 沒裝二次精修 → 全部看不到
        app.set_refiner(False)
        assert not app.entry_extras(gid)[15]["visible"] and app.face_plan_md(m, 3) == ""
    finally:
        app._accepted, facepick.detect, app.FACE_DETECT_ON = acc, detect, False
        app.set_refiner(True)


def test_no_face_path_untouched():
    """第七輪 §2.8：沒勾「臉多試幾次」→ 背景程式只收到一次 run、參數跟以前一樣；沒有 _face 資料夾、meta 沒有 face。"""
    app, gid, _box, calls = _r7_app("r7none")
    app.submit_ultra(gid, 80, None, False, None, 12, False, None, 3, 8)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j["kind"] == "ultra" and j["status"] == "done", j.get("error")
    assert _kinds(calls) == {"run": 1, "sample": 0, "full": 0, "small": 0}
    k = dict(calls[0][1])
    k.pop("on_progress")
    assert set(k) == {"timeout", "image", "mesh", "out", "seed", "steps", "num_latents", "octree", "chunk"} and k["seed"] == 44, k
    nid = j["entries"][0]
    m, src = _meta(app, nid), _meta(app, gid)
    assert "face" not in m and "face" not in m["ultra"] and "face_cands" not in m["files"]
    assert "face" not in src and "face_run" not in src and not os.path.exists(os.path.join(app.OUT_DIR, "_face"))
    ex = app.entry_extras(nid)
    assert len(ex) == 45 and not any(x["visible"] for x in (ex[15], ex[16], ex[22], ex[23], ex[24], ex[25]))
    assert app.detail_centre(m, None) is None and app.entry_extras(None)[15]["visible"] is False


# ───────────────────────── 第八輪：頭單獨重做 ─────────────────────────

def _r8_union(parts):
    import manifold3d as m3
    import trimesh
    ss = [m3.Manifold(m3.Mesh(np.asarray(p.vertices, np.float32), np.asarray(p.faces, np.uint32))) for p in parts]
    g = m3.Manifold.batch_boolean(ss, m3.OpType.Add).to_mesh()
    return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)


def _r8_head(nose=0.14, spikes=0.0, neck=True):
    """頭（半徑約 1，中心在原點）：鼻子、偏一邊的帽子、一段脖子。spikes：頭髮上的細紋（精修過的樣子）。"""
    import trimesh
    m = trimesh.creation.icosphere(5, 1.0)
    n = np.asarray(m.vertices)
    c = np.array([0, -0.1, 1.0]) / np.linalg.norm([0, -0.1, 1.0])
    r = 1 + nose * np.exp(-((n - c) ** 2).sum(1) / (2 * 0.12 ** 2))
    r = r + spikes * np.sin(18 * np.arctan2(n[:, 0], n[:, 2])) * (n[:, 1] < 0.8)
    parts = [trimesh.Trimesh(n * r[:, None], m.faces, process=False)]
    hat = trimesh.creation.cylinder(radius=0.9, height=0.35, sections=48)
    hat.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    hat.apply_transform(trimesh.transformations.rotation_matrix(0.25, [0, 0, 1]))
    hat.apply_translation([-0.3, 0.95, 0])
    parts.append(hat)
    if neck:
        k = trimesh.creation.cylinder(radius=0.38, height=1.0, sections=48)
        k.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        k.apply_translation([0, -1.05, -0.05])
        parts.append(k)
    return _r8_union(parts)


def _r8_figure():
    """身體＋很粗的頭（沒有鼻子）＋旁邊一根連著底座的直桿。臉在 (0.1, 2.3, …)、頭的半徑 0.32。"""
    import trimesh
    head = _r8_head(nose=0.0)
    head.apply_scale(0.32)
    head.apply_translation([0.1, 2.3, 0.0])
    body = trimesh.creation.box(extents=[0.9, 1.7, 0.45])
    body.apply_translation([0.1, 1.0, 0])
    base = trimesh.creation.box(extents=[2.2, 0.2, 1.0])
    base.apply_translation([0, 0.1, 0])
    rod = trimesh.creation.box(extents=[0.1, 2.9, 0.1])
    rod.apply_translation([-0.75, 1.5, 0])
    return _r8_union([head, body, base, rod])


def _r8_box(project, cx=0.1, cy=2.3, r=0.3):
    """臉的框（照片像素）：中心在臉、寬高約一張臉。"""
    x0, y0 = project([cx - r * 0.8, cy + r * 0.75, 0.3])
    x1, y1 = project([cx + r * 0.8, cy - r * 0.95, 0.3])
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def test_view_search_three_quarter_photo():
    """第九輪：斜拍的照片（椅子）——模型是轉正的，要找得到斜的角度，而且不能找到正後方（輪廓剛好左右相反）。"""
    import score
    import trimesh

    def box(size, at):
        b = trimesh.creation.box(size)
        b.apply_translation(at)
        return b
    chair = trimesh.util.concatenate([box((1, .1, 1), (0, 0, 0)), box((1, 1, .1), (0, .5, -.45)), box((.12, .5, .12), (.6, .3, -.3))]
                                     + [box((.1, .9, .1), (x, -.45, z)) for x in (-.45, .45) for z in (-.45, .45)])
    v, f = np.asarray(chair.vertices), np.asarray(chair.faces)
    raw = score.silhouette(v, f, 40, 14, size=256)
    tf = score.norm_tf(raw, 256)
    P = score.warp(raw, tf, 256)
    r = score.view_search(P, v, f, 0.0)
    assert r["searched"] and r["iou"] > 0.97 and abs(r["az"] - 40) <= 4 and abs(r["el"] - 14) <= 6, (r["az"], r["el"], r["iou"])


def test_small_face_tip():
    """第九輪：臉在照片裡太小 → 說明提醒可以頭單獨重做；夠大、換過頭的不提醒。"""
    import app
    base = {"id": "x", "mode": "single", "params": {}, "report": {}}
    for pct, head, want in ((14.7, None, True), (22.4, None, False), (14.7, {"from": "y"}, False)):
        m = dict(base, face_seen={"box": [1, 2, 3, 4], "pct": pct})
        if head:
            m["head"] = head
        assert ("頭單獨重做" in app.result_md(m)) == want, (pct, head)


def test_smooth_shading_keeps_creases():
    """第九輪：預覽的法線——球面上是平滑的（跟真的球法線幾乎一樣）、方塊的稜角還是一面一個方向；面數不變；算圖也用得到。"""
    import render
    import trimesh
    s = trimesh.creation.icosphere(subdivisions=3)
    n = render.corner_normals(np.asarray(s.vertices), np.asarray(s.faces))
    assert np.einsum("ijk,ijk->ij", n, s.vertices[s.faces]).min() > 0.999
    b = trimesh.creation.box()
    n = render.corner_normals(np.asarray(b.vertices), np.asarray(b.faces))
    assert np.allclose(n, b.face_normals[:, None], atol=1e-6)
    p = render.shaded(b)
    assert len(p.vertices) == 24 and len(p.faces) == 12 and len(render.shaded(s).vertices) == len(s.vertices)
    only = render.corner_normals(np.asarray(s.vertices), np.asarray(s.faces), [5, 9])
    assert np.allclose(only, render.corner_normals(np.asarray(s.vertices), np.asarray(s.faces))[[5, 9]])
    im = np.asarray(render.render_view(s, size=200, ss=1)).astype(int)[60:140, 60:140]
    assert np.abs(np.diff(im, axis=1)).max() <= 12, "球面不能看到三角形的邊"


def test_polish_keeps_edges():
    """第九輪：斜放的方塊加上階梯 → 磨完比較接近真的平面、角還在、照樣封閉、沒有翻面；不磨 = 原本那個；每個點有移動上限。"""
    import polish
    import trimesh
    from skimage import measure
    g = np.mgrid[-1:1:70j, -1:1:70j, -1:1:70j]
    r = trimesh.transformations.rotation_matrix(0.5, [1, 2, 3])[:3, :3]
    d = np.abs(np.einsum("ij,jxyz->ixyz", r, g)).max(0) - 0.55
    v, f, _n, _v = measure.marching_cubes(np.round(d * 40) / 40, 0.001)
    m = trimesh.Trimesh(v, f)

    def off(x):
        p = (x.vertices / 69 * 2 - 1) @ r.T
        return (np.abs(p).max(1) - 0.55).std(), np.linalg.norm(p, axis=1).max()
    assert polish.polish(m, "off")[0] is m
    last = off(m)[0]
    for level in ("light", "normal", "strong"):
        o, info = polish.polish(m, level)
        e, corner = off(o)
        assert o.is_watertight and len(o.faces) == len(m.faces) and e < last, (level, e, last, info)
        assert abs(corner - off(m)[1]) < 0.02, "角不能磨圓"
        assert np.linalg.norm(o.vertices - m.vertices, axis=1).max() <= polish.CAP * m.extents.max() * 1.0001
        assert (o.face_normals * m.face_normals).sum(1).min() >= -1e-6, "不能翻面"
        last = e


def test_headswap_melts_long_hair():
    """第九輪：一路往下連的長頭髮，新的比舊的偏一點 → 漸變接合：每一層只移動一點點（原本的接法在切口錯開一階）；
    切口以下是舊的、漸變以上是新的、照樣封閉。"""
    import headswap as hs
    import trimesh

    def fig(dx, low):
        ball = trimesh.creation.icosphere(4, 0.32)
        ball.apply_translation([0, 2.3, 0])
        neck = trimesh.creation.box(extents=[0.2, 0.8, 0.2])
        neck.apply_translation([0, 1.9, 0])
        hair = trimesh.creation.box(extents=[0.8, 2.3 - low, 0.12])
        hair.apply_translation([dx, (2.3 + low) / 2, -0.25 + dx])
        ps = [ball, neck, hair]
        if low < 1.5:
            b = trimesh.creation.box(extents=[0.9, 1.4, 0.45])
            b.apply_translation([0, 0.85, 0])
            ps.append(b)
        m = _r8_union(ps)
        return hs.solid(np.asarray(m.vertices) * 200, m.faces)
    body, head = fig(0.0, 0.6), fig(0.05, 1.5)
    v = hs.verts(head)
    lo, hh = v[:, 1].min(), np.ptp(v[:, 1])
    face = np.array([0, 460, 64.0])

    def back(solid_):                                       # 頭髮背面每 1 px 高度的 z
        g = solid_.to_mesh()
        m = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)
        assert m.is_watertight
        return np.array([m.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0]).vertices[:, 2].min()
                         for y in np.arange(lo - 5.3, lo + 0.3 * hh, 1.0)])
    hard, _i = hs.join(body, head, face, lambda *_a: None)
    soft, info = hs.join(body, head, face, lambda *_a: None, lo + 0.15 * hh)
    a, b = back(hard), back(soft)
    assert np.abs(np.diff(a)).max() > 8 and np.abs(np.diff(b)).max() < 2.5, (np.abs(np.diff(a)).max(), np.abs(np.diff(b)).max())
    assert abs(b[0] - a[0]) < 0.5 and abs(b[-1] - a[-1]) < 0.5 and info["melt"] and info["pieces"] == 1, (a[0], b[0], a[-1], b[-1], info)


def test_headswap_no_ledge_under_chin():
    """第十一輪：舊的下巴垂到切口下面（會被刪掉）→ 漸變那一段從脖子往外長成斜坡，不會在切口留一圈平台。"""
    import headswap as hs
    import trimesh

    def fig(chin, low, wide=0.2):
        ball = trimesh.creation.icosphere(4, 0.32)
        ball.apply_translation([0, 2.3, 0])
        neck = trimesh.creation.box(extents=[wide, 2.3 - low, wide])
        neck.apply_translation([0, (2.3 + low) / 2, 0])
        jaw = trimesh.creation.box(extents=[0.4, 2.3 - chin, 0.3])
        jaw.apply_translation([0, (2.3 + chin) / 2, 0.14])
        ps = [ball, neck, jaw]
        if low < 1.5:
            b = trimesh.creation.box(extents=[0.9, 1.0, 0.45])
            b.apply_translation([0, 0.65, 0])
            ps.append(b)
        m = _r8_union(ps)
        return hs.solid(np.asarray(m.vertices) * 200, m.faces)
    head = fig(1.9, 1.5, 0.36)                             # 新的脖子比舊的粗：舊的下巴才會變成懸空的一塊
    v = hs.verts(head)
    lo, hh = v[:, 1].min(), np.ptp(v[:, 1])
    cut = lo + hs.CUT * hh
    body = fig(cut / 200 - 0.03, 0.6)                       # 舊的下巴只比切口低一點點

    def step():                                             # 每往上 1 px，正面最多往外跳多少
        out, info = hs.join(body, head, np.array([0, 460, 64.0]), lambda *_a: None, lo + 0.15 * hh)
        g = out.to_mesh()
        m = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)
        assert m.is_watertight and info["tips"] == 1 and info["melt"] and info["pieces"] == 1, info
        return np.diff([m.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0]).vertices[:, 2].max()
                        for y in np.arange(cut - 4.3, cut + 0.2 * hh, 1.0)]).max()
    now, melt = step(), hs.melt
    hs.melt = lambda a, b, c, t, h, below=None: melt(a, b, c, t, h)          # 沒有限制斜度
    try:
        assert now < 3 and step() > 10, now
    finally:
        hs.melt = melt


def test_polish_keeps_texture():
    """第九輪：整面都是細紋（毛）→ keep_texture 時不磨、說明原因；光滑的東西照樣磨。"""
    import polish
    import trimesh
    ball = trimesh.creation.icosphere(subdivisions=5)
    rng = np.random.default_rng(1)
    fur = trimesh.Trimesh(ball.vertices * (1 + 0.004 * rng.random((len(ball.vertices), 1))), ball.faces, process=False)
    out, info = polish.polish(fur, "normal", keep_texture=True)
    assert out is fur and "毛" in info["skipped"], info
    assert polish.polish(fur, "normal")[0] is not fur
    out, info = polish.polish(ball, "normal", keep_texture=True)
    assert out is not ball and "skipped" not in info, info


def test_headswap_geometry():
    """第八輪（幾何）：裁頭（不要直桿、不要肩膀）→ 相機來回 → 換上新的頭：封閉、直桿和身體不動、新的鼻子在對的地方；
    不封閉、太小、位置不對 → 中文的 SwapError；精修過的頭髮＋原本的臉合在一起。"""
    import headswap as hs
    import trimesh
    fig = _r8_figure()
    assert fig.is_watertight
    photo, project = _r7_photo(fig, size=1200, el=0)
    box = _r8_box(project)
    im, off = hs.crop(photo, box)
    a = np.zeros((1200 + 400, 1200 + 400), bool)
    c = np.asarray(im)[..., 3] > 127
    a[off[1] + 200:off[1] + 200 + c.shape[0], off[0] + 200:off[0] + 200 + c.shape[1]] = c
    a = a[200:1400, 200:1400]
    rod = [int(t) for t in project([-0.75, 2.4, 0.05])]
    sh = [int(t) for t in project([-0.25, 1.75, 0.2])]
    assert np.asarray(photo)[rod[1], rod[0], 3] and not a[rod[1], rod[0]], "旁邊的直桿不要"
    assert np.asarray(photo)[sh[1], sh[0], 3] and not a[sh[1], sh[0]], "肩膀不要"
    top = [int(t) for t in project([0.0, 2.6, 0.0])]
    nk = [int(t) for t in project([0.1, 1.93, 0.1])]
    assert a[top[1], top[0]] and a[nk[1], nk[0]], "帽子和一小段脖子要在"
    cb = hs.camera(fig, photo, 0.0)
    p = np.array([[0.1, 2.3, 0.3], [-0.75, 0.5, 0.0]])
    q = hs.to_photo(p, cb)
    assert np.abs(q[:, :2] * [1, -1] - [project(t) for t in p]).max() < 8 and np.allclose(hs.to_model(q, cb), p)
    new = _r8_head(nose=0.2)
    new.apply_scale(0.7)                                   # 生成的頭自己的大小、位置
    new.apply_translation([0.3, -0.2, 0.5])
    ch = hs.camera(new, im, 0.0, 0.8, "頭")
    face = (box[0] + box[2] / 2, box[1] + box[3] / 2)
    logs = []
    out, info = hs.swap(fig, cb, new, ch, off, face, logs.append)
    assert out.is_watertight and info["pieces"] == 1, (info, logs)
    size = lambda m, lo, hi: m.vertices[((m.vertices > lo) & (m.vertices < hi)).all(1)]
    assert abs(size(out, [-0.85, 2.0, -1], [-0.65, 9, 1])[:, 1].max() - 2.95) < 1e-3, "直桿還在"
    assert np.allclose(out.bounds[0], fig.bounds[0], atol=1e-3) and np.allclose(out.bounds[1], fig.bounds[1], atol=2e-3)
    f0, f1 = (size(m, [0.02, 2.2, 0.2], [0.18, 2.36, 9])[:, 2].max() for m in (fig, out))
    assert f1 - f0 > 0.03, ("新的鼻子", f0, f1)
    w = size(out, [-0.4, 2.0, -1], [0.6, 2.9, 1])
    assert abs(np.ptp(w[:, 0]) - np.ptp(size(fig, [-0.4, 2.0, -1], [0.6, 2.9, 1])[:, 0])) < 0.04, "頭的大小照照片"
    assert abs(info["face"][0] - 0.1) < 0.05 and abs(info["face"][1] - 2.3) < 0.1, info

    def bad(fn, word):
        try:
            fn()
            raise AssertionError("要擋：%s" % word)
        except hs.SwapError as e:
            assert word in str(e), e
    hole = trimesh.Trimesh(fig.vertices, fig.faces[50:], process=False)
    bad(lambda: hs.swap(hole, cb, new, ch, off, face, logs.append), "封閉")
    bad(lambda: hs.swap(fig, cb, new, ch, (off[0] + 700, off[1]), face, logs.append), "疊在一起")
    bad(lambda: hs.crop(photo.resize((240, 240)), [int(t / 5) for t in box]), "太小")
    bad(lambda: hs.crop(photo, [5, 5, 60, 60]), "沒有東西")
    bad(lambda: hs.camera(trimesh.creation.box(extents=[3, 0.2, 0.2]), im, 0.0, 0.8, "頭"), "對不起來")
    # 精修過的：整體小 3 %、偏一點、頭髮有細紋、鼻子不見了 → 對回來以後，臉是原本的、頭髮是精修的
    fine = _r8_head(nose=0.0, spikes=0.012)
    fine.apply_scale(0.7 * 0.97)
    fine.apply_translation([0.31, -0.19, 0.49])
    T = hs.align(fine, new)
    assert abs(np.cbrt(np.linalg.det(T[:3, :3])) - 1 / 0.97) < 0.01, T
    fine.apply_transform(T)
    mix = hs.blend(new, fine, ch, (box[0] - off[0], box[1] - off[1], box[2], box[3]), logs.append)
    assert mix.is_watertight
    z = lambda m: size(m, [0.2, -0.35, 0], [0.4, -0.2, 9])[:, 2].max()
    assert abs(z(mix) - z(new)) < 0.01 < z(new) - z(fine), ("臉要用原本的", z(mix), z(new), z(fine))
    back = lambda m: np.linalg.norm((size(m, [-9, -0.35, -9], [9, -0.05, 0.35]) - [0.3, -0.2, 0.5])[:, [0, 2]], axis=1)
    assert back(mix).max() > back(new).max() + 0.003, "頭髮要用精修過的"


def _r8_app(name):
    app = _ultra_app(name)
    app.AVAILABLE = ["triposg", "hunyuan21"]
    fig = _r8_figure()
    gid = _ff_entry(app, fig, "fig")
    d = store.entry_dir(app.OUT_DIR, gid)
    photo, project = _r7_photo(fig, size=1200, el=0)
    photo.save(os.path.join(d, "cutout.png"))
    store.update_meta(app.OUT_DIR, gid, score={"view": {"az": 0.0, "el": 0.0}, "total": 80.0, "sil": 80.0})
    return app, gid, _r8_box(project)


def test_head_remake_app():
    """第八輪（app）：打開那一格 → 點臉 → 看到裁出來的頭 → 背景工作 head → 新的一件（封閉、fixed_from、候選並排、前後比較）→
    改用另一個頭（hpick）、勾頭髮精修 → 做過的直接回；作品庫那邊也一樣；過期清掉；之後不能整件再精修。"""
    import gradio as gr
    app, gid, box = _r8_app("r8app")
    src = _meta(app, gid)
    ex = app.entry_extras(gid)
    assert len(ex) == 45 and ex[27]["visible"] and not any(x["visible"] for x in ex[32:40]), ex[27:]
    o = app.head_open(gid)
    assert o[0]["value"] is not None and "生成 4 個頭" in o[5] and "估的" in o[5] and "**先**按「二次精修" in o[5], o[5]
    k = app.FACE_PHOTO / 1200.0
    im, got, prev, hint = app.head_place(gid, [(box[0] + box[2] / 2) * k, (box[1] + box[3] / 2) * k], 8)
    assert got and prev["visible"] and prev["value"].size[0] > 90 and "裁出來的頭" in hint, hint
    _im, _g, prev, hint = app.head_resize(gid, got, 12)
    assert prev["visible"] and _g[2] > got[2]
    assert app.head_place(gid, [2, 2], 8, got)[3] == app.FACE_MISS
    for bad, word in ((lambda: app.submit_head(gid, 80, None, 2), "點一下臉"), (lambda: app.submit_head(None, 80, box, 2), "先生成"),
                      (lambda: app.submit_hpick(gid, 0, False, 80), "沒有頭的候選")):
        try:
            bad()
            raise AssertionError(word)
        except gr.Error as e:
            assert word in _msg(e), _msg(e)
    app.submit_head(gid, 80, box, 2, None)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 180)
    assert j["kind"] == "head" and j["status"] == "done", j.get("error")
    nid = j["entries"][0]
    m, d = _meta(app, nid), store.entry_dir(app.OUT_DIR, nid)
    h = m["head"]
    assert m["fixed_from"] == gid and h["from"] == gid and h["n"] == 2 and not h["fine"] and h["by"] == "auto", h
    assert m["result"]["watertight"] and m["files"]["stl"] and m["face"]["box"] == box
    for f in ("head_compare", "head_cands", "detail"):
        assert os.path.exists(os.path.join(d, m["files"][f])), f
    assert not [x for x in os.listdir(d) if ".tmp" in x]
    run = app.head_run(h["run"])
    assert [c["model"] for c in run["cands"]] == ["hunyuan21", "triposg"] and [c["seed"] for c in run["cands"]] == [7, 7]
    assert all(c["file"] and c["tile"] and not c["error"] and c["iou"] > 0.8 for c in run["cands"]), run["cands"]
    assert _meta(app, gid)["head_last"]["gid"] == nid and _meta(app, gid)["files"] == src["files"], "原本那筆不動"
    assert "換頭 · " in app.caption(m) and "頭單獨重做自" in app.detail_md(m)
    ok, why = app.can_ultra(m)
    assert not ok and "臉蓋掉" in why
    rs = app.render_single()
    assert rs[10] == nid and "下面是 2 個頭並排" in rs[2], rs[2]
    ex = app.entry_extras(nid)
    assert ex[32]["value"].endswith("head-compare.jpg") and ex[34]["value"].endswith("head-cands.jpg") and ex[35]["visible"]
    assert len(ex[35]["choices"]) == 2 and "現在用的" in ex[35]["choices"][h["index"]][0] and ex[36]["visible"] and ex[37]["visible"]
    # 換另一個頭（作品庫）
    other = 1 - h["index"]
    app.submit_ghpick(nid, other, False, 80)
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 180)
    assert j["kind"] == "ghpick" and j["status"] == "done", j.get("error")
    m2 = _meta(app, j["entries"][0])
    assert m2["head"]["index"] == other and m2["head"]["by"] == "user" and m2["fixed_from"] == gid
    g = app.render_gallery("x", "all", False, 60, None, None)
    assert g[5] == m2["id"] and "換了頭的那一件做好了" in g[8], g[8]
    n0 = len(store.list_entries(app.OUT_DIR))
    assert app.head_pick(nid, other)[3] == m2["id"] and len(store.list_entries(app.OUT_DIR)) == n0, "做過的直接回"
    # 頭髮精修：叫一次二次精修，用的是頭、不是整件
    w, calls = app.ARB.workers["refine"], []
    orig = type(w).call

    def spy(cmd, *a, **k):
        calls.append((cmd, k))
        return orig(w, cmd, *a, **k)
    w.call = spy
    _v, _f, info, fid, _x = app.head_pick(nid, 0, True)
    m3 = _meta(app, fid)
    rn = [k for c, k in calls if c == "run"]
    assert len(rn) == 1 and "_head" in rn[0]["mesh"] and "_head" in rn[0]["image"], calls
    assert m3["result"]["watertight"] and (m3["head"]["fine"] or "頭髮精修沒有成功" in info), info
    assert m3["head"]["fine"], info
    # 精修失敗 → 用沒精修的、說清楚
    real = app.headswap.blend

    def boom(*a, **k):
        raise app.headswap.SwapError("精修前後的頭差太多，混不起來。")
    app.headswap.blend = boom
    try:
        _v, _f, info, fid, _x = app.head_pick(nid, 1, True)
    finally:
        app.headswap.blend = real
    assert not _meta(app, fid)["head"]["fine"] and "頭髮精修沒有成功（精修前後" in info, info
    # 過期 → 網格清掉、小圖留著、不能再換
    rd = app.head_run_dir(h["run"])
    old = time.time() - 30 * 86400
    os.utime(os.path.join(rd, "run.json"), (old, old))
    assert app.face_cleanup(app.OUT_DIR, 14, log=lambda t: None, folder=app.HEAD_DIR, ends=(".glb", ".ply", ".tmp")) == 1
    assert not [x for x in os.listdir(rd) if x.endswith(".glb")] and os.path.exists(os.path.join(rd, "cand-0.jpg"))
    ex = app.entry_extras(nid)
    assert not ex[35]["visible"] and "已經清掉了" in ex[38]["value"]
    try:
        app.submit_hpick(nid, 0, False, 80)
        raise AssertionError("清掉了要擋")
    except gr.Error as e:
        assert app.HEAD_GONE in _msg(e)


def test_head_remake_failures():
    """第八輪 §失敗：一個模型失敗 → 用另一個；第一個接不起來 → 自動換下一個；全部失敗、接不起來 → 中文錯誤，作品庫沒有做一半的東西；
    草稿、多張、沒有臉的框不能用。"""
    import gradio as gr
    app, gid, box = _r8_app("r8fail")
    n0 = len(store.list_entries(app.OUT_DIR))
    hs, real_old, real_swap = app.headswap, app.headswap.old_head, app.headswap.swap
    n = []

    def once(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("CUDA error")
        return real_old(*a, **k)
    hs.old_head = once
    try:
        _v, _f, info, nid, _x = app.head_remake(gid, 80, None, 2, box)
        run = app.head_run(_meta(app, nid)["head"]["run"])
        assert run["cands"][0]["error"] and not run["cands"][0]["file"] and _meta(app, nid)["head"]["index"] == 1
        assert [i for _l, i in app.head_choices(_meta(app, nid))[0]] == [1]
    finally:
        hs.old_head = real_old
    n.clear()

    def swap1(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise hs.SwapError("新的頭沒有碰到身體，接不起來（脖子對不到）。")
        return real_swap(*a, **k)
    hs.swap = swap1
    try:
        _v, _f, info, nid, _x = app.head_remake(gid, 80, None, 2, box)
    finally:
        hs.swap = real_swap
    run = app.head_run(_meta(app, nid)["head"]["run"])
    assert len(n) == 2 and sum(bool(c["error"]) for c in run["cands"]) == 1
    assert any("不建議" in t for t, _i in app.head_choices(_meta(app, nid))[0])
    n1 = len(store.list_entries(app.OUT_DIR))
    assert n1 == n0 + 2

    def never(*a, **k):
        raise hs.SwapError("新的頭沒有碰到身體，接不起來（脖子對不到）。")

    def dead(*a, **k):
        raise RuntimeError("boom")
    for name, fn, word in (("swap", never, "脖子對不到"), ("old_head", dead, "")):
        keep = getattr(hs, name)
        setattr(hs, name, fn)
        try:
            app.head_remake(gid, 80, None, 2, box)
            raise AssertionError("要擋")
        except gr.Error as e:
            assert word in _msg(e), _msg(e)
        finally:
            setattr(hs, name, keep)
    assert len(store.list_entries(app.OUT_DIR)) == n1 and len([x for x in os.listdir(app.OUT_DIR) if store.ID_RE.match(x)]) == n1
    m = _meta(app, gid)
    assert not app.can_head(dict(m, params={"preset": "draft"}))[0] and not app.can_head(dict(m, mode="multi"))[0]


def _engrave_case():
    """一塊有凸塊的板子＋照片（同一個輪廓，中間畫一個深色的圓）。"""
    import trimesh
    import render
    m = _r8_union([trimesh.creation.box(extents=[2, 2.6, 0.5]), trimesh.creation.box(
        extents=[0.7, 0.7, 0.5], transform=trimesh.transformations.translation_matrix([0.95, 1.2, 0]))])
    for _ in range(4):
        m = m.subdivide()
    im = render.render_view(m, 0, 0, 600)
    a = np.asarray(im.convert("L")) < render.BG[0] - 8
    ys, xs = np.nonzero(a)
    k = 2.95 / np.ptp(ys)                                  # 一個像素多大
    cx, cy = xs.min() + 1.0 / k, ys.max() - 1.3 / k        # 板子中間
    yy, xx = np.mgrid[:600, :600]
    lum = np.full(a.shape, 200, np.uint8)
    lum[np.hypot((xx - cx) * k, (yy - cy) * k) < 0.12] = 20
    im = Image.merge("RGBA", [Image.fromarray(lum)] * 3 + [Image.fromarray((a * 255).astype(np.uint8))])
    return m, im


def test_engrave_pattern():
    """第十輪：照片上深色的圓刻進正面、深度對、旁邊和背面不動、照樣封閉；很薄的地方刻得淺；沒圖案／輪廓不合 → 不做。"""
    import engrave
    import trimesh
    m, im = _engrave_case()
    out, info = engrave.engrave(m, im, "normal", 0.0, lambda *_a: None)
    L = float(m.extents.max())
    v = np.asarray(out.vertices)
    assert out.is_watertight and len(out.faces) > len(m.faces) and info["iou"] > 0.97, info
    r = np.hypot(v[:, 0], v[:, 1])
    front = v[:, 2] > 0.1
    dep = (0.25 - v[front & (r < 0.07), 2])
    assert abs(np.median(dep) - 0.004 * L) < 0.0008 * L, (np.median(dep) / L, info)
    assert np.abs(v[front & (r > 0.22) & (r < 0.9), 2] - 0.25).max() < 0.0006 * L, "圓外面不動"
    assert np.allclose(v[~front & (np.abs(v[:, 2]) > 0.24), 2], -0.25), "背面不動"
    assert info["lens"] == 0 and info["lines"] > 0, info           # 正交拍的照片 → 不用透視
    thin = m.copy()
    thin.vertices = np.asarray(m.vertices) * [1, 1, 0.02]           # 0.01 厚 → 最多刻 1/4
    o2, _i = engrave.engrave(thin, im, "deep", 0.0, lambda *_a: None)
    assert o2.is_watertight and 0.002 < 0.005 - np.asarray(o2.vertices)[(np.asarray(o2.vertices)[:, 2] > 0) & (np.hypot(*np.asarray(o2.vertices)[:, :2].T) < 0.07), 2].min() < 0.0027
    plain = Image.merge("RGBA", [Image.new("L", im.size, 180)] * 3 + [im.getchannel("A")])
    for mesh, pic, word in ((m, plain, "沒有明顯的圖案"), (trimesh.creation.cylinder(0.1, 3), im, "疊合")):
        try:
            engrave.engrave(mesh, pic, "normal", 0.0, lambda *_a: None)
            raise AssertionError("要擋")
        except engrave.EngraveError as e:
            assert word in str(e), str(e)


def test_engrave_perspective_photo():
    """第十一輪：近拍（有透視）的照片：找得到透視，圖案刻在對的地方。長方塊正面一個圓、旁邊往後斜的面靠後面一個圓。"""
    import engrave
    import render
    import trimesh
    m = trimesh.creation.box(extents=[1.6, 1.2, 2.4])
    for _ in range(5):
        m = m.subdivide()
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    cam = engrave.Camera(v, 48.0, 10.0, 0.3, (1.0, 0.0, 0.0), 600)
    spot = np.array([0.8, 0.1, -0.7]) if cam.R[2][0] > 0 else np.array([-0.8, 0.1, -0.7])
    fid, dep = render._raster(cam(v), f, 600, with_depth=True)
    lum = np.full(fid.shape, 210, np.uint8)
    lum[fid >= 0] = np.where(np.linalg.norm(v[f].mean(1) - spot, axis=1) < 0.13, 20, np.where(np.abs(m.face_normals[:, 2]) > 0.5, 220, 205))[fid[fid >= 0]]
    im = Image.merge("RGBA", [Image.fromarray(lum)] * 3 + [Image.fromarray(((fid >= 0) * 255).astype(np.uint8))])
    out, info = engrave.engrave(m, im, "normal", 48.0, lambda *_a: None)
    o = np.asarray(out.vertices)
    side = (np.sign(spot[0]) * o[:, 0] < 0.8 - 0.002) & (np.sign(spot[0]) * o[:, 0] > 0.78)
    assert info["lens"] >= 0.2 and side.sum() > 50, info
    assert np.linalg.norm(o[side].mean(0) - spot) < 0.08, (o[side].mean(0), spot, info)


def test_engrave_ignores_shading():
    """第十二輪：打光造成的深淺（照形狀推得出來的）不刻，畫上去的點照刻。球＋斜斜的硬光＋兩個黑點。"""
    import engrave
    import render
    import trimesh
    m = trimesh.creation.icosphere(6, 1.0)
    m.apply_scale([1.0, 1.0, 0.45])
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    fid = render._raster(engrave.Camera(v, 0.0, 0.0, 0.0, (1.0, 0.0, 0.0), 700)(v), f, 700)
    mid = v[f].mean(1)
    lit = np.clip(m.face_normals @ (np.array([0.75, 0.45, 0.5]) / np.linalg.norm([0.75, 0.45, 0.5])), 0, 1)
    dots = np.minimum(np.hypot(mid[:, 0] + 0.3, mid[:, 1]), np.hypot(mid[:, 0] - 0.35, mid[:, 1] - 0.1)) < 0.1
    area = {}
    for on in (True, False):
        engrave.SHADE = on
        try:
            for spots in (True, False):
                lum = np.zeros(fid.shape, np.uint8)
                lum[fid >= 0] = (235 * (0.3 + 0.7 * lit) * (np.where(dots, 0.25, 1.0) if spots else 1.0))[fid[fid >= 0]]
                im = Image.merge("RGBA", [Image.fromarray(lum)] * 3 + [Image.fromarray(((fid >= 0) * 255).astype(np.uint8))])
                try:
                    area[on, spots] = engrave.engrave(m, im, "normal", 0.0, lambda *_a: None)[1]["moved"]
                except engrave.EngraveError:
                    area[on, spots] = 0
        finally:
            engrave.SHADE = True
    assert area[True, True] > 200 and area[True, False] < 0.3 * area[True, True], area
    assert area[True, False] < 0.5 * area[False, False], area


def test_engrave_app_and_jobs():
    """第十輪（app）：單張／作品庫的「刻上去」→ 新的一筆（原本那筆不動）、封閉、前後比較圖、說明；刻過的不能再刻；草稿、多張不行。"""
    import gradio as gr
    app = _job_app("r10en", secs=0.02)
    m, im = _engrave_case()
    gid = _ff_entry(app, m, "plate")
    d = store.entry_dir(app.OUT_DIR, gid)
    im.save(os.path.join(d, "cutout.png"))
    before = open(os.path.join(d, "meta.json"), "rb").read()
    ex = app.entry_extras(gid)
    assert len(ex) == 45 and ex[40]["visible"] and not ex[41]["visible"] and not ex[42]["visible"]
    assert len(app.submit_engrave(gid, "deep", 100, None)) == 16
    j = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j["kind"] == "engrave" and j["status"] == "done", j.get("error")
    app.submit_gengrave(gid, "light", 100)
    j2 = app.JOBS.wait(app.JOBS.list()[0]["id"], 120)
    assert j2["kind"] == "gengrave" and j2["status"] == "done", j2.get("error")
    assert open(os.path.join(d, "meta.json"), "rb").read() == before, "原本那筆不動"
    n = _meta(app, j["entries"][0])
    dn = store.entry_dir(app.OUT_DIR, n["id"])
    assert n["fixed_from"] == gid and n["engrave"]["level"] == "deep" and _meta(app, j2["entries"][0])["engrave"]["level"] == "light"
    assert app.load_glb(os.path.join(dn, n["files"]["glb"])).is_watertight and n["files"]["stl"] and os.path.exists(os.path.join(dn, "cutout.png"))
    assert "最深 0.6" in app.engrave_md_line(n), app.engrave_md_line(n)
    ex = app.entry_extras(n["id"])
    assert not ex[40]["visible"] and ex[41]["visible"] and ex[42]["value"].endswith("engrave-compare.jpg")
    try:
        app.submit_engrave(n["id"], "normal", 100, None)
        raise AssertionError("刻過的要擋")
    except gr.Error as e:
        assert "已經刻過" in _msg(e)
    m0 = _meta(app, gid)
    assert not app.can_engrave(dict(m0, params={"preset": "draft"}))[0] and not app.can_engrave(dict(m0, mode="multi"))[0]
    assert app.entry_extras(None)[40]["visible"] is False


def test_tiles_cut_and_merge():
    """第十二輪：分格：切成四格、照片用原圖切；精修過的格子（大小、位置有偏）對得回來；格子中間是新的細節、切線上等於原本的，
    拼完封閉、只有一塊；有一格沒有精修 → 用原本的；太散、輪廓不合 → 不做。"""
    import tiles
    import trimesh
    m, im = _engrave_case()
    fr, cam = tiles.frame(m, im)
    parts = tiles.cut(m, im, fr, cam)
    assert len(parts) == 4 and all(p["mesh"].is_watertight and min(p["image"].size) >= 1024 for p in parts)
    assert np.isinf([x for p in parts for x in p["cell"]]).sum() == 8, [p["cell"] for p in parts]        # 外側不設限
    k = 9 * np.pi
    for p in parts:
        f = p["mesh"]
        while len(f.faces) < 150000:
            f = f.subdivide()
        f = trimesh.Trimesh(f.vertices, f.faces, process=True)
        v = np.asarray(f.vertices).copy()
        top = v[:, 2] > 0.2499
        v[top, 2] += 0.012 * np.sin(k * v[top, 0]) * np.sin(k * v[top, 1])
        moved = trimesh.Trimesh(v * 0.7 + [0.03, -0.02, 0.01], f.faces, process=False)
        moved.apply_transform(tiles.fit(moved, p["mesh"]))
        off = np.abs(np.asarray(moved.vertices) - v).max()
        assert off < 0.012, off
        p["fine"] = moved
    out, info = tiles.merge(m, cam, parts, lambda *_a: None)
    assert out.is_watertight and info["used"] == 4 and abs(info["volume"] - 1) < 0.01 and info["lost_pct"] < 0.1, info
    s = np.asarray(trimesh.sample.sample_surface(out, 200_000, seed=0)[0])
    assert not ((np.abs(s[:, 2]) < 0.23) & (np.abs(s[:, 0]) < 0.9) & (np.abs(s[:, 1]) < 1.2)).any(), "兩格中間留了一道牆"
    assert len(out.split(only_watertight=False)) == 1
    v = np.asarray(trimesh.sample.sample_surface(out, 200_000, seed=0)[0])
    v = v[(v[:, 2] > 0.2) & (np.abs(v[:, 0]) < 0.9) & (np.abs(v[:, 1]) < 1.2)]
    q = cam(v)
    d = np.full(len(v), np.inf)                             # 離自己那一格的切線多遠
    for p in parts:
        a = np.c_[q[:, 0] - p["cell"][0], p["cell"][2] - q[:, 0], q[:, 1] - p["cell"][1], p["cell"][3] - q[:, 1]].min(1)
        d = np.where(a >= 0, np.minimum(d, a / tiles.side(p["box"])), d)
    want = 0.25 + 0.012 * np.sin(k * v[:, 0]) * np.sin(k * v[:, 1])
    far, near = d > 1.2 * tiles.BAND, d < 0.4 * tiles.SNAP
    assert far.sum() > 1000 and np.abs(v[far, 2] - want[far]).max() < 0.004, np.abs(v[far, 2] - want[far]).max()
    assert near.sum() > 50 and np.abs(v[near, 2] - 0.25).max() < 0.002, np.abs(v[near, 2] - 0.25).max()
    ball = trimesh.creation.icosphere(2, 0.12)
    for where, bad in ((0.5, True), (1.13, False)):          # 格子中間長出東西 → 抓到；長在外圍重疊的地方 → 不管
        p = parts[0]
        b = [p["cell"][i] if np.isfinite(p["cell"][i]) else p["box"][i] for i in range(4)]
        i = 0 if np.isfinite(p["cell"][2]) or np.isfinite(p["cell"][0]) else 1
        w = where if np.isfinite(p["cell"][i + 2]) else 1 - where
        xy = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        xy[i] = b[i] + w * (b[i + 2] - b[i])
        at = tiles._unproject(cam, [xy], 0.0)[0] * [1, 1, 0] + [0, 0, 0.6]
        both = trimesh.util.concatenate([p["mesh"], trimesh.Trimesh(ball.vertices * (1 if bad else 0.4) + at, ball.faces)])
        assert (tiles.drift(p["mesh"], both, cam, p["cell"])["new"] > 0.003) == bad, (where, tiles.drift(p["mesh"], both, cam, p["cell"]))
    p = parts[0]                                             # 飄在旁邊的碎塊刪掉、身體一個面都不少
    clean, dropped = tiles.prune(p["mesh"], p["mesh"])
    chip = trimesh.creation.icosphere(2, 0.05)
    chip.apply_translation(p["mesh"].bounds[1] + 0.4)
    got, extra = tiles.prune(p["mesh"], trimesh.util.concatenate([p["mesh"], chip]))
    assert dropped == 0 and extra == 1 and len(got.faces) == len(clean.faces), (dropped, extra, len(got.faces), len(clean.faces))
    del parts[0]["fine"]
    out, info = tiles.merge(m, cam, parts, lambda *_a: None)
    assert out.is_watertight and info["used"] == 3
    try:
        tiles.frame(trimesh.creation.cylinder(0.1, 3), im)
        raise AssertionError("要擋")
    except tiles.TileError as e:
        assert "疊合" in str(e)


def test_closed_mesh_stays_closed():
    """第十二輪（實機抓到）：本來封閉的網格，「修補」刪掉極細的三角形反而開洞；拼好的模型有疊在一起的點，讀檔就不封閉。"""
    import manifold3d as m3
    import printprep as pp
    import tiles
    import trimesh
    box = trimesh.creation.box((1, 1, 1))
    v, f = np.vstack([box.vertices, [0, 0, 0]]), box.faces.copy()
    a, b, c = f[0]                                          # 一條邊上多一個點 → 一個面積 0 的三角形，拿掉就是一個洞
    v[-1] = (v[a] + v[b]) / 2
    k = len(v) - 1
    thin = trimesh.Trimesh(v, np.vstack([f[1:], [a, k, c], [k, b, c], [a, b, k]]), process=False)
    assert thin.is_watertight and not thin.nondegenerate_faces().all()
    assert pp._clean(thin.copy())[0].is_watertight, "後面的步驟在面數多的時候會跳過，這一步就不能弄破"
    out, info = pp.repair(thin, voxel_fallback=False, log=lambda *_a: None)
    assert out.is_watertight and abs(out.volume - 1) < 1e-6 and info["watertight_after"], info
    # 兩塊只碰到一條邊：讀檔把點黏起來之後，那條邊有四個面
    one = m3.Manifold.cube([1.0, 1.0, 1.0])
    two = one + one.translate([1.0, 1.0, 0.0])
    m = trimesh.Trimesh(np.asarray(two.to_mesh().vert_properties)[:, :3], two.to_mesh().tri_verts, process=True)
    assert not m.is_watertight
    n, lost, _c = tiles.neat(two, 2.0)
    again = trimesh.Trimesh(np.asarray(n.vertices, np.float32), n.faces, process=True)
    assert again.is_watertight and lost == 0 and abs(again.volume - 2) < 1e-3, again.volume
    ball = m3.Manifold.sphere(1.0, 200)                     # 面數太多：收到上限以下，還是封閉
    n, _l, _c = tiles.neat(ball, 2.0, cap=ball.num_tri() // 2)
    assert len(n.faces) <= ball.num_tri() // 2 and n.is_watertight and abs(n.volume - ball.volume()) < 0.01 * n.volume


def test_tiles_app_and_jobs():
    """第十二輪（app）：「分格精修」：還沒精修過的先整件精修（也留著）→ 新的一筆：封閉、記下每一格、前後比較；
    精修過的直接切；分過的不能再分；每一格都跑掉 → 不存；沒裝 → 說怎麼裝。"""
    import gradio as gr
    app = _ultra_app("r12-tiles")
    drift = app.tiles.drift
    m, im = _engrave_case()
    m.apply_scale(1.98 / m.extents.max())                  # 跟生成的模型一樣大
    gid = _ff_entry(app, m, "plate")
    d = store.entry_dir(app.OUT_DIR, gid)
    im.save(os.path.join(d, "cutout.png"))
    ex = app.entry_extras(gid)
    assert len(ex) == 45 and ex[43]["visible"] and "先整件精修一次" in ex[44]["value"], ex[43:]
    try:
        assert len(app.submit_tiles(gid, 100, None)) == 16
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 300)
        assert j["kind"] == "tiles" and j["status"] == "done", j.get("error")
        nid = app.render_single()[10]
        assert nid == j["entries"][-1], (nid, _meta(app, j["entries"][-1])["ultra"])
        n = _meta(app, nid)
        t = n["ultra"]["tiles"]
        assert t["tiles"] == 4 and t["used"] == 4 and len(t["rows"]) == 4 and n["ultra"]["verdict"] == "better", n["ultra"]
        mid = n["refined_from"]
        assert mid != gid and _meta(app, mid)["refined_from"] == gid and not _meta(app, mid)["ultra"].get("tiles")
        assert {k: n["params"][k] for k in app.TILE_OVER} == app.TILE_OVER                       # 每一格用比較快的設定
        assert _meta(app, mid)["params"]["steps"] == app.REFINE_DEFAULT["steps"]
        assert app.ultra_typical()[1] == 1                      # 分格花的時間不算進「整件精修要多久」
        dn = store.entry_dir(app.OUT_DIR, nid)
        assert app.load_glb(os.path.join(dn, n["files"]["glb"])).is_watertight and n["files"]["stl"]
        assert not [x for x in os.listdir(dn) if x.startswith("tile.")], os.listdir(dn)
        assert "切 4 格，用了 4 格" in app.ultra_md_line(n) and app.caption(n).startswith("分格超細")
        assert not app.entry_extras(nid)[43]["visible"] and app.entry_extras(mid)[44]["value"].startswith("精修 4 格")
        try:
            app.submit_tiles(nid, 100, None)
            raise AssertionError("分過的要擋")
        except gr.Error as e:
            assert "已經分格" in _msg(e)
        import subprocess                                       # 指令列 --tiles：同一個函式，不開網頁也不要密碼
        e = {k: v for k, v in os.environ.items() if not k.startswith(("IMG3D_", "RUNPOD_"))}
        e.update(OUT_DIR=app.OUT_DIR, IMG3D_LOG_DIR=app.LOG_DIR, IMG3D_PREFS=app.PREFS_PATH, IMG3D_REQUIRE_PASSWORD="1")
        r = subprocess.run([sys.executable, os.path.join(POD, "app.py"), "--fake", "--host", "0.0.0.0", "--tiles", nid],
                           capture_output=True, text=True, env=e, timeout=300)
        assert r.returncode == 1 and "已經分格" in r.stdout, (r.stdout[-500:], r.stderr[-500:])
        count = len(store.list_entries(app.OUT_DIR))
        sd = n["ultra"]["seed"]
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=str(sd))      # 飄在旁邊的碎塊：刪掉就好，不用重做

        def again():
            app.submit_gtiles(mid, 100)
            j = app.JOBS.wait(app.JOBS.list()[0]["id"], 300)
            assert j["status"] == "done", j.get("error")
            t = _meta(app, j["entries"][0])["ultra"]["tiles"]
            return [x["seed"] - sd for x in t["rows"]], [x["kept"] for x in t["rows"]], t["used"]
        assert again() == ([0] * 4, [True] * 4, 4)
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)
        calls = []

        def bad_at(*which):                                         # 第幾次檢查說「跑掉了」
            del calls[:]
            app.tiles.drift = lambda *_a: calls.append(1) or {"new": float(len(calls) in which), "lost": 0.0, "max": 0.0}
        bad_at(1, 3, 4)                                             # 第 1 格換種子就好了；第 2 格兩次都不行 → 用原本的
        assert again() == ([1, 1, 0, 0], [True, False, True, True], 3)
        count += 2
        app.tiles.drift = lambda *_a, **_k: {"new": 1.0, "lost": 0.0, "max": 1.0}
        app.submit_gtiles(mid, 100)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 300)
        assert j["kind"] == "gtiles" and j["status"] == "failed" and "每一格" in j["error"], (j["status"], j.get("error"))
        assert len(store.list_entries(app.OUT_DIR)) == count
        app.set_refiner(False)
        try:
            app.submit_gtiles(mid, 100)
            raise AssertionError("沒裝要擋")
        except gr.Error as e:
            assert "沒有裝" in _msg(e)
    finally:
        app.tiles.drift = drift
        _worker_env(app, IMG3D_FAKE_REFINE_BLOB_SEEDS=None)


def _stop_jobs():
    app = sys.modules.get("app")
    if app is not None and getattr(app, "JOBS", None) is not None:
        app.JOBS.stop()


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print("ok    %-40s %.1fs" % (name, time.time() - t0))
        except Exception:   # noqa: BLE001
            bad += 1
            print("FAIL  %s" % name)
            traceback.print_exc()
    _stop_jobs()
    print("\n%d/%d 通過（暫存：%s）" % (len(tests) - bad, len(tests), TMP))
    sys.stdout.flush()
    sys.stderr.flush()
    # pymeshlab（Qt）在別的執行緒用過之後，Python 結束時偶爾會在收尾階段當掉（malloc_consolidate／Aborted）。
    # 網頁本來就在 Gradio 的執行緒裡用它，背景工作也是；只影響程式結束那一刻，所以測試直接結束，結果代碼才準。
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
