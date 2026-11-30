# -*- coding: utf-8 -*-
"""自我測試的「要用顯卡」那兩級（doctor 的 L 和 G）：由 app.py --selftest load|gen 呼叫。

重點是用「網頁同一套程式」：prep_single → generate_one／run_multi、ARB.use("t2i")，不是另外寫一份會越差越遠的測試。
生成的結果是作品庫裡真的一筆（標題「自我測試」、候選、selftest），手機上打開看「是不是正的」，
不要的話按作品庫的「刪除未選的候選」就清掉。

  run(app, level, only=None) → 結束代碼（0：測試本身跑完了，不管有沒有 ✘）
結果寫進 <紀錄位置>/selftest.json（rows 合併：同一級的舊結果換掉），並建立 .selftest-done。
"""
import json
import os
import shutil
import sys
import time
import traceback

TITLE = "自我測試"


def synthetic_image(path, size=768, kind="front"):
    """白底上一個看得出方向的東西（底座＋身體＋頭＋一隻手）。沒有上游的範例圖、或假模式時用。"""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    s = size / 768.0
    shift = {"front": 0, "left": -60, "back": 0, "right": 60}.get(kind, 0) * s
    d.rectangle((250 * s, 560 * s, 520 * s, 620 * s), fill=(90, 90, 100))                    # 底座
    d.ellipse((290 * s + shift, 300 * s, 480 * s + shift, 580 * s), fill=(200, 60, 50))      # 身體
    d.ellipse((320 * s + shift, 150 * s, 450 * s + shift, 300 * s), fill=(230, 180, 60))     # 頭
    if kind != "back":
        d.ellipse((360 * s + shift, 200 * s, 380 * s + shift, 220 * s), fill=(20, 20, 20))   # 眼睛（正面才有）
    d.rectangle((470 * s + shift, 360 * s, 560 * s + shift, 390 * s), fill=(60, 120, 200))  # 手
    im.save(path)
    return path


def _oom(app, e):
    """generate_one 會把 OOM 包成中文的 gr.Error（raise … from e）：往 __cause__ 找。"""
    seen = 0
    while e is not None and seen < 5:
        if app.is_oom(e) or getattr(e, "oom", False):
            return True
        e, seen = e.__cause__ or e.__context__, seen + 1
    return False


def _rss_gb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return None


def _du(path):
    total = 0
    for dp, _dn, fns in os.walk(path):
        for f in fns:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


class Runner(object):
    def __init__(self, app, level, only=None, log=print):
        self.app = app
        self.level = level
        self.only = set(only or [])
        self.rows = []
        self.log = log
        self.work = os.path.join(app.OUT_DIR, "_tmp", "selftest")
        os.makedirs(self.work, exist_ok=True)
        self.g01 = None

    def want(self, key):
        return not self.only or key in self.only

    def resources(self):
        bits = []
        v = self.app.ARB.vram() if self.app.ARB is not None else None
        if v:
            bits.append("顯示記憶體剩 %.1f／%.0f GB" % v)
        r = _rss_gb()
        if r:
            bits.append("程式記憶體 %.1f GB" % r)
        return "；".join(bits)

    def step(self, code, label, fn, model=None, oom_warn=None):
        """跑一項：成功 → fn 回傳 (狀態, 說明[, 提示])；例外 → ✘ 一句中文（細節進 detail）。"""
        t0 = time.time()
        self.log("自我測試 %s：%s…" % (code, label))
        try:
            res = fn()
            status, text = res[0], res[1]
            hint = res[2] if len(res) > 2 else ""
        except Exception as e:   # noqa: BLE001 — 一項失敗不影響其他項
            app = self.app
            detail = traceback.format_exc()
            if oom_warn and _oom(app, e):
                status, text, hint = "warn", "%s：顯示記憶體不足" % label, oom_warn
            else:
                msg = app.friendly_error(model, e) if model else str(e)
                msg = getattr(e, "message", None) or msg
                status, text, hint = "fail", "%s 失敗：%s" % (label, str(msg).splitlines()[0][:200]), \
                    "到網頁最下面「其他設定」按「下載紀錄包」，或在電腦跑 fetch.ps1 -Bundle，把檔案傳回來"
            self.rows.append({"code": code, "status": status, "text": text, "hint": hint, "secs": round(time.time() - t0, 1),
                              "detail": detail[-3000:]})
            self.log("自我測試 %s：%s" % (code, text))
            return None
        secs = time.time() - t0
        extra = self.resources()
        full = "%s：%s（%.1f 秒%s）" % (label, text, secs, "；" + extra if extra else "")
        self.rows.append({"code": code, "status": status, "text": full, "hint": hint, "secs": round(secs, 1)})
        self.log("自我測試 %s：%s" % (code, full))
        return res

    def skip(self, code, text):
        self.rows.append({"code": code, "status": "skip", "text": text, "hint": ""})

    # ── 輸入圖片 ──

    def image(self):
        if getattr(self, "_img", None):
            return self._img
        self._img = self._find_image()
        return self._img

    def _find_image(self):
        app = self.app
        p = os.environ.get("IMG3D_SMOKE_IMAGE")
        if p and os.path.exists(p):
            return p
        if not app.FAKE:
            ex = sorted(x for x in os.listdir(os.path.join(app.TRIPOSG_DIR, "assets", "example_data"))
                        if x.lower().endswith(".png")) if os.path.isdir(os.path.join(app.TRIPOSG_DIR, "assets",
                                                                                     "example_data")) else []
            if ex:
                return os.path.join(app.TRIPOSG_DIR, "assets", "example_data", ex[0])
        return synthetic_image(os.path.join(self.work, "front.png"))

    def mv_images(self):
        app = self.app
        d = os.environ.get("IMG3D_SMOKE_MV_DIR")
        if not (d and os.path.isdir(d)) and not app.FAKE:
            d = os.path.join(app.HUNYUAN_DIR, "assets", "example_mv_images", "1")
        out = {}
        for t in ("front", "left", "back"):
            p = os.path.join(d, t + ".png") if d else ""
            out[t] = p if p and os.path.exists(p) else synthetic_image(os.path.join(self.work, t + ".png"), kind=t)
        return out

    # ── L：載入 ──

    def run_load(self):
        app, prep = self.app, self.app.prep
        hf0 = _du(os.environ.get("HF_HOME", "")) if os.environ.get("HF_HOME") else 0
        from PIL import Image
        rgb = prep.load_image(self.image()).convert("RGB")
        if max(rgb.size) > 2000:
            rgb.thumbnail((2000, 2000))

        def frac_ok(a):
            f = float((a > 127).mean())
            if not 0.01 <= f <= 0.99:
                raise RuntimeError("遮罩前景 %.1f%%，不合理" % (f * 100))
            return f

        if prep.birefnet_ok():
            def l01():
                a, model, note = prep.cut_alpha(rgb)
                f = frac_ok(a)
                if not model.startswith("BiRefNet"):
                    return "warn", "BiRefNet 沒成功，退回 %s（%s）" % (model, note), "去背會比較差；把紀錄包傳回來"
                return "ok", "前景 %.0f%%" % (f * 100)
            self.step("L01", "BiRefNet 去背", l01)
        else:
            self.skip("L01", "BiRefNet 沒裝（略過；去背用 RMBG-1.4）")

        def l02():
            with prep._gpu():
                a = prep._alpha_fake(rgb) if app.FAKE else prep._alpha_rmbg(rgb)
            return "ok", "前景 %.0f%%" % (frac_ok(a) * 100)
        self.step("L02", "RMBG-1.4 去背", l02)

        if prep.esrgan_ok():
            def l03():
                tile = rgb.resize((64, 64))
                if app.FAKE:
                    big, f = tile.resize((128, 128), Image.LANCZOS), 2
                else:
                    with prep._gpu():
                        big, f = prep._esrgan(tile, 2)
                return "ok", "64 px → %d px（×%d）" % (big.size[0], f)
            self.step("L03", "Real-ESRGAN 放大", l03)
        else:
            self.skip("L03", "Real-ESRGAN 沒裝（略過）")

        def use(key):
            def fn():
                with app.ARB.use(key) as obj:
                    if key in ("trellis", "t2i"):
                        obj.ensure_loaded()
                return "ok", "載入好了"
            return fn

        self.step("L04", "TripoSG 載入", use("triposg"), model="triposg")
        self.step("L05", "Hunyuan3D-2mv 載入", use("hy2mv"), model="hunyuan2mv")
        if "hunyuan21" in app.AVAILABLE:
            self.step("L06", "Hunyuan3D-2.1 載入", use("hunyuan21"), model="hunyuan21")
        else:
            self.skip("L06", "Hunyuan3D-2.1 沒裝（略過）")
        if "trellis2" in app.AVAILABLE:
            self.step("L07", "TRELLIS.2 背景程式載入", use("trellis"), model="trellis2")
        else:
            self.skip("L07", "TRELLIS.2 沒裝（略過）")
        if app.T2I_OK:
            self.step("L08", "文字轉圖片背景程式載入", use("t2i"), model="t2i")
        else:
            self.skip("L08", "文字轉 3D 沒裝（略過）")
        self.step("L09", "換回 TripoSG（從 CPU 搬回顯卡）", use("triposg"), model="triposg")
        if app.REFINE_OK:
            def l11():
                with app.ARB.use("refine") as w:
                    w.ensure_loaded()
                return "ok", "載入好了（要整張顯卡：其他模型都搬回 CPU 了）"
            self.step("L11", "二次精修（超細）背景程式載入", l11, model="refine")
        else:
            self.skip("L11", "二次精修（超細）沒裝（略過）")
        if os.environ.get("HF_HOME"):
            grew = _du(os.environ["HF_HOME"]) - hf0
            st = "warn" if grew > 50 * 2**20 else "ok"
            self.rows.append({"code": "L10", "status": st,
                              "text": "載入時另外下載了 %.0f MB 到 HF 快取" % (grew / 2**20),
                              "hint": "第一次載入有隱藏的下載（已經存好了，下次不會再抓）" if st == "warn" else ""})
        else:
            self.skip("L10", "沒有 HF_HOME（略過）")

    # ── G：生成 ──

    def _entry(self, model, mode="single"):
        d, meta = self.app.new_entry(mode, model)
        meta.update(title=TITLE, candidate=True, selftest=True)
        return d, meta

    def _describe(self, meta, extra=""):
        r = meta.get("result") or {}
        pr = r.get("print") or {}
        mt = meta.get("metrics") or {}
        st = mt.get("stages_s") or {}
        parts = ["、".join("%s %.1f" % (k, v) for k, v in st.items() if isinstance(v, (int, float)))]
        if mt.get("vram_peak_gb"):
            parts.append("顯示記憶體高峰 %.1f GB" % mt["vram_peak_gb"])
        parts.append("面數 %s → %s" % (format(mt.get("faces_raw") or 0, ","), format(mt.get("faces_final") or 0, ",")))
        parts.append("殼 %s、封閉%s" % (pr.get("shells"), "是" if r.get("watertight") else "否"))
        sz = r.get("size_mm") or []
        if len(sz) == 3 and max(sz) > 0:
            parts.append("外框比例 寬%.2f:深%.2f:高%.2f" % tuple(x / max(sz) for x in sz))
        parts.append("作品 %s" % meta["id"])
        return "；".join(p for p in parts if p) + extra

    def _gen_single(self, model, preset="draft", **over):
        app = self.app
        rgba, _ck, pinfo = app.prep_single(self.image(), False, 0, True)
        d, meta = self._entry(model)
        meta["prep"] = pinfo
        rgba = app.store_input(self.image(), d, rgba) or rgba
        p = app.auto_params(model, preset, 50000, 42)
        p.pop("auto", None)
        p.update(over)
        app.generate_one(model, d, meta, rgba, p, app.print_opts(80, True, 0), None)
        return d, meta

    def run_gen(self):
        app = self.app
        if self.want("triposg"):
            def g01():
                d, meta = self._gen_single("triposg")
                self.g01 = (d, meta)
                return "ok", self._describe(meta)
            self.step("G01", "TripoSG 草稿", g01, model="triposg")
        if "hunyuan21" in app.AVAILABLE and self.want("hunyuan21"):
            def g02():
                _d, meta = self._gen_single("hunyuan21")
                self.g02 = meta
                fv = (meta.get("metrics") or {}).get("flashvdm")
                return "ok", self._describe(meta, "；FlashVDM %s" % ("有開" if fv else "沒開（照原本的方式解碼）"))
            self.step("G02", "Hunyuan3D-2.1 草稿", g02, model="hunyuan21")
        else:
            self.skip("G02", "Hunyuan3D-2.1 沒裝（略過）")
        if self.want("hy2mv"):
            def g03():
                paths = self.mv_images()
                views, infos, _cks = app.prep_multi(paths, False, 0, True)
                d, meta = self._entry("hunyuan2mv", "multi")
                for t, pth in paths.items():
                    app.save_input(pth, d, "input-%s.png" % t)
                    views[t].save(os.path.join(d, "cutout-%s.png" % t))
                meta["prep"] = {"views": infos}
                f = app.PRESETS["hy2mv"]["draft"]
                params = {"seed": 42, "steps": f["steps"], "guidance": 5.0, "octree": f["octree"], "faces": 50000,
                          "preset": "draft"}
                app.run_multi(d, meta, views, params, app.print_opts(80, True, 0), None)
                return "ok", self._describe(meta, "；%d 個角度" % len(views))
            self.step("G03", "Hunyuan3D-2mv 草稿（三張）", g03, model="hunyuan2mv")
        if "trellis2" in app.AVAILABLE and self.want("trellis2"):
            def g04():
                _d, meta = self._gen_single("trellis2", "draft", trellis_res="512", remesh=True)
                cav = (meta.get("metrics") or {}).get("cavities") or {}
                shells = ((meta.get("result") or {}).get("print") or {}).get("shells")
                extra = "；解析度 %s；刪掉內層殼 %s 個" % ((meta.get("result") or {}).get("res"), cav.get("dropped"))
                if shells != 1:
                    return "warn", self._describe(meta, extra), "應該只有 1 個殼；把紀錄包傳回來"
                return "ok", self._describe(meta, extra)
            self.step("G04", "TRELLIS.2 512（重建外殼）", g04, model="trellis2")

            def g05():
                _d, meta = self._gen_single("trellis2", "fine", trellis_res="1024_cascade", remesh=True)
                return "ok", self._describe(meta, "；解析度 %s" % (meta.get("result") or {}).get("res"))
            self.step("G05", "TRELLIS.2 1024", g05, model="trellis2",
                      oom_warn="這張卡跑 1024 不夠：TRELLIS.2 的預設應該改成 512（回報這一行）")
        else:
            self.skip("G04", "TRELLIS.2 沒裝（略過）")
            self.skip("G05", "TRELLIS.2 沒裝（略過）")
        if app.T2I_OK and self.want("t2i"):
            def g06():
                out_dir = os.path.join(app.OUT_DIR, "_t2i", "selftest-%s" % time.strftime("%Y%m%d-%H%M%S"))
                os.makedirs(out_dir, exist_ok=True)
                with app.ARB.use("t2i") as w:
                    r = w.call("run", prompt=app.build_prompt("一隻戴黃色安全帽的柴犬", "公仔／玩具"), seed=42, n=1,
                               width=1024, height=1024, steps=9, out_dir=out_dir)
                f = r["files"][0]
                from PIL import Image
                size = Image.open(f).size
                return "ok", "一張 %d×%d（%s）" % (size[0], size[1], f)
            self.step("G06", "Z-Image-Turbo 一張圖", g06, model="t2i")
        else:
            self.skip("G06", "文字轉 3D 沒裝（略過）")

        def g07():
            if self.g01 is None:
                raise RuntimeError("G01 沒有成功，沒有網格可以測")
            import trimesh
            d, meta = self.g01
            pp = app.pp
            mesh = app.load_glb(os.path.join(d, meta["files"]["glb"]))
            fixed, info = pp.repair(mesh, log=lambda *a: None)
            pm = app.to_printable(fixed, 80)
            stl = os.path.join(self.work, "g07-80mm.stl")
            pm.export(stl)
            back = trimesh.load(stl, force="mesh")
            rep = pp.report(back, build=app.build_mm())
            steps = [s["stage"] for s in info["steps"] if "error" not in s and "skipped" not in s]
            txt = "修補 %s；STL %d 面、封閉%s、可列印（manifold）%s、最長邊 %.1f mm" % (
                pp.repair_summary(info), len(back.faces), "是" if rep["watertight"] else "否",
                {True: "是", False: "否", None: "不知道"}[rep.get("manifold")], max(back.extents))
            st = "ok" if rep["watertight"] and abs(max(back.extents) - 80) < 0.5 else "warn"
            return st, txt + "（%s）" % "、".join(steps), "" if st == "ok" else "印之前用切片軟體檢查"
        self.step("G07", "列印前整理（80 mm）", g07)

        # 第五輪：取樣一次、解碼兩次（同一個形狀），再評分（規格叫 G07／G08，這裡 G07 已經用掉了，所以是 G08／G09）
        self.g08 = None
        if "hunyuan21" in app.AVAILABLE and self.want("hunyuan21"):
            def g08():
                import hy21
                import score
                api = app._AutoAPI()
                rgba, _ck, _pinfo = app.prep_single(self.image(), False, 0, True)
                framed, _f = app.hy21_input(rgba)
                t0 = time.time()
                with app.ARB.use("hunyuan21") as pipe:
                    app._vram_reset()
                    lat = api.sample(pipe, framed, 50, 5.0, 42)
                    t_s = time.time() - t0
                    m512, i512 = api.decode(pipe, lat, 512, hy21.FINE_DECODER)
                    m768, i768 = api.decode(pipe, lat, hy21.FINER_OCTREE, hy21.FINER_DECODER)
                    vram = app._vram_peak()
                d = score.geom_delta(m512, m768, 150)
                self.g08 = (m512, rgba)
                txt = ("取樣 %.1f 秒；512（%s）%.1f 秒 %s 面；768（%s）%.1f 秒 %s 面；NaN 面 %s／%s；"
                       "差距 p95 %.2f mm（150 mm）" % (t_s, i512.get("decoder"), i512.get("secs") or 0,
                                                    format(len(m512.faces), ","), i768.get("decoder"),
                                                    i768.get("secs") or 0, format(len(m768.faces), ","),
                                                    i512.get("nan_faces"), i768.get("nan_faces"), d["p95_mm"] or 0))
                if vram:
                    txt += "；顯示記憶體高峰 %.1f GB" % vram
                return "ok", txt
            self.step("G08", "Hunyuan3D-2.1 同一個形狀重取（512 → 768）", g08, model="hunyuan21",
                      oom_warn="768 這一級這張卡不夠：自動優化的「更細」要拿掉（回報這一行）")
        else:
            self.skip("G08", "Hunyuan3D-2.1 沒裝（略過）")

        def g09():
            if self.g08 is None:
                raise RuntimeError("G08 沒有成功，沒有網格可以評分")
            import score
            mesh, rgba = self.g08
            sc = score.score_mesh(mesh, rgba, "hunyuan21", 80, app.score_cfg())
            if sc.get("error"):
                raise RuntimeError(sc["error"])
            v = sc["view"]
            return "ok", "總分 %.1f、輪廓 %.1f、方向 az %d el %d%s（CPU %.1f 秒）" % (
                sc["total"], sc["sil"], v["az"], v["el"], "（360° 找過）" if v["searched"] else "", sc["secs"])
        if self.g08 is not None:
            self.step("G09", "自動評分", g09)
        else:
            self.skip("G09", "沒有 G08 的網格（略過）")

        # 第二階段：二次精修（超細），用網頁同一個函式（refine_ultra），拿 G02（沒有就 G01）的結果來精修
        if app.REFINE_OK and self.want("refine"):
            def g10():
                src = getattr(self, "g02", None) or (self.g01[1] if self.g01 else None)
                if src is None:
                    raise RuntimeError("G01、G02 都沒有成功，沒有網格可以精修")
                app._vram_reset()
                _v, _f, _i, nid, verdict = app.refine_ultra(src["id"], 80, None)
                meta = app.store.update_meta(app.OUT_DIR, nid, title=TITLE, candidate=True, selftest=True)
                u = meta.get("ultra") or {}
                st = u.get("settings") or {}
                extra = "；設定 latent %s／網格 %s／%s 步%s；輪廓 %s → %s 分；把關：%s" % (
                    st.get("num_latents"), st.get("octree"), st.get("steps"),
                    {"oom": "（預設的顯示記憶體不足，改用省記憶體的）", "small_card": "（省記憶體的設定）"}.get(u.get("lowered"), ""),
                    _num(u.get("score_before")), _num(u.get("score_after")), u.get("why") or verdict)
                if u.get("lowered") == "oom":
                    return "warn", self._describe(meta, extra), "預設設定這張卡不夠：回報這一行（要調整預設）"
                return "ok", self._describe(meta, extra)
            self.step("G10", "二次精修（超細）", g10, model="refine",
                      oom_warn="二次精修連省記憶體的設定都不夠：這張卡不能用超細（回報這一行）")
        else:
            self.skip("G10", "二次精修（超細）沒裝（略過）")


def _num(x):
    return "%.0f" % x if isinstance(x, (int, float)) else "—"


def _write(app, level, rows):
    path = os.path.join(app.LOG_DIR, "selftest.json")
    prefix = "L" if level == "load" else "G"
    try:
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        old = {}
    keep = [r for r in old.get("rows", []) if not str(r.get("code", "")).startswith(prefix)]
    data = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "levels": sorted(set(old.get("levels", []) + [level])),
            "gpu": app.GPU, "fake": bool(app.FAKE), "python": sys.version.split()[0],
            "available": list(app.AVAILABLE), "t2i": bool(app.T2I_OK), "rows": keep + rows}
    try:
        import torch
        data["torch"] = torch.__version__
    except Exception:   # noqa: BLE001
        pass
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    with open(os.path.join(app.LOG_DIR, ".selftest-done"), "w") as fh:
        fh.write(data["time"] + "\n")
    return path


def run(app, level, only=None):
    """app = app.py 模組（已經跑過 setup_arbiter）。回傳結束代碼。"""
    r = Runner(app, level, only, log=app.log)
    try:
        if level == "load":
            r.run_load()
        elif level == "gen":
            r.run_gen()
        else:
            raise ValueError("不認得的等級 %r" % level)
    finally:
        shutil.rmtree(r.work, ignore_errors=True)
        p = _write(app, level, r.rows)
        bad = [x["code"] for x in r.rows if x["status"] == "fail"]
        app.log("自我測試（%s）完成：%d 項，%d 項有問題%s；結果在 %s" % (
            level, len(r.rows), len(bad), "（%s）" % "、".join(bad) if bad else "", p))
        for x in r.rows:
            mark = {"ok": "✔", "warn": "⚠", "fail": "✘", "skip": "–"}[x["status"]]
            print("%s [%s] %s%s" % (mark, x["code"], x["text"], " → " + x["hint"] if x.get("hint") and
                                    x["status"] in ("warn", "fail") else ""), flush=True)
    return 0
