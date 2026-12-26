# -*- coding: utf-8 -*-
"""自動優化（第五輪）：同一張圖換幾個種子 → 每個跟照片比輪廓、打分數 → 最高的那個，
用同一個形狀（同一個 latent）取出越來越細的網格。**模型不會因此變聰明**：它只是多試幾次、挑一個、再取細一點。

  一次執行（run）= outputs/_auto/<編號>/
    run.json                 狀態（每一步之後整個重寫：先寫暫存檔再改名）
    input.png  cutout.png    原圖、救援設定之後的全解析度去背圖（評分用）
    model-input.png          給 Hunyuan3D-2.1 的那張（frame_square 裁好的 512 px）
    cutout-preview.jpg       白底的去背預覽（網頁用）
    c00/ latent.npy draft.glb thumb.jpg    每個候選一個資料夾（約 3 MB；14 天後自動清掉，run.json 留著）
    strip.jpg                越做越細的比較（細節圖的放大那一半，左到右）
  候選不是作品庫的一筆；只有「精細」「更細」那幾級會進作品庫（同一組）。

  run(run_id, ctx)          產生器：每做完一個候選／一級就 yield 一份畫面要用的 payload（dict，可以 json.dumps）
  promote(run_id, k, ctx)   使用者改挑第 k 個候選 → 用它重新做精細／更細
  extend(run_id, ctx)       再多試一輪（4 個）；挑的換了才重做精細／更細
中斷了（程式重開）→ 再跑一次 run() 就接著做：做好的候選（有 latent.npy）不重做。

不 import app、torch、gradio：app.py 啟動時 bind(api) 把要用的東西交進來（見 bind 的說明）。
會影響行為、要等上顯卡實驗決定的常數都在最上面，註解寫了是哪個實驗。
"""
import json
import os
import shutil
import statistics
import time

import numpy as np

import hy21
import score as scoring

V = 1
RUN_FILE = "run.json"
AUTO_DIR = "_auto"
# 三種模式（唯一要選的）。ask：實驗 E2 若顯示評分跟眼睛不一致 → True（做完候選就停，請使用者自己挑）
# rungs：沒有裝「二次精修（超細）」時越做越細的那幾級；rungs_refiner：有裝的時候（第二階段，實驗 R1 通過）。
MODES = {
    "quick": {"label": "快（約 4 分鐘）", "per_round": 4, "max_rounds": 1, "rungs": ["fine"], "budget_min": 8,
              "ask": False,
              "rungs_refiner": ["fine"], "label_refiner": "快（約 4 分鐘，不做超細）", "budget_min_refiner": 8},
    # 實驗 E1（2026-11-30，RTX 3090）：768 跑得動（17 秒、12 GB），但跟 512 比表面只差 0.05 mm、近看一模一樣
    # → 「更細」不放在標準裡（白花一分半），只留在徹底
    # 實驗 R1（2026-11-30，RTX 3090）：二次精修（UltraShape）臉、毛、鞋帶看得出來的變細 → 有裝就是標準的最後一級；
    # 有它的時候「更細」（768）從自動的流程拿掉（它在實機上看不出差別），手動的「再細一級」按鈕還在
    "standard": {"label": "標準（約 7 分鐘）", "per_round": 4, "max_rounds": 2, "rungs": ["fine"],
                 "budget_min": 15, "ask": False,
                 "rungs_refiner": ["fine", "ultra"], "label_refiner": "標準（約 11 分鐘，含超細）",
                 "budget_min_refiner": 25},
    "thorough": {"label": "徹底（約 15 分鐘）", "per_round": 4, "max_rounds": 4, "rungs": ["fine", "finer", "ultra"],
                 "budget_min": 30, "ask": False,
                 "rungs_refiner": ["fine", "ultra"], "label_refiner": "徹底（約 17 分鐘，多試種子＋超細）",
                 "budget_min_refiner": 40},
}
MODE_ZH = {"quick": "快", "standard": "標準", "thorough": "徹底"}
# 候選的取樣：實驗 E4 若 30 步跟 50 步一樣（p95 < 0.3 mm、輪廓 ±1 分）→ steps 改 30（候選快 40 %）
SAMPLE = {"steps": 50, "guidance": 5.0}
# 候選的草稿解碼（只用來打分數、給你看縮圖）
DRAFT = {"octree": 256, "decoder": "flash", "faces": 100_000}
# 越做越細的每一級。fine 的解碼器跟一般「精細」一樣（hy21.FINE_DECODER，實驗 E1 決定）；
# 實驗 E1 若 768 失敗、超過 20 GB 或超過 3 分鐘 → 把 "finer" 從 standard 拿掉（見 MODES）
RUNGS = {"fine": {"octree": 512, "decoder": None}, "finer": {"octree": hy21.FINER_OCTREE, "decoder": hy21.FINER_DECODER}}
RUNG_ZH = {"fine": "精細", "finer": "更細", "ultra": "超細", "draft": "草稿"}
# 第二階段（UltraShape 二次精修，「超細」）：app.py 開機時依安裝的完成標記設定（detect_models）。
# 沒裝 → False，「超細」從計畫裡拿掉、模式照第一階段
REFINER_ON = False
# 預估時間（秒）：2026-11-30 在 RTX 3090 上量的（一個候選 43、精細 45、更細 100；4090 大約快三成）；
# 做過兩次以上就改用你自己最近五次的中位數。
# ultra：2026-11-30 用 app 的流程實測 8 分 56 秒（精修 349 秒＋簡化 377 萬 → 80 萬面 68 秒＋修補／報告 63 秒＋存檔）
# us_*：臉多試幾次（第七輪）每一段：取樣一次、完整解碼（2026-12-22 在 RTX 3090 上量的）、先看頭＋粗的整體、整理（這兩個還是估的）
GUESS = {"load": 47, "cand": 43, "fine": 45, "finer": 100, "ultra": 300,
         "us_sample": 345, "us_decode": 60, "us_prev": 20, "us_post": 150,
         "head_cand": 105, "head_join": 70, "head_fine": 660}      # 頭單獨重做（一個頭、接回去＋存檔：RTX 3090 實測；頭髮精修 675 秒）
MAX_ROUNDS_TOTAL = 6      # 「再多試 4 個」最多到第幾輪
KEEP_DAYS = 14            # 候選資料夾留幾天

API = None


class Crash(BaseException):
    """測試用（IMG3D_FAKE_CRASH_AT）：假裝程式在做某個候選的時候死掉。BaseException：候選的 except Exception 攔不到。"""


def bind(api):
    """api（types.SimpleNamespace），app.py 啟動時交進來：
      out_dir, fake, log(msg)
      cfg() → {"score": 評分設定, "auto": prefs["auto"], "price": 每小時美元, "tg": Telegram 開著嗎}
      prep(image_path, ui) → (RGBA, 檢查, info)              去背＋救援設定（app.prep_single）
      store_input(image_path, d, rgba) → RGBA                  存 input.png、cutout.png（app 的規則）
      frame(rgba) → (RGBA, 紀錄)                              給模型的那張（prefs prep.preframe）
      advice(ck, info) → Markdown
      gpu(key) → context manager，給 pipe                      app.ARB.use
      sample(pipe, rgba, steps, guidance, seed, on_step) → latent
      decode(pipe, latent, octree, decoder) → (trimesh, info)
      simplify(mesh, faces), thumb(mesh, path)
      write_entry(run, k, mesh, level, extra) → 作品編號        進作品庫（同一組、meta.auto、latent.npy）
      entry(gid) → {"view", "files", "detail", "meta"} 或 None
      mark(gid, **changes)                                     改 meta（best／candidate）
      refine(gid, run, k, ctx) → 新作品編號 或 None             第二階段（二次精修，app.refine_ultra）；沒裝 → None
      empty_cache(), is_oom(e), friendly_error(e)
      note_done(run, text, photo), note_fail(run, text)"""
    global API
    API = api


def _api():
    if API is None:
        raise RuntimeError("autoopt.bind() 還沒呼叫")
    return API


class Ctx(object):
    """呼叫的人（背景工作、測試）交進來的：進度、有沒有按停止、做好的作品。"""

    def __init__(self, progress=None, cancelled=None, add_entry=None):
        self._p, self._c, self._a = progress, cancelled, add_entry

    def progress(self, frac, text):
        if self._p is not None:
            self._p(frac, text)

    def cancelled(self):
        return bool(self._c()) if self._c is not None else False

    def add_entry(self, gid):
        if self._a is not None:
            self._a(gid)


# ───────────────────────── 檔案 ─────────────────────────

def root(out_dir=None):
    return os.path.join(out_dir or _api().out_dir, AUTO_DIR)


def run_dir(run_id, out_dir=None):
    import gallery_store as store
    if not isinstance(run_id, str) or not store.ID_RE.match(run_id):
        raise ValueError("不認得的自動優化編號：%r" % (run_id,))
    return os.path.join(root(out_dir), run_id)


def cand_dir(run, k):
    return os.path.join(run_dir(run["id"]), "c%02d" % int(k))


def load(run_id, out_dir=None):
    with open(os.path.join(run_dir(run_id, out_dir), RUN_FILE), encoding="utf-8") as fh:
        return json.load(fh)


def save(run):
    run["updated"] = _now()
    d = run_dir(run["id"])
    tmp = os.path.join(d, ".%s.tmp" % RUN_FILE)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(d, RUN_FILE))


def _now():
    import gallery_store as store
    return store.now_tpe().isoformat(timespec="seconds")


def mark_interrupted(run_id, out_dir=None):
    """程式重開時還沒做完的 → interrupted（可以「接著做」）。回傳有沒有改。"""
    try:
        run = load(run_id, out_dir)
    except (OSError, ValueError):
        return False
    if run.get("state") in ("done", "stopped", "failed", "interrupted"):
        return False
    run["state"] = "interrupted"
    run["stop_text"] = "程式重開了，這次自動優化沒有做完：按「接著做」，做好的候選不會重做。"
    for c in run.get("cands", []):
        if c.get("status") == "running":
            c["status"] = "interrupted"
    save(run)
    return True


# ───────────────────────── 計畫、時間、花費 ─────────────────────────

def rungs_for(mode, refiner=None):
    """這個模式越做越細的那幾級。有裝二次精修 → rungs_refiner（精細 → 超細）；沒裝 → rungs，拿掉「超細」。"""
    have = REFINER_ON if refiner is None else bool(refiner)
    m = MODES[mode]
    if have and m.get("rungs_refiner") is not None:
        return list(m["rungs_refiner"])
    return [r for r in m["rungs"] if r != "ultra"]


def mode_label(mode, refiner=None):
    have = REFINER_ON if refiner is None else bool(refiner)
    m = MODES[mode]
    return m.get("label_refiner") if have and m.get("label_refiner") else m["label"]


def budget_min(mode, refiner=None):
    have = REFINER_ON if refiner is None else bool(refiner)
    m = MODES[mode]
    return float(m.get("budget_min_refiner") if have and m.get("budget_min_refiner") else m["budget_min"])


def _plan_rungs(run):
    """這次執行（建立時就決定好的）要做哪幾級；舊的 run.json 沒有記 → 照目前的設定。"""
    rs = run.get("rungs_plan")
    return list(rs) if rs else rungs_for(run["mode"])


def typical(mode, out_dir, n=5, rungs=None):
    """這個模式最近 n 次做完的總秒數中位數；少於 2 次 → None。回傳 (秒, 次數)。
    rungs：只算做了同樣那幾級的（有沒有超細差好幾分鐘）；舊的 run.json 沒記 → 當作沒有超細。"""
    xs = []
    base = root(out_dir)
    try:
        names = sorted(os.listdir(base), reverse=True)
    except OSError:
        names = []
    for name in names:
        try:
            with open(os.path.join(base, name, RUN_FILE), encoding="utf-8") as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if rungs is not None:
            had = r.get("rungs_plan") or [x for x in MODES.get(r.get("mode"), MODES["standard"])["rungs"] if x != "ultra"]
            if ("ultra" in had) != ("ultra" in rungs):
                continue
        if r.get("mode") == mode and r.get("state") == "done" and (r.get("secs_total") or 0) > 0:
            xs.append(float(r["secs_total"]))
        if len(xs) >= n:
            break
    if len(xs) < 2:
        return None, len(xs)
    return statistics.median(xs), len(xs)


def guess_secs(mode, refiner=False, loaded=False):
    m = MODES[mode]
    s = 0 if loaded else GUESS["load"]
    s += m["per_round"] * m["max_rounds"] * GUESS["cand"]
    for r in rungs_for(mode, refiner):
        s += GUESS[r]
    return s


def _money(secs, price, usd_twd):
    if not price or price <= 0:
        return None, None
    usd = secs / 3600.0 * float(price)
    return usd, usd * float(usd_twd or 32.0)


def _mins(secs):
    m = secs / 60.0
    return "%.0f 分鐘" % m if m >= 1.5 else "%.0f 分鐘" % max(1, round(m))


def plan(mode, out_dir, price_usd_hr=0.0, usd_twd=32.0, refiner=None, tg=False, loaded=False):
    """按鈕上面那一行：會做什麼、大概多久、多少錢。回傳 {"secs", "known", "usd", "twd", "text"}。
    refiner：有沒有裝二次精修（None = REFINER_ON）。"""
    m = MODES[mode]
    refiner = REFINER_ON if refiner is None else bool(refiner)
    n = m["per_round"] * m["max_rounds"]
    rs = rungs_for(mode, refiner)
    t, known = typical(mode, out_dir, rungs=rs)
    secs = t if t else guess_secs(mode, refiner, loaded)
    steps = "最像照片的那個做成精細"
    if "finer" in rs:
        steps += " → 再做更細"
    if "ultra" in rs:
        steps += " → 超細（二次精修，約 %s）" % _mins(GUESS["ultra"])
    tries = ("最多試 %d 個種子" if m["max_rounds"] > 2 else "試 %d 個種子") % n
    s = "自動優化（%s）：%s → %s" % (MODE_ZH[mode], tries, steps)
    if "ultra" in m["rungs"] and "ultra" not in rs:
        s += "（沒有裝『超細』）"
    if t:
        s += "。預估 %s（依你之前 %d 次）" % (_mins(secs), known)
    else:
        lo = secs / 60.0
        s += "。第一次，時間是估的（大約 %d–%d 分鐘）" % (max(1, int(round(lo))), int(round(lo * 1.25)) + 1)
    usd, twd = _money(secs, price_usd_hr, usd_twd)
    if usd is not None:
        s += "、約 US$%.2f（NT$%.0f）" % (usd, twd)
    s += "。做的時候可以關掉網頁，" + ("做完 Telegram 會通知。" if tg else "做完會在這裡和作品庫。")
    return {"secs": secs, "known": known, "usd": usd, "twd": twd, "text": s}


# ───────────────────────── 建立一次執行 ─────────────────────────

def create(image_path, mode, ui):
    """去背（＋救援設定）→ 建 outputs/_auto/<編號>/、寫 run.json（state "new"）。回傳 run。
    ui：longest、faces_ui、repair、flat、keep_largest、grow、upscale、thin、seed（第一個種子）。"""
    import gallery_store as store
    api = _api()
    if mode not in MODES:
        raise ValueError("不認得的模式 %r" % mode)
    rgba, ck, pinfo = api.prep(image_path, ui)
    os.makedirs(root(), exist_ok=True)
    run_id, d = store.new_id(root())
    try:
        rgba = api.store_input(image_path, d, rgba)
        framed, finfo = api.frame(rgba)
        framed.save(os.path.join(d, "model-input.png"))
        bg = rgba.copy()
        from PIL import Image
        white = Image.new("RGBA", bg.size, (255, 255, 255, 255))
        white.alpha_composite(bg)
        prev = white.convert("RGB")
        prev.thumbnail((512, 512))
        prev.save(os.path.join(d, "cutout-preview.jpg"), "JPEG", quality=86)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    cfg = api.cfg()
    guidance = float(SAMPLE["guidance"])
    pinfo = dict(pinfo or {})
    pinfo["frame"] = finfo
    run = {"v": V, "id": run_id, "state": "new", "mode": mode, "model": "hunyuan21",
           "seed0": int(ui.get("seed") or 0), "created": _now(), "updated": _now(),
           "sample": {"steps": int(SAMPLE["steps"]), "guidance": guidance,
                      "guidance_alt": (cfg.get("auto") or {}).get("guidance_alt")},
           "draft": {"octree": DRAFT["octree"], "decoder": DRAFT["decoder"]},
           "print": {"longest": float(ui.get("longest") or 80), "repair": bool(ui.get("repair", True)),
                     "flat": float(ui.get("flat") or 0), "faces_ui": int(ui.get("faces_ui") or 0)},
           "prep": pinfo, "advice": api.advice(ck, pinfo), "group": None,
           "max_rounds": MODES[mode]["max_rounds"], "cands": [], "rounds": [], "pick": None, "rungs": [],
           "best_gid": None, "stop": None, "stop_text": None, "secs_total": 0.0, "cost_usd": None, "job": None,
           "plan_secs": plan(mode, api.out_dir, cfg.get("price") or 0, refiner=REFINER_ON)["secs"],
           "rungs_plan": rungs_for(mode), "budget_min": budget_min(mode)}
    save(run)
    return run


# ───────────────────────── 一個候選 ─────────────────────────

def _seed(run, k):
    per = MODES[run["mode"]]["per_round"]
    return int(run["seed0"]) + int(k)  # = seed0 + (round−1)·per_round + slot（k 就是這樣排的）


def _guidance(run, k):
    """第 2 輪起單數格用 guidance_alt（prefs auto.guidance_alt，實驗 E5 決定；null = 只換種子）。"""
    alt = (run.get("sample") or {}).get("guidance_alt")
    per = MODES[run["mode"]]["per_round"]
    rnd, slot = k // per + 1, k % per
    if alt and rnd >= 2 and slot % 2 == 1:
        return float(alt)
    return float(run["sample"]["guidance"])


def _cand(run, k):
    for c in run["cands"]:
        if c["k"] == k:
            return c
    return None


def _cutout(run):
    from PIL import Image
    return Image.open(os.path.join(run_dir(run["id"]), "cutout.png")).convert("RGBA")


def step_candidate(run, k, ctx, label=""):
    """第 k 個候選：取樣 → 草稿解碼 → 存 latent／draft.glb／縮圖 → 評分。結果寫進 run["cands"]（不丟例外，
    除了測試用的 Crash 和背景工作的取消）。"""
    api = _api()
    per = MODES[run["mode"]]["per_round"]
    c = _cand(run, k)
    if c is None:
        c = {"k": k}
        run["cands"].append(c)
        run["cands"].sort(key=lambda x: x["k"])
    c.update({"round": k // per + 1, "seed": _seed(run, k), "guidance": _guidance(run, k), "status": "running",
              "score": None, "faces": None, "secs": {}, "error": None})
    d = cand_dir(run, k)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    save(run)
    if api.fake and os.environ.get("IMG3D_FAKE_CRASH_AT", "") == str(k):
        raise Crash("（假）程式在第 %d 個候選死掉" % k)
    from PIL import Image
    framed = Image.open(os.path.join(run_dir(run["id"]), "model-input.png")).convert("RGBA")
    t0 = time.time()
    try:
        with api.gpu("hunyuan21") as pipe:
            def on_step(f):
                ctx.progress(_frac(run, k + 0.8 * float(f)), "%s：取樣 %d%%" % (label, round(100 * float(f))))
            latent = api.sample(pipe, framed, run["sample"]["steps"], c["guidance"], c["seed"], on_step)
            c["secs"]["sample"] = round(time.time() - t0, 1)
            t1 = time.time()
            ctx.progress(_frac(run, k + 0.85), "%s：取出草稿網格" % label)
            mesh, _info = api.decode(pipe, latent, run["draft"]["octree"], run["draft"]["decoder"])
            c["secs"]["decode"] = round(time.time() - t1, 1)
        hy21.save_latent(d, latent)
        if len(mesh.faces) > DRAFT["faces"]:
            mesh = api.simplify(mesh, DRAFT["faces"])
        mesh.export(os.path.join(d, "draft.glb"))
        api.thumb(mesh, os.path.join(d, "thumb.jpg"))
        t2 = time.time()
        ctx.progress(_frac(run, k + 0.92), "%s：評分" % label)
        sc = scoring.score_mesh(mesh, _cutout(run), "hunyuan21", run["print"]["longest"], api.cfg()["score"])
        c["secs"]["score"] = round(time.time() - t2, 1)
        if sc.get("error"):
            api.log("自動優化：第 %d 個候選評分失敗：%s" % (k, sc["error"]))
            sc = None
        c.update(status="done", score=sc, faces=int(len(mesh.faces)))
    except Exception as e:   # noqa: BLE001 — 一個候選失敗不影響其他的
        api.log("自動優化：第 %d 個候選（種子 %d）失敗：%r" % (k, c["seed"], e))
        if api.is_oom(e):
            api.empty_cache()
        c.update(status="failed", error=str(api.friendly_error(e)).splitlines()[0][:200])
    _spent(run)
    save(run)
    return c


# ───────────────────────── 挑、停 ─────────────────────────

def _ok(c):
    return c.get("status") == "done" and scoring.ok(c.get("score"))


def choose(run, cfg):
    """最高分的那個；第二名在 tie 以內 → 平手（平手時：扣分少的、細的地方保留多的、種子小的優先）。填 run["pick"]。"""
    tie = float(cfg["tie"])
    done = [c for c in run["cands"] if c.get("status") == "done"]
    scored = [c for c in done if _ok(c)]
    if not scored:
        if not done:
            run["pick"] = None
            return None
        c = done[0]
        run["pick"] = {"k": c["k"], "by": "score", "tie": False, "runner_up": None, "margin": None, "no_score": True}
        return run["pick"]
    scored.sort(key=lambda c: -c["score"]["total"])
    top = scored[0]["score"]["total"]
    tied = [c for c in scored if top - c["score"]["total"] <= tie]
    tied.sort(key=lambda c: (c["score"].get("pen") or 0, -(c["score"].get("thin_keep") or 0), c["seed"]))
    best = tied[0]
    others = [c for c in scored if c is not best]
    runner = max(others, key=lambda c: c["score"]["total"]) if others else None
    margin = round(best["score"]["total"] - runner["score"]["total"], 1) if runner else None
    run["pick"] = {"k": best["k"], "by": "score", "tie": len(tied) > 1,
                   "runner_up": runner["k"] if runner else None, "margin": margin}
    return run["pick"]


def _best_total(run, upto_round):
    xs = [c for c in run["cands"] if _ok(c) and c["round"] <= upto_round]
    if not xs:
        return None, None
    c = max(xs, key=lambda c: c["score"]["total"])
    return c["k"], c["score"]["total"]


def _elapsed(run):
    return float(run.get("secs_total") or 0.0)


def _spent(run):
    """這次執行（含之前中斷前的）花了幾秒。"""
    now = time.time()
    t = run.get("_t") or now
    run["secs_total"] = round(float(run.get("_base") or 0.0) + (now - t), 1)
    return run["secs_total"]


def stop_reason(run, cfg, now=None):
    """候選之間：按了停止 → cancel；時間到 → budget。其他（no_gain／max_rounds／all_failed）在 run() 裡判斷。"""
    if (now or 0) and False:
        return None
    return None


def _stop(run, code, cfg=None, extra=""):
    n_done = sum(1 for c in run["cands"] if c.get("status") == "done")
    min_gain = float((cfg or scoring.DEFAULTS)["min_gain"])
    if code == "no_gain":
        r = run["rounds"][-1]
        txt = "停止：第 %d 輪最好的還是 %.1f 分，沒有比第 %d 輪進步（要多 %.1f 分才算）。" % (
            r["r"], r["best"] if r["best"] is not None else 0, r["r"] - 1, min_gain)
    elif code == "max_rounds":
        txt = "停止：已經試了 %d 個（這個模式的上限）。" % len(run["cands"])
    elif code == "budget":
        txt = "停止：時間到了（%d 分鐘上限），已經做好的都留著。" % _budget(run)
    elif code == "cancel":
        txt = "你按了停止。做好的 %d 個候選都留著，可以挑一個繼續。" % n_done
    elif code == "all_failed":
        txt = "連續失敗，先停下來：" + extra
    elif code == "ask":
        txt = "候選做好了：分數只比輪廓，這種照片請自己看縮圖挑一個，再按「改用這個候選」。"
    else:
        txt = extra or code
    run["stop"], run["stop_text"] = code, txt
    return txt


def _budget(run):
    return float(run.get("budget_min") or MODES[run["mode"]]["budget_min"])


def _budget_over(run):
    return _spent(run) >= 60.0 * _budget(run)


# ───────────────────────── 主流程 ─────────────────────────

def _begin(run):
    run["_base"] = float(run.get("secs_total") or 0.0)
    run["_t"] = time.time()


def _frac(run, units):
    m = MODES[run["mode"]]
    n = max(1, m["per_round"] * int(run.get("max_rounds") or m["max_rounds"]))
    rs = _plan_rungs(run)
    cand_w = n * GUESS["cand"]
    lad_w = sum(GUESS[r] for r in rs) or 1
    tot = cand_w + lad_w
    if units <= n:
        return max(0.0, min(0.99, units * GUESS["cand"] / tot))
    return max(0.0, min(0.99, (cand_w + (units - n) * lad_w / max(1, len(rs))) / tot))


def run(run_id, ctx):
    """產生器（背景工作的本體）。從 run.json 接著做；做完的 run 再跑一次什麼都不做。"""
    api = _api()
    r = load(run_id)
    if r.get("state") == "done":
        yield payload(r)
        return
    _begin(r)
    cfg = api.cfg()["score"]
    m = MODES[r["mode"]]
    per = m["per_round"]
    if r.get("state") in ("new", "interrupted", "failed", "stopped") and r.get("pick") and r.get("rungs") and \
            r.get("state") != "new" and any(x.get("status") == "done" for x in r["rungs"]):
        # 候選都做完、精細那一級做到一半 → 直接接著做越來越細
        r["state"] = "ladder"
        save(r)
        yield from climb(r, ctx)
        return
    r.update(state="sampling", stop=None, stop_text=None)
    for c in r["cands"]:
        if c.get("status") in ("running", "interrupted") or (
                c.get("status") == "done" and not os.path.exists(os.path.join(cand_dir(r, c["k"]), hy21.LATENT_FILE))):
            c["status"] = "redo"
    save(r)
    yield payload(r)
    fails = 0
    stop = None
    last_err = ""
    max_rounds = int(r.get("max_rounds") or m["max_rounds"])
    for rnd in range(1, max_rounds + 1):
        for slot in range(per):
            k = (rnd - 1) * per + slot
            c = _cand(r, k)
            if c is not None and c.get("status") in ("done", "failed"):
                continue
            if ctx.cancelled():
                stop = "cancel"
                break
            if _budget_over(r):
                stop = "budget"
                break
            label = "第 %d 輪・第 %d／%d 個（種子 %d）" % (rnd, slot + 1, per, _seed(r, k))
            r["phase"] = label
            c = step_candidate(r, k, ctx, label)
            if c["status"] == "failed":
                fails += 1
                last_err = c.get("error") or ""
            else:
                fails = 0
            yield payload(r)
            if fails >= 2:
                stop = "all_failed"
                break
        if stop:
            break
        bk, best = _best_total(r, rnd)
        prev = _best_total(r, rnd - 1)[1] if rnd > 1 else None
        gain = None if prev is None or best is None else round(best - prev, 1)
        r["rounds"] = [x for x in r["rounds"] if x["r"] != rnd] + [{"r": rnd, "best_k": bk, "best": best,
                                                                    "gain": gain}]
        r["rounds"].sort(key=lambda x: x["r"])
        save(r)
        if rnd >= 2 and (gain is None or gain < float(cfg["min_gain"])):
            stop = "no_gain"
            break
        if rnd == max_rounds:
            stop = "max_rounds"
    if stop == "all_failed" or not any(c.get("status") == "done" for c in r["cands"]):
        _stop(r, "all_failed", cfg, last_err or "沒有一個候選做成功")
        return (yield from _fail(r))
    _stop(r, stop or "max_rounds", cfg)
    choose(r, cfg)
    if stop == "cancel":
        r["state"] = "stopped"
        _spent(r)
        save(r)
        yield payload(r)
        return
    if m.get("ask"):
        _stop(r, "ask", cfg)
        r["state"] = "stopped"
        _spent(r)
        save(r)
        yield payload(r)
        return
    r["state"] = "ladder"
    save(r)
    yield from climb(r, ctx)


def _fail(r):
    api = _api()
    r["state"] = "failed"
    _spent(r)
    save(r)
    try:
        api.note_fail(r, "自動優化（%s）：%s" % (MODE_ZH[r["mode"]], r["stop_text"]))
    except Exception as e:   # noqa: BLE001
        api.log("自動優化通知失敗：%r" % e)
    yield payload(r)


def _rung(r, name):
    for x in r["rungs"]:
        if x["rung"] == name:
            return x
    return None


def _decode_rung(r, k, name):
    api = _api()
    latent = hy21.load_latent(cand_dir(r, k))
    if latent is None:
        raise RuntimeError("第 %d 個候選的形狀（latent.npy）不見了" % k)
    spec = RUNGS[name]
    with api.gpu("hunyuan21") as pipe:
        mesh, info = api.decode(pipe, latent, spec["octree"], spec["decoder"] or hy21.FINE_DECODER)
    return mesh, info


def climb(r, ctx):
    """越做越細：精細 → 更細 →（超細）。每一級做完就 yield。已經做好的那一級（接著做時）跳過。"""
    api = _api()
    cfg = api.cfg()["score"]
    if r.get("pick") is None:
        choose(r, cfg)
    k = r["pick"]["k"]
    names = _plan_rungs(r)
    for i, name in enumerate(names):
        rec = _rung(r, name)
        if rec is not None and rec.get("status") in ("done", "failed"):
            if rec.get("status") == "failed":
                break
            continue
        if ctx.cancelled():
            _stop(r, "cancel", cfg)
            r["stop_text"] = "你按了停止。做好的那幾級和候選都留著。"
            break
        if name != "fine" and _budget_over(r):
            _stop(r, "budget", cfg)
            break
        prev = [x for x in r["rungs"] if x.get("status") == "done"]
        r["phase"] = "%s（%s）" % (RUNG_ZH[name], "網格 %d" % RUNGS[name]["octree"] if name in RUNGS else
                                  "二次精修，約 %s" % _mins(GUESS["ultra"]))
        ctx.progress(_frac(r, MODES[r["mode"]]["per_round"] * int(r.get("max_rounds") or 1) + i),
                     "做%s" % RUNG_ZH[name])
        rec = {"rung": name, "status": "running", "k": k}
        r["rungs"] = [x for x in r["rungs"] if x["rung"] != name] + [rec]
        save(r)
        yield payload(r)
        t0 = time.time()
        try:
            if name == "ultra":
                # 二次精修：app 那邊一次做完（背景程式 → 簡化 → 修補 → 報告 → 評分 → 細節圖），回傳新的一筆
                n0 = MODES[r["mode"]]["per_round"] * int(r.get("max_rounds") or 1) + i
                lo, hi = _frac(r, n0), _frac(r, n0 + 1)

                def prog(f, desc="", _lo=lo, _hi=hi):
                    ctx.progress(_lo + (_hi - _lo) * max(0.0, min(1.0, float(f))), "超細：" + str(desc or ""))
                gid = api.refine(prev[-1]["gid"], r, k, prog) if prev else None
                if gid is None:
                    raise RuntimeError("沒有裝『超細』（二次精修）")
            else:
                mesh, info = _decode_rung(r, k, name)
                gid = api.write_entry(r, k, mesh, name, {"decode": info, "secs": time.time() - t0})
            ctx.add_entry(gid)
            ent = api.entry(gid) or {}
            meta = ent.get("meta") or {}
            rec.update(status="done", gid=gid, score=(meta.get("score") or {}).get("total"),
                       secs=round(time.time() - t0, 1), faces=(meta.get("result") or {}).get("faces"),
                       thin_p5_mm=((((meta.get("result") or {}).get("print") or {}).get("thin") or {}).get("p5_mm")),
                       shells=(((meta.get("result") or {}).get("print") or {}).get("shells")))
            if r["group"] is None:
                r["group"] = gid
            if name == "fine":
                rec.update(verdict="base")
            else:
                _judge(r, rec, prev[-1] if prev else None, cfg)
        except Exception as e:   # noqa: BLE001
            api.log("自動優化：%s 失敗：%r" % (RUNG_ZH[name], e))
            if api.is_oom(e):
                api.empty_cache()
            msg = str(api.friendly_error(e)).splitlines()[0][:200]
            rec.update(status="failed", verdict="failed", why=msg, secs=round(time.time() - t0, 1))
            if name == "fine":
                _draft_fallback(r, k)
                _stop(r, "failed", cfg, "精細這一級失敗：" + msg)
                save(r)
                return (yield from _fail(r))
            if api.is_oom(e) or "記憶體" in msg:
                rec["why"] = "%s這一級顯示記憶體不足，%s那一件還在" % (RUNG_ZH[name], RUNG_ZH[prev[-1]["rung"]])
            _spent(r)
            save(r)
            yield payload(r)
            break
        _spent(r)
        save(r)
        yield payload(r)
    yield from _finish(r)


def _judge(r, rec, prev, cfg):
    """這一級有沒有比上一級好。更細（同一個 latent）：看表面差幾 mm＋沒有變差；超細（另一個模型）：輪廓不能掉。"""
    api = _api()
    ent_prev = api.entry(prev["gid"]) or {}
    ent_new = api.entry(rec["gid"]) or {}
    tie = float(cfg["tie"])
    sp, sn = prev.get("score"), rec.get("score")
    if rec["rung"] == "finer":
        try:
            import trimesh
            a = trimesh.load(ent_prev["glb"], force="mesh", process=False)
            b = trimesh.load(ent_new["glb"], force="mesh", process=False)
            rec["delta"] = scoring.geom_delta(a, b, r["print"]["longest"])
        except Exception as e:   # noqa: BLE001
            api.log("自動優化：更細的差距量不出來：%r" % e)
            rec["delta"] = None
        p95 = float((rec.get("delta") or {}).get("p95_mm") or 0.0)
        same = float(cfg["same_mm"])
        worse = []
        if sp is not None and sn is not None and sn < sp - tie:
            worse.append("分數低了 %.1f 分" % (sp - sn))
        if (rec.get("shells") or 1) > (prev.get("shells") or 1):
            worse.append("多了 %d 塊" % ((rec.get("shells") or 1) - (prev.get("shells") or 1)))
        tp, tn = prev.get("thin_p5_mm"), rec.get("thin_p5_mm")
        if tp and tn and tn < 0.9 * tp:
            worse.append("最薄的地方從 %.1f mm 變 %.1f mm" % (tp, tn))
        if p95 < same:
            rec.update(verdict="same", why="更細跟精細幾乎一樣（95 %% 的表面相差不到 %.2f mm）→ 留精細，檔案比較小" % same)
        elif worse:
            rec.update(verdict="worse", why="更細反而變差（%s）→ 留精細" % "、".join(worse))
        else:
            rec.update(verdict="better", why="跟精細比，表面最多差 %.2f mm（95 %% 的點在這以內）→ 用這個" % p95)
        return
    # 超細：輪廓不能掉超過 guard_drop、修補不能用到最後手段、殼不能多超過 1 塊
    verdict, why = ultra_guard(ent_prev.get("meta") or {}, ent_new.get("meta") or {}, cfg,
                               RUNG_ZH.get(prev["rung"], "原本那個"))
    rec.update(verdict=verdict, why=why, score_before=sp)


def guard_parts(meta):
    """作品的 meta → 判斷要用的幾個數字：(輪廓分數, 總分, 殼數, 修補有沒有用到最後手段)。"""
    sc = meta.get("score") or {}
    pr = ((meta.get("result") or {}).get("print") or {})
    steps = ((meta.get("metrics") or {}).get("repair_steps") or [])
    return sc.get("sil"), sc.get("total"), pr.get("shells"), "voxel" in steps


def ultra_guard(prev_meta, new_meta, cfg, prev_name="原本那個"):
    """二次精修（超細）的把關：是另一個模型重新長細節，可能跑掉，所以
      1. 輪廓（sil，跟照片比）不能比原本的低超過 cfg["guard_drop"] 分；量不到分數 → 不採用
      2. 列印前修補不能用到最後手段（重建外殼，會把細節磨掉）
      3. 殼（分開的塊）不能比原本多超過 1 塊
      4. 表面不能跑掉：憑空長出來的、或不見的，都不能超過 cfg["guard_drift"]（score.drift；沒量到就不看）
    回傳 (verdict, 一句話)：better = 當成結果；worse = 只留在作品庫當候選。"""
    s_prev, t_prev, sh_prev, _v = guard_parts(prev_meta or {})
    s_new, t_new, sh_new, voxel = guard_parts(new_meta or {})
    drop_lim = float((cfg or scoring.DEFAULTS).get("guard_drop", scoring.DEFAULTS["guard_drop"]))
    if s_new is None:
        return "worse", "超細這一件量不到輪廓分數，不確定有沒有跑掉 → 留%s（超細那件在作品庫當候選）" % prev_name
    drop = float(s_prev or 0) - float(s_new)
    if s_prev is not None and drop > drop_lim:
        return "worse", ("超細這一級的輪廓跟照片差比較多（−%.1f 分，容許 %.1f）→ 留%s（超細那件在作品庫當候選）"
                         % (drop, drop_lim, prev_name))
    dr = (new_meta or {}).get("ultra", {}).get("drift") or {}
    lim = float((cfg or scoring.DEFAULTS).get("guard_drift", scoring.DEFAULTS["guard_drift"]))
    if float(dr.get("new") or 0) > lim:
        return "worse", ("超細這一件有 %.1f %% 的表面離原本的形狀很遠（憑空長出東西，容許 %.1f %%）→ 留%s（超細那件在作品庫當候選；"
                         "可以換個種子再精修）" % (100 * float(dr["new"]), 100 * lim, prev_name))
    if float(dr.get("lost") or 0) > lim:
        return "worse", ("原本的形狀有 %.1f %% 在超細這一件不見了（容許 %.1f %%）→ 留%s（超細那件在作品庫當候選；"
                         "可以換個種子再精修）" % (100 * float(dr["lost"]), 100 * lim, prev_name))
    if voxel:
        return "worse", "超細這一件破得太厲害，列印前要整個重建外殼（細節會被磨掉）→ 留%s" % prev_name
    if (sh_new or 1) > (sh_prev or 1) + 1:
        return "worse", "超細這一件多了 %d 塊分開的東西 → 留%s" % ((sh_new or 1) - (sh_prev or 1), prev_name)
    if s_prev is None:
        return "better", "輪廓 %.0f 分（原本的沒有分數可以比）→ 用這個" % float(s_new)
    return "better", "輪廓沒有跑掉（%.0f → %.0f 分）→ 用這個" % (float(s_prev), float(s_new))


def _draft_fallback(r, k):
    """精細那一級失敗：把候選的草稿網格存成一筆草稿，使用者至少有東西。"""
    api = _api()
    try:
        import trimesh
        mesh = trimesh.load(os.path.join(cand_dir(r, k), "draft.glb"), force="mesh", process=False)
        gid = api.write_entry(r, k, mesh, "draft", {"secs": 0})
        r["rungs"].append({"rung": "draft", "status": "done", "gid": gid, "verdict": "base", "k": k})
        if r["group"] is None:
            r["group"] = gid
    except Exception as e:   # noqa: BLE001
        api.log("自動優化：草稿也存不了：%r" % e)


def _finish(r):
    """標出最好的那一級（auto.best、不是候選），其他級是候選；比較圖、花費、Telegram。"""
    api = _api()
    done = [x for x in r["rungs"] if x.get("status") == "done"]
    best = None
    for x in done:
        if x.get("verdict") in ("base", "better"):
            best = x
    tried = sum(1 for c in r["cands"] if c.get("status") == "done")
    for x in done:
        api.mark(x["gid"], best=(x is best), tried=tried, stop=r.get("stop"))
    r["best_gid"] = best["gid"] if best else None
    details = [(api.entry(x["gid"]) or {}).get("detail") for x in done]
    details = [p for p in details if p]
    if details:
        try:
            import render
            out = render.compare_strip(details, os.path.join(run_dir(r["id"]), "strip.jpg"))
            r["strip"] = "strip.jpg" if out else None
        except Exception as e:   # noqa: BLE001
            api.log("比較圖失敗：%r" % e)
    if r.get("stop") not in ("cancel",) or best is not None:
        r["state"] = "done" if r.get("stop") != "cancel" else "stopped"
    secs = _spent(r)
    price = float(api.cfg().get("price") or 0)
    r["cost_usd"] = round(secs / 3600.0 * price, 3) if price > 0 else None
    save(r)
    if r["state"] == "done":
        try:
            api.note_done(r, done_text(r), os.path.join(run_dir(r["id"]), "strip.jpg") if r.get("strip") else None)
        except Exception as e:   # noqa: BLE001
            api.log("自動優化通知失敗：%r" % e)
    yield payload(r)


def done_text(r):
    """Telegram：「✅ 自動優化（標準）：試了 8 個，最好 83 分 → 精細 → 更細（用更細）。花了 8 分 05 秒，約 US$0.09。」"""
    tried = sum(1 for c in r["cands"] if c.get("status") == "done")
    pk = r.get("pick") or {}
    c = _cand(r, pk.get("k")) if pk else None
    best = ("，最好 %.0f 分" % c["score"]["total"]) if c is not None and _ok(c) else ""
    chain = " → ".join(RUNG_ZH[x["rung"]] for x in r["rungs"] if x.get("status") == "done")
    use = [x for x in r["rungs"] if x.get("gid") == r.get("best_gid")]
    s = "✅ 自動優化（%s）：試了 %d 個%s → %s" % (MODE_ZH[r["mode"]], tried, best, chain)
    if use:
        s += "（用%s）" % RUNG_ZH[use[0]["rung"]]
    s += "。花了 %s" % _dur(r.get("secs_total") or 0)
    if r.get("cost_usd") is not None:
        s += "，約 US$%.2f" % r["cost_usd"]
    return s + "。"


def _dur(secs):
    secs = int(round(secs))
    return "%d 分 %02d 秒" % (secs // 60, secs % 60) if secs >= 60 else "%d 秒" % secs


def promote(run_id, k, ctx):
    """使用者改挑第 k 個候選：用它重新做精細／更細（新的作品在同一組；之前做的那幾級變成候選）。"""
    api = _api()
    r = load(run_id)
    c = _cand(r, int(k))
    if c is None or c.get("status") != "done":
        raise ValueError("第 %s 個候選沒有做好，不能用" % k)
    _begin(r)
    for x in r["rungs"]:
        if x.get("gid"):
            api.mark(x["gid"], best=False)
    old = [x for x in r["rungs"] if x.get("gid")]
    r["old_rungs"] = (r.get("old_rungs") or []) + old
    r["rungs"], r["best_gid"] = [], None
    margin = None
    if _ok(c):
        others = [x for x in r["cands"] if _ok(x) and x is not c]
        if others:
            margin = round(c["score"]["total"] - max(x["score"]["total"] for x in others), 1)
    r["pick"] = {"k": int(k), "by": "user", "tie": False, "runner_up": None, "margin": margin}
    r.update(state="ladder", stop=None, stop_text="你改挑了種子 %d，用它重新做。" % c["seed"])
    save(r)
    yield payload(r)
    yield from climb(r, ctx)


def extend(run_id, ctx):
    """再多試一輪（4 個種子）；挑的換了才重新做精細／更細。"""
    api = _api()
    r = load(run_id)
    m = MODES[r["mode"]]
    rounds_done = max([c["round"] for c in r["cands"]] or [0])
    if rounds_done >= MAX_ROUNDS_TOTAL:
        raise ValueError("已經試了 %d 輪，不能再多了" % rounds_done)
    _begin(r)
    cfg = api.cfg()["score"]
    old_pick = (r.get("pick") or {}).get("k")
    rnd = rounds_done + 1
    r["max_rounds"] = rnd
    r.update(state="sampling", stop=None, stop_text=None)
    save(r)
    yield payload(r)
    fails = 0
    for slot in range(m["per_round"]):
        k = (rnd - 1) * m["per_round"] + slot
        if ctx.cancelled():
            _stop(r, "cancel", cfg)
            break
        label = "第 %d 輪・第 %d／%d 個（種子 %d）" % (rnd, slot + 1, m["per_round"], _seed(r, k))
        r["phase"] = label
        c = step_candidate(r, k, ctx, label)
        fails = fails + 1 if c["status"] == "failed" else 0
        yield payload(r)
        if fails >= 2:
            break
    bk, best = _best_total(r, rnd)
    prev = _best_total(r, rnd - 1)[1]
    gain = None if prev is None or best is None else round(best - prev, 1)
    r["rounds"] = [x for x in r["rounds"] if x["r"] != rnd] + [{"r": rnd, "best_k": bk, "best": best, "gain": gain}]
    choose(r, cfg)
    if r.get("stop") == "cancel":
        r["state"] = "stopped"
        save(r)
        yield payload(r)
        return
    if r["pick"] and r["pick"]["k"] != old_pick:
        for x in r["rungs"]:
            if x.get("gid"):
                api.mark(x["gid"], best=False)
        r["old_rungs"] = (r.get("old_rungs") or []) + [x for x in r["rungs"] if x.get("gid")]
        r["rungs"], r["best_gid"] = [], None
        r["stop_text"] = "多試的那一輪有更好的（種子 %d），用它重新做。" % _seed(r, r["pick"]["k"])
        r["state"] = "ladder"
        save(r)
        yield from climb(r, ctx)
        return
    r["stop_text"] = "多試的 %d 個沒有比較好（要多 %.1f 分才算），結果不變。" % (m["per_round"], float(cfg["min_gain"]))
    r["state"] = "done"
    _spent(r)
    save(r)
    yield payload(r)


# ───────────────────────── 給網頁的 payload ─────────────────────────

def _cand_md(c, star):
    if c.get("status") == "failed":
        return "| %d | — | — | — | 失敗：%s |" % (c["seed"], (c.get("error") or "").replace("|", "／")[:80])
    if c.get("status") != "done":
        return "| %d | … | | | %s |" % (c["seed"], "做到一半（接著做時會重做）" if c.get("status") != "running" else "做的中")
    sc = c.get("score") or {}
    if not scoring.ok(sc):
        return "| %d%s | — | — | — | 沒有分數 |" % (c["seed"], " ★" if star else "")
    note = scoring.pen_text(sc.get("pen_why"))
    if sc.get("pen"):
        note += "（−%g）" % sc["pen"]
    if c.get("guidance") and abs(float(c["guidance"]) - float(SAMPLE["guidance"])) > 1e-6:
        note = ("guidance %g；" % c["guidance"]) + note
    tk = "%.0f %%" % (100 * sc["thin_keep"]) if sc.get("thin_keep") is not None else "—"
    return "| %d%s | %.1f | %.0f | %s | %s |" % (c["seed"], " ★" if star else "", sc["total"], sc["sil"], tk, note)


def _rung_line(x, faces_fmt=True):
    name = RUNG_ZH.get(x["rung"], x["rung"])
    oct_ = RUNGS.get(x["rung"], {}).get("octree")
    head = "- %s%s：" % (name, "（%d）" % oct_ if oct_ else "")
    if x.get("status") == "running":
        return head + "做的中…"
    if x.get("status") == "failed":
        return head + "失敗：" + (x.get("why") or "")
    bits = []
    if x.get("faces"):
        bits.append("%s 面" % format(int(x["faces"]), ","))
    if x.get("thin_p5_mm"):
        bits.append("最薄 %.1f mm" % x["thin_p5_mm"])
    s = head + "、".join(bits)
    if x.get("verdict") == "better":
        s += "，" + (x.get("why") or "") .replace("→ 用這個", "") + " → **用這個**"
    elif x.get("verdict") in ("same", "worse"):
        s += "，" + (x.get("why") or "")
    return s


def payload_md(r, best_k=None):
    m = MODES[r["mode"]]
    st = r.get("state")
    spent = float(r.get("secs_total") or 0)
    price = float((_api().cfg().get("price") or 0)) if API is not None else 0.0
    money = ("（約 US$%.2f）" % (spent / 3600.0 * price)) if price > 0 else ""
    out = []
    tried = [c for c in r["cands"] if c.get("status") == "done"]
    pk = r.get("pick") or {}
    if st in ("done",):
        c = _cand(r, pk.get("k")) if pk else None
        s = "**完成**：試了 %d 個" % len(tried)
        if c is not None and _ok(c):
            s += "，%s種子 %d（%.1f 分" % ("你挑了" if pk.get("by") == "user" else "挑了", c["seed"], c["score"]["total"])
            if pk.get("tie"):
                s += "，跟第二名差不多"
            elif pk.get("margin") is not None and pk.get("by") != "user":
                s += "，比第二名高 %.1f 分" % pk["margin"]
            s += "）"
        out.append(s + "。")
    elif st in ("stopped", "failed", "interrupted"):
        out.append("**%s**（%s）" % ({"stopped": "停下來了", "failed": "失敗", "interrupted": "中斷"}[st],
                                    MODE_ZH[r["mode"]]))
    else:
        eta = max(0.0, float(r.get("plan_secs") or guess_secs(r["mode"])) - spent)
        out.append("**自動優化（%s）** %s　已經 %s%s　大概還要 %s" % (
            MODE_ZH[r["mode"]], r.get("phase") or "準備中", _dur(spent), money,
            _dur(eta) if eta >= 60 else "不到 1 分鐘"))
    if r.get("stop_text"):
        out.append(r["stop_text"])
    if pk.get("tie") and st in ("done", "stopped"):
        out.append("前兩名差不多，兩個縮圖都看一眼；喜歡另一個就點它，按「改用這個候選」。")
    for x in r["rungs"]:
        out.append(_rung_line(x))
    if st == "done":
        line = "花了 %s" % _dur(spent)
        if r.get("cost_usd") is not None:
            line += "，約 US$%.2f" % r["cost_usd"]
            try:
                twd = float((_api().cfg().get("auto") or {}).get("usd_twd") or 32.0)
                line += "（NT$%.0f）" % (r["cost_usd"] * twd)
            except Exception:   # noqa: BLE001
                pass
        if r.get("plan_secs"):
            line += "；預估是 %s" % _mins(float(r["plan_secs"]))
        out.append(line + "。")
    if r["cands"]:
        out += ["", "| 種子 | 分數 | 輪廓 | 細的地方 | 備註 |", "|---|---|---|---|---|"]
        for c in r["cands"]:
            out.append(_cand_md(c, c["k"] == best_k))
        out.append("")
        out.append(scoring.EXPLAIN.strip("（）") + "。")
    return "\n".join(out)


def payload(r):
    """畫面要用的 dict（只有 JSON 型別；路徑都是 OUT_DIR 底下的絕對路徑）。"""
    d = run_dir(r["id"])
    pk = r.get("pick") or {}
    best_k = pk.get("k")
    if best_k is None:
        sc = [c for c in r["cands"] if _ok(c)]
        if sc:
            best_k = max(sc, key=lambda c: c["score"]["total"])["k"]
    cands = []
    for c in r["cands"]:
        th = os.path.join(d, "c%02d" % c["k"], "thumb.jpg")
        cands.append({"k": c["k"], "seed": c["seed"], "status": c.get("status"),
                      "total": (c.get("score") or {}).get("total"), "thumb": th if os.path.exists(th) else None,
                      "draft": os.path.join(d, "c%02d" % c["k"], "draft.glb"), "star": c["k"] == best_k})
    best = None
    gid = r.get("best_gid") or next((x["gid"] for x in reversed(r["rungs"]) if x.get("gid")), None)
    if gid and API is not None:
        e = API.entry(gid)
        if e:
            best = {"gid": gid, "view": e.get("view"), "files": e.get("files") or [], "detail": e.get("detail"),
                    "info": e.get("info")}
    m = MODES[r["mode"]]
    n_plan = m["per_round"] * int(r.get("max_rounds") or m["max_rounds"])
    spent = float(r.get("secs_total") or 0)
    price = float((API.cfg().get("price") or 0)) if API is not None else 0.0
    rounds_done = max([c["round"] for c in r["cands"]] or [0])
    return {"kind": "auto", "run": r["id"], "state": r.get("state"), "mode": r["mode"], "phase": r.get("phase"),
            "frac": round(_frac(r, len([c for c in r["cands"] if c.get("status") in ("done", "failed")])
                                + len([x for x in r["rungs"] if x.get("status") == "done"])), 3)
            if r.get("state") not in ("done",) else 1.0,
            "eta_s": max(0, int(float(r.get("plan_secs") or 0) - spent)), "spent_s": int(spent),
            "spent_usd": round(spent / 3600.0 * price, 3) if price > 0 else None,
            "md": payload_md(r, best_k), "cands": cands, "n_plan": n_plan,
            "pick": {"k": pk.get("k"), "tie": bool(pk.get("tie")), "by": pk.get("by")} if pk else None,
            "rungs": [{"rung": x["rung"], "gid": x.get("gid"), "verdict": x.get("verdict"), "status": x.get("status")}
                      for x in r["rungs"]],
            "best": best, "strip": os.path.join(d, "strip.jpg") if r.get("strip") else None,
            "stop_text": r.get("stop_text"), "cut": os.path.join(d, "cutout-preview.jpg"),
            "advice": r.get("advice") or "", "rounds_done": rounds_done,
            "can_more": r.get("state") in ("done", "stopped") and rounds_done < MAX_ROUNDS_TOTAL,
            "resumable": r.get("state") in ("interrupted", "failed")}


# ───────────────────────── 清理 ─────────────────────────

def cleanup(out_dir, days=KEEP_DAYS, log=print):
    """超過 days 天的執行：刪掉候選資料夾（c00/…），run.json 和去背圖留著；作品庫不動。回傳清了幾個執行。"""
    base = root(out_dir)
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    limit = time.time() - float(days) * 86400
    n = 0
    for name in names:
        d = os.path.join(base, name)
        p = os.path.join(d, RUN_FILE)
        try:
            if not os.path.isfile(p) or os.path.getmtime(p) >= limit:
                continue
        except OSError:
            continue
        gone = False
        for sub in os.listdir(d):
            if len(sub) == 3 and sub.startswith("c") and sub[1:].isdigit() and os.path.isdir(os.path.join(d, sub)):
                shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
                gone = True
        if gone:
            n += 1
    if n:
        log("自動優化：清掉 %d 個舊執行的候選資料夾" % n)
    return n


def latest_runs(out_dir, n=3):
    """最新 n 個執行的 run.json 路徑（紀錄包用）。"""
    base = root(out_dir)
    try:
        names = sorted((x for x in os.listdir(base) if os.path.isfile(os.path.join(base, x, RUN_FILE))), reverse=True)
    except OSError:
        return []
    return [os.path.join(base, x, RUN_FILE) for x in names[:n]]
