# -*- coding: utf-8 -*-
"""作品庫：outputs/ 底下每次生成一個資料夾，裡面一個 meta.json。

  outputs/20261117-153012-a3f/
    meta.json        最後才寫（先寫暫存檔再改名），有它才算完整的一筆
    input.png        原圖（多張模式：input-front.png …；文字模式：AI 畫的那張）
    cutout.png       真正餵給模型的去背圖（多張：cutout-front.png …）
    thumb.jpg        384px 縮圖（去背圖貼白底）
    <id>.glb         原始模型（檔名帶 id，手機下載時才分得出來）
    <id>-80mm.stl    列印用，可以有好幾個尺寸
    <id>-raw.glb     修補前的原始模型（修補有改到東西才有）
    preview.glb      面數太多時另存一份 5 萬面的，給手機預覽用

meta.json 另外有（2026-11-17 第二版起）：prep（去背／放大／檢查）、repair（修補步驟）、
result.print（列印報告）、metrics（各階段秒數、顯示記憶體高峰）、candidate（「一次產生幾個」沒選的）、
rating（1–5 星）、refined_from（「用精細模式重做」的來源）。
第三版起（都可以沒有）：params.auto（模型是「自動」選的）、prep.measures（上傳檢查的原始數字）、
splits（切成兩半）、analysis（列印分析，依尺寸）、repair.steps[].method（最後手段用了哪個方法）。
第五輪起（都可以沒有）：files.latent＋latent（Hunyuan3D-2.1 的形狀，可以再細一級）、score（自動評分）、
files.detail（細節圖）、redecode（再細一級的來源和差距）、auto（自動優化：run、rung、cand、seed、best、tried、stop）。
outputs/_auto/<編號>/ 是自動優化的候選（不是作品庫的一筆）。

沒有資料庫：列表就是掃 outputs/*/meta.json。只用標準函式庫＋Pillow。
"""
import json
import os
import re
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone

from PIL import Image

TPE = timezone(timedelta(hours=8), "Asia/Taipei")   # 台灣沒有日光節約，固定 +8 就好
ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{3}$")
OLD_RE = re.compile(r"^(\d{8}-\d{6})(.*)$")
SCHEMA = 1
APP_VERSION = "2026-11-30.7"

MODEL_LABELS = {
    "triposg": "TripoSG",
    "hunyuan2mv": "Hunyuan3D-2mv",
    "hunyuan21": "Hunyuan3D-2.1",
    "trellis2": "TRELLIS.2",
    "unknown": "（舊資料）",
}


def now_tpe():
    return datetime.now(TPE)


def new_id(out_dir):
    """<台灣時間 YYYYMMDD-HHMMSS>-<3 個十六進位字>，並建立資料夾。"""
    stamp = now_tpe().strftime("%Y%m%d-%H%M%S")
    for _ in range(50):
        gid = "%s-%s" % (stamp, uuid.uuid4().hex[:3])
        d = os.path.join(out_dir, gid)
        try:
            os.makedirs(d)
            return gid, d
        except FileExistsError:
            continue
    raise RuntimeError("建不出新的資料夾")


def entry_dir(out_dir, gid):
    """只接受合法 id，而且一定要是 out_dir 底下的直接子資料夾；不合法回傳 None。"""
    if not isinstance(gid, str) or not ID_RE.match(gid):
        return None
    root = os.path.realpath(out_dir)
    d = os.path.realpath(os.path.join(root, gid))
    if os.path.dirname(d) != root or not os.path.isdir(d):
        return None
    return d


def write_meta(d, meta):
    tmp = os.path.join(d, ".meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(d, "meta.json"))


def read_meta(d):
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def base_meta(gid, mode, model, group=None):
    return {
        "id": gid,
        "schema": SCHEMA,
        "created": now_tpe().isoformat(timespec="seconds"),
        "mode": mode,                       # single | multi | text
        "model": model,                     # triposg | hunyuan2mv | hunyuan21 | trellis2
        "model_label": MODEL_LABELS.get(model, model),
        "group": group,
        "title": "",
        "favorite": False,
        "params": {},
        "views": [],
        "text": None,
        "result": {},
        "files": {"glb": None, "stl": [], "thumb": None},
        "app_version": APP_VERSION,
    }


def make_thumb(rgba_or_rgb, path, size=384):
    im = rgba_or_rgb
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    im.thumbnail((size, size))
    im.save(path, "JPEG", quality=85)
    return os.path.basename(path)


def list_entries(out_dir, model=None, favorites_only=False):
    """回傳 meta 清單，新的在前。model=None 表示全部。"""
    out = []
    try:
        names = os.listdir(out_dir)
    except OSError:
        return out
    for name in names:
        if not ID_RE.match(name):
            continue
        meta = read_meta(os.path.join(out_dir, name))
        if not meta:
            continue
        if model and meta.get("model") != model:
            continue
        if favorites_only and not meta.get("favorite"):
            continue
        out.append(meta)
    out.sort(key=lambda m: (m.get("created", ""), m.get("id", "")), reverse=True)
    return out


def candidate_ids(out_dir):
    """「一次產生幾個」沒選、也沒收藏的作品。"""
    return [m["id"] for m in list_entries(out_dir) if m.get("candidate") and not m.get("favorite")]


def delete_candidates(out_dir):
    n = 0
    for gid in candidate_ids(out_dir):
        if delete_entry(out_dir, gid):
            n += 1
    return n


def rating_summary(entries):
    """評分統計：{(模型, 品質): (平均, 件數)}。品質 = params.preset（舊資料沒有 → "fine"）。"""
    acc = {}
    for m in entries:
        r = m.get("rating")
        if not r:
            continue
        key = (m.get("model_label") or m.get("model"), (m.get("params") or {}).get("preset") or "fine")
        s, n = acc.get(key, (0, 0))
        acc[key] = (s + int(r), n + 1)
    return {k: (s / n, n) for k, (s, n) in acc.items()}


def preferred_model(entries, available, order):
    """「自動」要用哪個模型。回傳 (模型, 中文理由)。只看單張、文字的作品。
    1. 評分 ≥ 3 件的模型：平均分數最高
    2. 不然：保留（picked）或收藏 ≥ 2 件的模型：件數最多
    3. 都沒有：TripoSG（最快）
    同分時照 order（app.MODEL_INFO 的順序）。"""
    avail = [k for k in order if k in available]
    if not avail:
        return "triposg", "還沒有評分，先用最快的"
    rank = {k: i for i, k in enumerate(order)}
    rated, kept = {}, {}
    for m in entries:
        if m.get("mode") not in ("single", "text"):
            continue
        k = m.get("model")
        if k not in avail:
            continue
        r = m.get("rating")
        if r:
            s, n = rated.get(k, (0, 0))
            rated[k] = (s + int(r), n + 1)
        if m.get("picked") or m.get("favorite"):
            kept[k] = kept.get(k, 0) + 1
    good = {k: (s / n, n) for k, (s, n) in rated.items() if n >= 3}
    if good:
        k = min(good, key=lambda x: (-good[x][0], rank[x]))
        return k, "你的評分最高（%.1f 星，%d 件）" % good[k]
    many = {k: n for k, n in kept.items() if n >= 2}
    if many:
        k = min(many, key=lambda x: (-many[x], rank[x]))
        return k, "你最常保留它（%d 件）" % many[k]
    if "triposg" in avail:
        return "triposg", "還沒有評分，先用最快的"
    return avail[0], "還沒有評分"


def score_agreement(entries, tie=1.5):
    """自動評分跟你挑的一不一樣（第五輪）。只看「同一組有 ≥ 2 件有分數、你保留（picked）的剛好一件
    （沒有保留就看評分最高的剛好一件）」的組；那件的分數在這組最高分的 tie 以內 = 一致。回傳 (一致幾組, 共幾組)。"""
    groups = {}
    for m in entries:
        g = m.get("group")
        if g:
            groups.setdefault(g, []).append(m)
    agree = total = 0
    for ms in groups.values():
        scored = [m for m in ms if isinstance((m.get("score") or {}).get("total"), (int, float))]
        if len(scored) < 2:
            continue
        chosen = [m for m in scored if m.get("picked")]
        if len(chosen) != 1:
            if chosen:
                continue
            rated = [m for m in scored if m.get("rating")]
            top = max([int(m["rating"]) for m in rated] or [0])
            chosen = [m for m in rated if int(m["rating"]) == top]
            if len(chosen) != 1:
                continue
        if any(m.get("picked") for m in ms if m not in scored):
            continue
        best = max(float(m["score"]["total"]) for m in scored)
        total += 1
        if float(chosen[0]["score"]["total"]) >= best - float(tie):
            agree += 1
    return agree, total


def typical_secs(entries, model, preset, n=20):
    """這個模型＋品質最近 n 件的總時間中位數（秒）；少於 2 件回傳 None。entries 要新的在前。"""
    xs = []
    for m in entries:
        mt = m.get("metrics") or {}
        if m.get("model") != model or ((m.get("params") or {}).get("preset") or "fine") != preset:
            continue
        t = mt.get("total_s")
        if isinstance(t, (int, float)) and t > 0:
            xs.append(float(t))
        if len(xs) >= n:
            break
    if len(xs) < 2:
        return None
    xs.sort()
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def repair_stats(entries):
    """作品庫標頭用：用了最後手段重建外殼的件數、修完還是不封閉的件數。"""
    voxel = still_open = 0
    for m in entries:
        mt = m.get("metrics") or {}
        if "voxel" in (mt.get("repair_steps") or []):
            voxel += 1
        if mt.get("watertight_after") is False:
            still_open += 1
    return {"voxel": voxel, "open": still_open}


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def storage_line(out_dir):
    n = len(list_entries(out_dir))
    used = dir_size(out_dir) / 2**30 if os.path.isdir(out_dir) else 0.0
    try:
        free = shutil.disk_usage(out_dir).free / 2**30
        free_s = "%.0f GB" % free
    except OSError:
        free_s = "?"
    return "共 **%d** 件，佔用 %.2f GB；雲端硬碟剩 %s" % (n, used, free_s)


def delete_entry(out_dir, gid):
    d = entry_dir(out_dir, gid)
    if not d:
        return False
    shutil.rmtree(d)
    return True


def update_meta(out_dir, gid, **changes):
    d = entry_dir(out_dir, gid)
    if not d:
        return None
    meta = read_meta(d)
    if meta is None:
        return None
    meta.update(changes)
    write_meta(d, meta)
    return meta


# ───────────────────────── 舊資料搬家 ─────────────────────────

def migrate_flat(out_dir, log=print):
    """舊版把檔案平放在 outputs/：<stamp>.glb、<stamp>-80mm.stl、<stamp>-input.png、<stamp>-input-front.png。
    依 stamp 分組搬進資料夾，補一個簡單的 meta.json。重跑沒事。"""
    try:
        names = sorted(os.listdir(out_dir))
    except OSError:
        return 0
    groups = {}
    for name in names:
        p = os.path.join(out_dir, name)
        if not os.path.isfile(p):
            continue
        m = OLD_RE.match(name)
        if m:
            groups.setdefault(m.group(1), []).append((name, m.group(2)))
    n = 0
    for stamp, files in groups.items():
        gid = stamp + "-000"
        d = os.path.join(out_dir, gid)
        os.makedirs(d, exist_ok=True)
        meta = read_meta(d) or None
        stls, glb, inputs = [], None, []
        for name, rest in files:
            src = os.path.join(out_dir, name)
            if rest == ".glb":
                new = gid + ".glb"
                glb = new
            elif rest.endswith(".stl"):
                new = gid + rest           # -80mm.stl
                stls.append(new)
            elif rest.startswith("-input") and rest.endswith(".png"):
                new = rest[1:]             # input.png / input-front.png
                inputs.append(new)
            else:
                new = rest.lstrip("-") or name
            shutil.move(src, os.path.join(d, new))
        if meta is None:
            # 舊版單張只有 TripoSG、多張只有 Hunyuan3D-2mv，所以模型可以確定
            multi = any(i.startswith("input-") for i in inputs)
            meta = base_meta(gid, "multi" if multi else "single", "hunyuan2mv" if multi else "triposg")
            try:
                # 舊檔名是雲端主機時間（UTC）
                t = datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).astimezone(TPE)
                meta["created"] = t.isoformat(timespec="seconds")
            except ValueError:
                pass
            meta["migrated"] = True
            meta["views"] = [i[len("input-"):-4] for i in inputs if i.startswith("input-")] or ["front"]
        else:
            stls = sorted(set(meta["files"].get("stl", []) + stls))
            glb = glb or meta["files"].get("glb")
        thumb_src = None
        for cand in ("input.png", "input-front.png"):
            if os.path.exists(os.path.join(d, cand)):
                thumb_src = os.path.join(d, cand)
                break
        thumb = meta["files"].get("thumb")
        if thumb_src and not thumb:
            try:
                thumb = make_thumb(Image.open(thumb_src), os.path.join(d, "thumb.jpg"))
            except OSError:
                thumb = None
        meta["files"] = {"glb": glb, "stl": sorted(stls), "thumb": thumb}
        write_meta(d, meta)
        n += 1
    if n:
        log("舊資料搬家：%d 筆" % n)
    return n


def clean_tmp(out_dir):
    """outputs/_tmp/ 是比較模式的暫存（去背圖），程式重開時一定沒在用，整個刪掉。"""
    shutil.rmtree(os.path.join(out_dir, "_tmp"), ignore_errors=True)


def placeholder_thumb(out_dir):
    """沒有縮圖的舊資料用的灰色方塊。"""
    p = os.path.join(out_dir, "_tmp", "placeholder.jpg")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.new("RGB", (384, 384), (200, 200, 200)).save(p, "JPEG")
    return p


def clean_t2i(out_dir, days=7, log=print):
    """刪掉 outputs/_t2i/ 底下超過 days 天的候選圖資料夾。"""
    root = os.path.join(out_dir, "_t2i")
    if not os.path.isdir(root):
        return 0
    limit = time.time() - days * 86400
    n = 0
    for name in os.listdir(root):
        p = os.path.join(root, name)
        try:
            if os.path.isdir(p) and os.path.getmtime(p) < limit:
                shutil.rmtree(p)
                n += 1
        except OSError:
            pass
    if n:
        log("清掉 %d 個舊的候選圖資料夾" % n)
    return n
