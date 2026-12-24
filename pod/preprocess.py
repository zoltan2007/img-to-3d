# -*- coding: utf-8 -*-
"""輸入圖片前處理：去背、檢查、太小就放大、手動救援。

  raw(path, upscale)            去背（＋主體太小時放大），結果放快取（同一張圖改救援設定不用重算）
  apply(raw, keep_largest, grow) 套用救援設定 → (RGBA, 檢查結果, info)

去背：BiRefNet（MIT，setup.sh 裝好才有）→ 失敗或沒裝就用 RMBG-1.4（舊的，非商業授權）。
放大：主體外框最長邊 < 400 px 才做；Real-ESRGAN x4plus／x2plus（BSD-3），用 spandrel 載入。
     沒裝就跳過（只在說明裡提一句）。
任何一個選用的部分壞掉都只會退回舊做法，不會讓生成失敗。

檢查的門檻是第一次的猜測值：configure(checks=prefs["checks"]) 可以改（改雲端的 prefs.json，不用重新部署）。
每次檢查都把原始數字存進 info["measures"]（→ meta.json 的 prep.measures），累積真照片後拿來校正門檻。

假模式（configure(fake=True)）：去背 = 接近白色的當背景，放大 = Pillow LANCZOS，不 import torch。

顯卡閘門（第四輪）：app 啟動時 set_gate(ARB.lock)。去背／放大真的用顯卡的那一段要先拿到這把鎖，
所以生成中上傳照片會等目前這個模型呼叫做完，不會在 TRELLIS.2／Hunyuan 跑到一半時搶顯示記憶體害它 OOM。
順序永遠是 _LOCK → 顯卡鎖（生成的函式先做前處理、再拿顯卡鎖），不會互卡。等了幾秒記在 raw()["waited"]。
"""
import collections
import contextlib
import os
import threading
import time

import numpy as np
from PIL import Image, ImageOps

CLOSE_BELOW = 0.75           # 第九輪：主體最長邊佔照片不到這麼多 → 從原始照片裁近一點、再去背一次
CLOSE_PAD = 0.12             # 裁近的時候四周留多少（主體最長邊的比例）
CLOSE_KEEP = (0.80, 1.25)    # 第二次的面積跟第一次差太多 = 裁近以後看錯了，用第一次的
UPSCALE_BELOW = 400          # 主體外框最長邊小於這個（px）才放大
SMALL_FRAC = 0.25            # 主體外框最長邊 < 畫面最長邊的 25% → 提醒「主體太小」
MULTI_FRAC = 0.15            # 第二大塊 ≥ 最大塊的 15% → 提醒「好像不只一個東西」
BORDER_FRAC = 0.02           # 碰到邊緣的像素 > 邊長的 2% → 提醒「被切到」
LOWRES_PX = 512              # 原圖最長邊 < 512 → 提醒解析度低
BLUR_VAR = 30.0              # 主體區域的 Laplacian 變異數 < 30 → 提醒「糊」（只是經驗值，要用真照片校正）
MV_SCALE = 0.25              # 多張模式：主體高度跟正面差超過 25% → 提醒「距離不一樣」
THIN_GAIN = 0.15             # 第五輪：去掉細長的支架之後外框長邊會短 15% 以上 → 提醒「有細長的東西伸得很遠」

DEFAULT_CHECKS = {"border": BORDER_FRAC, "multi": MULTI_FRAC, "small": SMALL_FRAC, "lowres": LOWRES_PX,
                  "blur": BLUR_VAR, "mv_scale": MV_SCALE, "thin": THIN_GAIN}
# 去掉細長的支架：強度 → 開運算半徑係數（半徑 = k × sqrt(主體面積)）
THIN_K = {1: 0.02, 2: 0.035}
# 伸出去多遠才算「很遠」：主體大小（sqrt(核心面積)）的幾分之幾。實驗 E3：底座或主體被切到就改成 0.35
THIN_REACH = 0.25
THIN_SOLID = 0.5             # 一塊裡開運算後還在的比例 ≥ 這個 → 是粗的東西，不是支架
CFG = {"fake": False, "weights": "/workspace/weights", "triposg": "/workspace/TripoSG", "log": print,
       "checks": dict(DEFAULT_CHECKS), "gate": None}
WAIT_NOTE_SECS = 2.0          # 等顯卡超過這麼久才在檢查結果裡提一句
_LOCK = threading.Lock()      # 去背／放大模型同時只跑一個
_WAITED = threading.local()   # 這個執行緒這次 raw() 等顯卡等了幾秒
_MODELS = {}
_CACHE = collections.OrderedDict()
_CACHE_MAX = 8


def configure(fake=False, weights=None, triposg=None, log=print, checks=None):
    CFG.update(fake=bool(fake), log=log)
    set_checks(checks)
    if weights:
        CFG["weights"] = weights
    if triposg:
        CFG["triposg"] = triposg


def set_gate(lock):
    """顯卡鎖（app 的 ARB.lock）。None = 不用等。"""
    CFG["gate"] = lock


@contextlib.contextmanager
def _gpu():
    """包住真正用顯卡的那一段：先拿顯卡鎖（等別人的模型呼叫做完）。等的秒數加到這次 raw() 的紀錄。"""
    g = CFG.get("gate")
    if g is None:
        yield 0.0
        return
    t = time.time()
    with g:
        w = time.time() - t
        _WAITED.secs = getattr(_WAITED, "secs", 0.0) + w
        yield w


def set_checks(checks=None):
    """檢查門檻：預設值蓋上 checks（prefs.json 的 checks）。壞掉的值忽略。"""
    thr = dict(DEFAULT_CHECKS)
    for k, v in (checks or {}).items():
        if k in thr:
            try:
                thr[k] = float(v)
            except (TypeError, ValueError):
                pass
    CFG["checks"] = thr


def log(*a):
    CFG["log"](*a)


def birefnet_dir():
    return os.path.join(CFG["weights"], "BiRefNet")


def esrgan_path(factor):
    return os.path.join(CFG["weights"], "Real-ESRGAN", "RealESRGAN_x%dplus.pth" % factor)


def birefnet_ok():
    if CFG["fake"]:
        return os.environ.get("IMG3D_FAKE_NO_BIREFNET") != "1"
    return os.path.exists(os.path.join(CFG["weights"], ".done-birefnet"))


def esrgan_ok():
    if CFG["fake"]:
        return os.environ.get("IMG3D_FAKE_NO_ESRGAN") != "1"
    return os.path.exists(os.path.join(CFG["weights"], ".done-esrgan")) and (
        os.path.exists(esrgan_path(4)) or os.path.exists(esrgan_path(2)))


def status():
    """給網頁最上面那行用。"""
    return {"birefnet": birefnet_ok(), "esrgan": esrgan_ok()}


def has_real_alpha(im):
    if im.mode != "RGBA":
        return False
    a = np.asarray(im)[..., 3]
    return (a < 10).mean() > 0.01 and (a > 245).mean() > 0.01


def load_image(path):
    """照手機 EXIF 轉正。"""
    im = ImageOps.exif_transpose(Image.open(path))
    im.load()
    return im


# ───────────────────────── 去背 ─────────────────────────

def _remove_small(mask, min_size=200):
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
    return (keep[lab] * 255).astype(np.uint8)


def _alpha_fake(rgb):
    a = np.asarray(rgb)
    fg = a.min(axis=2) < 235
    frac = fg.mean()
    if frac < 0.01 or frac > 0.97:
        h, w = fg.shape
        yy, xx = np.mgrid[0:h, 0:w]
        fg = ((xx - w / 2) / (w * 0.35)) ** 2 + ((yy - h / 2) / (h * 0.4)) ** 2 <= 1
    return (fg * 255).astype(np.uint8)


def _get_rmbg():
    if "rmbg" not in _MODELS:
        import sys
        for p in (os.path.join(CFG["triposg"], "scripts"), CFG["triposg"]):
            if p not in sys.path:
                sys.path.insert(0, p)
        from briarmbg import BriaRMBG
        m = BriaRMBG.from_pretrained(os.path.join(CFG["weights"], "RMBG-1.4")).to("cuda")
        m.eval()
        _MODELS["rmbg"] = m
    elif _MODELS.get("rmbg_parked"):
        _MODELS["rmbg"].to("cuda")          # 二次精修用完整張顯卡之後搬回來（不到 1 秒）
        _MODELS["rmbg_parked"] = False
    return _MODELS["rmbg"]


def park():
    """要整張顯卡的時候（二次精修，gpu_arbiter.EXCLUSIVE）：常駐顯卡的去背模型先搬回 CPU，下次用再搬回去。
    呼叫的人已經拿著顯卡的鎖（去背也要拿同一把鎖），不會搬到一半被用。"""
    m = _MODELS.get("rmbg")
    if m is None or _MODELS.get("rmbg_parked"):
        return False
    m.to("cpu")
    _MODELS["rmbg_parked"] = True
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:   # noqa: BLE001
        pass
    return True


def _alpha_rmbg(rgb):
    """RMBG-1.4 ＋ Otsu ＋ 去小碎塊（跟 TripoSG 官方一樣）。模型很小，一直放在顯卡上。"""
    import cv2
    import torch
    import torchvision.transforms.functional as TF

    net = _get_rmbg()
    w, h = rgb.size
    with torch.no_grad():
        t = TF.to_tensor(rgb).cuda()
        x = TF.normalize(TF.resize(t, [1024, 1024], antialias=True), [0.5] * 3, [1.0] * 3).unsqueeze(0)
        a = net(x)[0][0][0]
        a = TF.resize(a, [h, w], antialias=True)[0]
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        a = (a * 255).to(torch.uint8).cpu().numpy()
    _, a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _remove_small(a)


def _get_birefnet():
    """BiRefNet 官方 README 的載法（transformers trust_remote_code），程式碼和權重都是 setup.sh 下載到
    /workspace/weights/BiRefNet 的那一份（不會每次重抓）。半精度、平常放在 CPU，用的時候才搬上顯卡。"""
    if "birefnet" not in _MODELS:
        from transformers import AutoModelForImageSegmentation
        p = birefnet_dir()
        try:
            m = AutoModelForImageSegmentation.from_pretrained(p, trust_remote_code=True)
        except Exception as e:   # noqa: BLE001 — 新版 transformers 先在 meta 裝置建模型，BiRefNet 有時不吃
            log("BiRefNet 第一次載入失敗（%r），改 low_cpu_mem_usage=False 再試" % e)
            m = AutoModelForImageSegmentation.from_pretrained(p, trust_remote_code=True, low_cpu_mem_usage=False)
        m.eval()
        m.half()
        _MODELS["birefnet"] = m
    return _MODELS["birefnet"]


def _alpha_birefnet(rgb):
    import torch
    import torchvision.transforms.functional as TF

    m = _get_birefnet()
    w, h = rgb.size
    try:
        m.to("cuda")
        with torch.no_grad():
            x = TF.to_tensor(rgb.resize((1024, 1024), Image.BILINEAR))
            x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to("cuda").half()
            pred = m(x)[-1].sigmoid().float()[0]            # (1, 1024, 1024)
            pred = TF.resize(pred, [h, w], antialias=True)[0]
            a = ((pred > 0.5).to(torch.uint8) * 255).cpu().numpy()
    finally:
        m.to("cpu")
        torch.cuda.empty_cache()
    return _remove_small(a)


def cut_alpha(rgb):
    """回傳 (遮罩 uint8 HxW, 用了哪個模型, 備註)。BiRefNet 失敗會退回 RMBG-1.4。"""
    note = ""
    with _LOCK:
        if birefnet_ok():
            try:
                with _gpu():
                    if not CFG["fake"]:
                        a = _alpha_birefnet(rgb)
                    elif os.environ.get("IMG3D_FAKE_BIREFNET_FAIL") == "1":
                        raise RuntimeError("（假）BiRefNet 壞掉")
                    else:
                        a = _alpha_fake(rgb)
                return a, "BiRefNet" + ("（假）" if CFG["fake"] else ""), note
            except Exception as e:   # noqa: BLE001 — 包含顯示記憶體不足
                log("BiRefNet 去背失敗，改用 RMBG-1.4：%r" % e)
                note = "BiRefNet 失敗，改用 RMBG-1.4"
        with _gpu():
            a = _alpha_fake(rgb) if CFG["fake"] else _alpha_rmbg(rgb)
        return a, "RMBG-1.4" + ("（假）" if CFG["fake"] else ""), note


# ───────────────────────── 放大 ─────────────────────────

def _get_esrgan(factor):
    key = "esrgan%d" % factor
    if key not in _MODELS:
        from spandrel import ModelLoader
        m = ModelLoader().load_from_file(esrgan_path(factor))
        m.eval()
        if m.supports_half:
            m.half()
        _MODELS[key] = m
    return _MODELS[key]


def _esrgan(rgb, factor):
    import torch
    import torchvision.transforms.functional as TF

    if not os.path.exists(esrgan_path(factor)):
        factor = 2 if factor == 4 else 4
    m = _get_esrgan(factor)
    try:
        m.cuda()
        dtype = torch.float16 if m.supports_half else torch.float32
        x = TF.to_tensor(rgb).unsqueeze(0).to("cuda", dtype)
        y = m(x)[0].float().clamp(0, 1).cpu()
    finally:
        m.cpu()
        torch.cuda.empty_cache()
    return TF.to_pil_image(y), factor


def bbox(mask):
    ys, xs = np.nonzero(mask > 127)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def closer(im, rgb, mask):
    """第九輪：去背模型把整張照片縮到 1024 才看，主體只佔一半的話細節就少一半（手機照片通常是這樣）。
    照第一次的結果從原始照片（還沒縮小的）裁出主體，再去背一次。回傳 (rgb, mask, info)；不需要、變差 → None。"""
    b = bbox(mask)
    if b is None:
        return None
    longest = max(b[2] - b[0], b[3] - b[1])
    if longest >= CLOSE_BELOW * max(rgb.size):
        return None
    k = im.width / float(rgb.width)                         # rgb 可能是縮小過的
    pad = CLOSE_PAD * longest
    box = (int(max(0, b[0] - pad) * k), int(max(0, b[1] - pad) * k),
           int(min(rgb.width, b[2] + pad) * k), int(min(rgb.height, b[3] + pad) * k))
    big = im.convert("RGB").crop(box)
    if max(big.size) > 2000:
        big.thumbnail((2000, 2000))
    a, _model, _note = cut_alpha(big)
    was = float((mask > 127).sum()) / (longest ** 2)
    unit = longest * k * big.width / float(box[2] - box[0])     # 主體最長邊在新圖裡是幾個像素
    now = float((a > 127).sum()) / (unit ** 2)
    if not CLOSE_KEEP[0] <= now / max(was, 1e-9) <= CLOSE_KEEP[1]:
        log("裁近再去背：面積差太多（%.2f 倍），用第一次的" % (now / max(was, 1e-9)))
        return None
    return big, a, {"box": list(box), "from_px": int(longest), "to_px": int(round(unit)),
                    "frac": round(longest / float(max(rgb.size)), 4)}


def maybe_upscale(rgb, mask):
    """主體太小 → 裁出主體（留 25% 邊）→ 放大 2 或 4 倍 → 重新去背。回傳 (rgb, mask, info) 或 None。"""
    b = bbox(mask)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    longest = max(x1 - x0, y1 - y0)
    if longest >= UPSCALE_BELOW:
        return None
    factor = 4 if longest < 200 else 2
    pad = int(longest * 0.25) + 4
    W, H = rgb.size
    box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
    crop = rgb.crop(box)
    t0 = time.time()
    with _LOCK, _gpu():
        if CFG["fake"]:
            big, used = crop.resize((crop.width * factor, crop.height * factor), Image.LANCZOS), factor
            name = "LANCZOS（假）"
        else:
            big, used = _esrgan(crop, factor)
            name = "Real-ESRGAN x%dplus" % used
    a, model, note = cut_alpha(big)
    return big, a, {"factor": used, "from_px": longest, "to_px": longest * used, "model": name,
                    "crop": list(box), "secs": round(time.time() - t0, 1), "recut": model, "note": note}


# ───────────────────────── 快取＋救援 ─────────────────────────

def raw(path, upscale=True):
    """去背（＋放大）。同一個檔案、同樣的放大設定只算一次。回傳 dict。"""
    try:
        key = (path, os.path.getmtime(path), bool(upscale))
    except OSError:
        key = (path, 0, bool(upscale))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        _CACHE[key]["waited"] = 0.0      # 這次沒有用到顯卡，不用再說「等了幾秒」
        return _CACHE[key]
    t0 = time.time()
    _WAITED.secs = 0.0
    im = load_image(path)
    src_size = im.size
    if has_real_alpha(im):
        rgba = im.convert("RGBA")
        rgb = rgba.convert("RGB")
        mask = np.asarray(rgba)[..., 3].copy()
        model, note = "原圖已去背", ""
    else:
        rgb = im.convert("RGB")
        if max(rgb.size) > 2000:
            rgb.thumbnail((2000, 2000))
        mask, model, note = cut_alpha(rgb)
    b0 = bbox(mask)
    subject_h = round((b0[3] - b0[1]) / float(rgb.size[1]), 4) if b0 else None   # 放大前、佔畫面高度的比例
    close = None
    if model != "原圖已去背":
        try:
            r = closer(im, rgb, mask)
            if r is not None:
                rgb, mask, close = r
        except Exception as e:   # noqa: BLE001 — 第二次失敗就用第一次的
            log("裁近再去背失敗，用第一次的：%r" % e)
    up = None
    if upscale and esrgan_ok() and bbox(mask) is not None:
        try:
            r = maybe_upscale(rgb, mask)
        except Exception as e:   # noqa: BLE001 — 放大失敗就用原圖
            log("放大失敗，用原圖：%r" % e)
            r = None
            note = (note + "；" if note else "") + "放大失敗，用原圖"
        if r is not None:
            rgb, mask, up = r
    out = {"rgb": rgb, "mask": mask, "model": model, "note": note, "upscaled": up, "close": close,
           "src_size": list(src_size), "subject_h": subject_h, "secs": round(time.time() - t0, 2),
           "waited": round(getattr(_WAITED, "secs", 0.0), 2)}
    _CACHE[key] = out
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


def alias(src, dst):
    """dst 是 src 的複本（背景工作開始前會把上傳的圖複製一份）：去背快取也給 dst 一份，不用重算。回傳給了幾份。"""
    try:
        ms, md = os.path.getmtime(src), os.path.getmtime(dst)
    except OSError:
        return 0
    n = 0
    for (p, m, up), v in list(_CACHE.items()):
        if p == src and m == ms:
            _CACHE[(dst, md, up)] = v
            n += 1
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return n


def components(mask):
    import cv2
    n, _lab, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    return areas


def _long_side(q):
    ys, xs = np.nonzero(q)
    if len(xs) == 0:
        return 0
    return int(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))


def drop_thin(mask, strength):
    """去掉「細、而且伸得很遠」的東西（燈架、桿子）；手指、頭髮尖、貼著身體的鍊子是細但很近，會留著。
    mask：uint8 0/255（或 bool）。strength 0 = 不做、1 = 弱、2 = 強。回傳 (uint8 0/255 遮罩, info)。

    核心 = 開運算（圓盤半徑 r = k·sqrt(面積)）後最大的一塊。遮罩減掉「核心往外 r+1」之後剩下的每一塊：
    塊裡離核心最遠的點 > max(4r, THIN_REACH·sqrt(核心面積)) + r → 去掉。去掉的那一塊連同它貼著核心的那一截
    （開運算削掉的、跟它連在一起的部分）一起去掉，最後只留跟核心連在一起的。"""
    import cv2
    m = (np.asarray(mask) > 127).astype(np.uint8) if np.asarray(mask).dtype != bool else np.asarray(mask).astype(np.uint8)
    info = {"strength": int(strength or 0), "dropped": 0, "area_frac": 0.0, "bbox_gain": 0.0, "r_px": 0}
    if not strength or not m.any():
        return m * 255, info
    k = THIN_K.get(int(strength), THIN_K[2])
    area = int(m.sum())
    r = max(2, int(round(k * np.sqrt(area))))
    info["r_px"] = r

    def disc(q):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1, 2 * q + 1))
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(r))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n < 2:
        return m * 255, info
    core = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    rest = m & (1 - cv2.dilate(core, disc(r + 1)))
    n2, lab2 = cv2.connectedComponents(rest, connectivity=8)
    reach = max(4.0 * r, THIN_REACH * float(np.sqrt(core.sum()))) + r
    far = np.zeros_like(m, dtype=bool)
    for i in range(1, n2):
        piece = lab2 == i
        # 粗的另一個東西（開運算後大部分還在）不是「細長的」：交給「只留最大塊」
        if float(dist[piece].max()) > reach and float((o[piece] > 0).mean()) < THIN_SOLID:
            far |= piece
            info["dropped"] += 1
    if not info["dropped"]:
        return m * 255, info
    # 不留殘根：去掉的那塊旁邊 r+2 以內、又不在核心裡的（貼著核心的那一截）也去掉
    out = m.copy()
    out[far | (cv2.dilate(far.astype(np.uint8), disc(r + 2)).astype(bool) & ~core.astype(bool))] = 0
    # 只留跟核心連在一起的
    n3, lab3 = cv2.connectedComponents(out, connectivity=8)
    if n3 > 2:
        keep = np.unique(lab3[core.astype(bool)])
        out = np.isin(lab3, keep[keep > 0]).astype(np.uint8)
    info["area_frac"] = round(1 - out.sum() / float(area), 4)
    info["bbox_gain"] = round(1 - _long_side(out) / float(max(1, _long_side(m))), 4)
    return out * 255, info


def thin_reach(mask):
    """drop_thin(mask, 2) 會讓外框長邊短多少（不真的套用）。大圖先縮到 512 算（比例不受影響）。"""
    import cv2
    m = (np.asarray(mask) > 127).astype(np.uint8)
    if not m.any():
        return 0.0
    s = 512.0 / max(m.shape)
    if s < 1:
        m = (cv2.resize(m * 255, (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s))),
                        interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    return float(drop_thin(m * 255, 2)[1]["bbox_gain"])


def rescue(mask, keep_largest=False, grow=0, thin=0, info=None):
    """手動救援：只留最大塊 → 去掉細長的支架（thin 0／1／2）→ grow > 0 往外擴、< 0 往內縮（px，以 1024 px 寬為基準）。
    info（dict）會填 drop_thin 的結果。"""
    import cv2
    m = (mask > 127).astype(np.uint8)
    if keep_largest:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lab == big).astype(np.uint8)
    if thin:
        dm, di = drop_thin(m * 255, int(thin))
        m = (dm > 127).astype(np.uint8)
        if info is not None:
            info.update(di)
    g = int(grow or 0)
    if g:
        px = max(1, int(round(abs(g) * max(mask.shape) / 1024.0)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        m = cv2.dilate(m, k) if g > 0 else cv2.erode(m, k)
    return m * 255


THIN_TEXT = ("有細長的東西伸得很遠（像支架、桿子），主體在畫面裡變小了：只要主體的話，"
             "到『去背不理想？』打開『去掉細長的支架』。")


def checks(rgb, mask, src_size=None, upscaled=None, measures=None, thin=0, close=None):
    """開始 3D 之前的檢查。回傳 [{"code", "text"}]（中文建議）；空的 = 沒問題。
    measures（dict）會填入原始數字：border、second_blob、subject_frac、bbox_px、src_px、blur_var、thin_reach。
    thin：已經打開「去掉細長的支架」（就不再提醒）。"""
    thr = CFG["checks"]
    me = measures if measures is not None else {}
    out = []
    m = mask > 127
    H, W = m.shape
    if not m.any():
        me["subject_frac"] = 0.0
        return [{"code": "empty", "text": "去背後什麼都沒剩：換一張主體比較清楚、背景比較單純的照片。"}]
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    me["border"] = round(float(border.mean()), 4)
    if border.mean() > thr["border"]:
        out.append({"code": "border", "text": "主體碰到圖片邊緣，可能有一部分被切掉了：退後一點重拍，整個物體都要在畫面裡（四周留點空）。"})
    areas = components(mask)
    me["second_blob"] = round(areas[1] / float(areas[0]), 4) if len(areas) >= 2 else 0.0
    if len(areas) >= 2 and areas[1] >= thr["multi"] * areas[0]:
        big = sum(1 for a in areas if a >= thr["multi"] * areas[0])
        out.append({"code": "multi", "text": "去背後有 %d 大塊，可能拍到不只一個東西：只要一個就打開下面的「只留最大塊」，或重拍只放一個。" % big})
    x0, y0, x1, y1 = bbox(mask)
    longest = max(x1 - x0, y1 - y0)
    me["bbox_px"] = int(longest)
    me["subject_frac"] = round(longest / float(max(W, H)), 4)
    if close:                                               # 已經自動裁近：佔多少照原本的照片算，真的太小才提醒
        me["subject_frac"] = close["frac"]
    small = close["frac"] < thr["small"] and longest < UPSCALE_BELOW if close else longest < thr["small"] * max(W, H)
    if upscaled is None and small:
        out.append({"code": "small", "text": "主體只佔畫面一小塊：拍近一點，或先把照片裁切到只剩主體。"})
    sw, sh = src_size or (W, H)
    me["src_px"] = int(max(sw, sh))
    if max(sw, sh) < thr["lowres"]:
        out.append({"code": "lowres", "text": "照片解析度很低（%d×%d）：用手機原始照片，不要用聊天軟體壓縮過的圖。" % (sw, sh)})
    try:
        import cv2
        g = np.asarray(rgb.convert("L").crop((x0, y0, x1, y1)))
        s = 512.0 / max(g.shape)
        if s < 1:
            g = cv2.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
        var = float(cv2.Laplacian(g, cv2.CV_64F).var())
        me["blur_var"] = round(var, 1)
        if var < thr["blur"]:
            out.append({"code": "blur", "text": "照片有點糊（清晰度 %.0f）：拿穩、對焦在物體上再拍一次。" % var})
    except Exception:   # noqa: BLE001
        pass
    try:
        tr = thin_reach(mask)
        me["thin_reach"] = round(tr, 4)
        if not thin and tr >= thr.get("thin", THIN_GAIN):
            out.append({"code": "thin", "text": THIN_TEXT})
    except Exception:   # noqa: BLE001
        pass
    return out


def scale_checks(infos, thr=None):
    """多張模式：每個角度的主體高度（佔畫面高度的比例）跟正面差太多 → 距離不一樣。
    infos = {視角: apply() 的 info}。回傳 {視角: {"code": "scale", "text": ...}}。"""
    thr = CFG["checks"]["mv_scale"] if thr is None else thr
    front = ((infos.get("front") or {}).get("measures") or {}).get("subject_h")
    out = {}
    if not front:
        return out
    for tag, info in infos.items():
        h = ((info or {}).get("measures") or {}).get("subject_h")
        if tag == "front" or not h:
            continue
        if abs(h - front) / front > thr:
            far = "近" if h > front else "遠"
            out[tag] = {"code": "scale", "text": "這張拍得比正面%s（主體高度差 %.0f%%）：每一張的距離要一樣。"
                        % (far, abs(h - front) / front * 100)}
    return out


def apply(r, keep_largest=False, grow=0, thin=0):
    """套用救援設定。回傳 (RGBA, 檢查清單, info)。thin = 去掉細長的支架（0／1／2，第五輪）。"""
    dinfo = {}
    mask = rescue(r["mask"], keep_largest, grow, thin, dinfo) if (keep_largest or grow or thin) else r["mask"]
    rgba = r["rgb"].copy()
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8)))
    me = {}
    ck = checks(r["rgb"], mask, r.get("src_size"), r.get("upscaled"), measures=me, thin=thin, close=r.get("close"))
    if r.get("subject_h") is not None:
        me["subject_h"] = r["subject_h"]
    info = {"cutout_model": r["model"], "upscaled": r.get("upscaled"), "close": r.get("close"), "keep_largest": bool(keep_largest),
            "grow": int(grow or 0), "checks": [c["code"] for c in ck], "measures": me, "secs": r.get("secs")}
    if r.get("waited"):
        info["waited"] = r["waited"]
    if r.get("note"):
        info["note"] = r["note"]
    if thin:
        info["drop_thin"] = dinfo
    return rgba, ck, info


# ───────────────────────── 第五輪：給 Hunyuan3D-2.1 的輸入先裁好 ─────────────────────────

FRAME_INNER = 435      # Hunyuan3D-2.1 的 recenter 會把主體縮到 512 × 0.85 ≈ 435 px：先縮好，上游的兩次縮放就幾乎不動
FRAME_SIZE = 512


def frame_square(rgba, inner=FRAME_INNER, size=FRAME_SIZE):
    """裁到主體外框（alpha > 0）→ 長邊縮成 inner（預乘透明度＋LANCZOS，有抗鋸齒）→ 放在 size × size 透明畫布正中間。
    上游是把 2000 px 的方形直接 INTER_CUBIC 縮到 512（沒有抗鋸齒，細的東西會鋸齒）。
    回傳 (RGBA, {"mode": "square435", "bbox_px": [寬, 高], "scale": 縮放倍數})。"""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255.0
    ys, xs = np.nonzero(a[..., 3] > 0)
    if len(xs) == 0:
        raise ValueError("去背是空的")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = a[y0:y1, x0:x1]
    pre = np.concatenate([crop[..., :3] * crop[..., 3:], crop[..., 3:]], axis=2)
    s = inner / float(max(crop.shape[0], crop.shape[1]))
    w, h = max(1, int(round(crop.shape[1] * s))), max(1, int(round(crop.shape[0] * s)))
    chans = [np.asarray(Image.fromarray(pre[..., c]).resize((w, h), Image.LANCZOS)) for c in range(4)]
    small = np.clip(np.stack(chans, axis=2), 0, 1)
    al = small[..., 3:]
    rgb = np.where(al > 1e-4, small[..., :3] / np.maximum(al, 1e-4), 1.0)
    out = np.zeros((size, size, 4), np.float32)
    out[..., :3] = 1.0
    oy, ox = (size - h) // 2, (size - w) // 2
    out[oy:oy + h, ox:ox + w] = np.concatenate([np.clip(rgb, 0, 1), al], axis=2)
    im = Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")
    return im, {"mode": "square%d" % inner, "bbox_px": [int(x1 - x0), int(y1 - y0)], "scale": round(s, 4)}


def advice_md(ck, info):
    """檢查結果（Markdown）。"""
    lines = []
    up = info.get("upscaled")
    head = "去背：%s" % info.get("cutout_model", "?")
    if up:
        head += "；主體太小，已用 %s 放大 %d 倍（%d → %d px）" % (up["model"], up["factor"], up["from_px"], up["to_px"])
    if info.get("note"):
        head += "（%s）" % info["note"]
    lines.append(head)
    if not ck:
        lines.append("\n✅ 圖片看起來沒問題。")
    else:
        lines.append("")
        for c in ck:
            lines.append("- ⚠️ " + c["text"])
        lines.append("\n（只是提醒，還是可以直接生成。）")
    if (info.get("waited") or 0) > WAIT_NOTE_SECS:
        lines.append("\n（顯卡剛才在忙，等了 %.0f 秒）" % info["waited"])
    return "\n".join(lines)


# ───────────────────────── 第六輪 A5：精修前把臉上的彩繪抹平（實驗 F2 過了才會打開） ─────────────────────────

FLAT_MAX_FRAC = 0.5          # 抹掉超過框的一半 → 一定是膚色猜錯了，不做


def flatten_paint(rgba, box, de=18.0, grow=2):
    """框（x0, y0, x1, y1）裡：膚色 = 框中間比較亮的六成的中位數顏色（Lab 距離 < de）；被膚色「包住」的
    （眼睛、眉毛、嘴巴、腮紅）往外擴 grow px 之後用旁邊的顏色補（OpenCV Telea）。碰到框邊的（瀏海）不動，透明度不變。
    只用在給二次精修的那份照片，原圖不動。回傳 (新圖, 抹掉的比例, 不行的原因)：
    沒有東西可以抹、或抹掉超過一半（膚色猜錯）→ 原圖照樣回傳，原因寫在第三個。"""
    import cv2
    from scipy import ndimage as ndi
    src = rgba.convert("RGBA")
    arr = np.asarray(src).copy()
    h0, w0 = arr.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w0, x1), min(h0, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return src, 0.0, "框太小"
    rgb = np.ascontiguousarray(arr[y0:y1, x0:x1, :3])
    alpha = arr[y0:y1, x0:x1, 3] > 127
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0                         # OpenCV 的 8 位元 Lab → 近似 CIE（L 0–100）
    lab[..., 1:] -= 128.0
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    centre = alpha & (((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2 <= 1)
    if centre.sum() < 16:
        return src, 0.0, "框的中間沒有主體，點在臉的中間再試一次"
    L = lab[..., 0][centre]
    ref = np.median(lab[centre][L >= np.percentile(L, 40)], axis=0)
    skin = alpha & (np.linalg.norm(lab - ref, axis=2) < de)
    skin = ndi.binary_opening(skin, iterations=1)
    marks = ndi.binary_fill_holes(skin) & ~skin & alpha
    marks = ndi.binary_dilation(marks, iterations=grow) & alpha
    frac = float(marks.mean())
    if frac == 0:
        return src, 0.0, "框裡找不到被膚色包住的眼睛、嘴巴（可能點歪了，或膚色跟背景太像）"
    if frac > FLAT_MAX_FRAC:
        return src, frac, "框裡超過一半會被抹掉，膚色大概猜錯了，不做"
    out = cv2.inpaint(rgb, marks.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
    arr[y0:y1, x0:x1, :3] = out
    return Image.fromarray(arr, "RGBA"), frac, ""
