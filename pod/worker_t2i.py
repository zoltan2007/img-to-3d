# -*- coding: utf-8 -*-
"""文字轉圖片背景工作程序：Z-Image-Turbo（通義，Apache-2.0），中文提示詞可以直接用。

跑在第二套環境 /workspace/img3d-venv2（diffusers 0.36），由 app.py 開啟，用 workerlib 的 JSON lines 通訊。

  python worker_t2i.py          正式模式（要 NVIDIA 顯卡）
  python worker_t2i.py --fake   假模式：用 Pillow 畫幾張假圖（白底、彩色橢圓、種子、提示詞開頭）
                                 環境變數 IMG3D_FAKE_CRASH=1 → 執行到一半直接結束（測錯誤處理）
"""
import workerlib  # noqa: I001 — 一定要第一個 import（保護通訊管道）

import argparse
import os
import time

WS = os.environ.get("IMG3D_WS", "/workspace")
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(WS, "weights"))
MODEL_DIR = os.path.join(WEIGHTS_DIR, "Z-Image-Turbo")

PIPE = None


def _out_path(out_dir, i, seed):
    return os.path.join(out_dir, "cand-%d-%d.png" % (i, seed))


# ───────────────────────── 正式模式 ─────────────────────────

def load_real(req, progress):
    global PIPE
    if PIPE is not None:
        return {"load_secs": 0.0}
    t0 = time.time()
    progress(0.1, "載入 Z-Image-Turbo（第一次約 1 分鐘）…")
    import torch
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()   # 文字編碼器 → 生圖模型 → VAE 輪流上顯卡；閒置時不佔顯示記憶體
    PIPE = pipe
    return {"load_secs": round(time.time() - t0, 1)}


def run_real(req, progress):
    import torch

    if PIPE is None:
        load_real(req, progress)
    n = max(1, min(4, int(req.get("n", 4))))
    seed = int(req.get("seed", 0))
    out_dir = req["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    files, seeds = [], []
    for i in range(n):
        s = seed + i     # 每張自己的種子，之後可以重現
        progress(i / n, "畫第 %d／%d 張…" % (i + 1, n))
        im = PIPE(
            prompt=req["prompt"],
            height=int(req.get("height", 1024)), width=int(req.get("width", 1024)),
            num_inference_steps=int(req.get("steps", 9)),    # Turbo：9 步 = 8 次 DiT
            guidance_scale=0.0,                              # Turbo 已蒸餾掉 CFG，沒有負面提示詞
            generator=torch.Generator("cpu").manual_seed(s),
            max_sequence_length=512,
        ).images[0]
        p = _out_path(out_dir, i, s)
        im.save(p)
        files.append(p)
        seeds.append(s)
    torch.cuda.empty_cache()
    return {"files": files, "seeds": seeds}


# ───────────────────────── 假模式 ─────────────────────────

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]


def _cjk_font(size):
    from PIL import ImageFont
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return None


def load_fake(req, progress):
    time.sleep(0.3)
    return {"load_secs": 0.3, "fake": True}


def run_fake(req, progress):
    import random

    from PIL import Image, ImageDraw, ImageFont

    n = max(1, min(4, int(req.get("n", 4))))
    seed = int(req.get("seed", 0))
    w, h = int(req.get("width", 1024)), int(req.get("height", 1024))
    out_dir = req["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    font = _cjk_font(56)
    small = ImageFont.load_default()
    files, seeds = [], []
    for i in range(n):
        s = seed + i
        progress(i / n, "（假）畫第 %d／%d 張…" % (i + 1, n))
        if i == 1 and os.environ.get("IMG3D_FAKE_CRASH") == "1":
            workerlib.log("IMG3D_FAKE_CRASH=1：假裝當掉")
            os._exit(3)
        time.sleep(0.2)
        rnd = random.Random(s)
        im = Image.new("RGB", (w, h), (255, 255, 255))
        d = ImageDraw.Draw(im)
        color = tuple(rnd.randint(40, 200) for _ in range(3))
        rx, ry = int(w * rnd.uniform(0.2, 0.33)), int(h * rnd.uniform(0.2, 0.33))
        d.ellipse([w // 2 - rx, h // 2 - ry, w // 2 + rx, h // 2 + ry], fill=color)
        d.text((24, 24), "seed %d" % s, fill=(0, 0, 0), font=small)
        if font is not None:
            d.text((24, h - 100), req.get("prompt", "")[:20], fill=(60, 60, 60), font=font)
        p = _out_path(out_dir, i, s)
        im.save(p)
        files.append(p)
        seeds.append(s)
    return {"files": files, "seeds": seeds, "fake": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-crash", action="store_true")
    args = ap.parse_args()
    if args.fake_crash:
        os.environ["IMG3D_FAKE_CRASH"] = "1"
    if args.fake:
        workerlib.serve({"load": load_fake, "run": run_fake}, "t2i（假）")
    else:
        workerlib.serve({"load": load_real, "run": run_real}, "t2i")


if __name__ == "__main__":
    main()
