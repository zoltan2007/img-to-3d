# -*- coding: utf-8 -*-
"""二次精修（「超細」）背景工作程序：UltraShape 1.0（北大 PKU-YuanGroup；Tencent Hunyuan 3D 2.1 Community License）。

做的事：拿一個已經做好的網格（粗的形狀）＋同一張去背圖，**再跑一次擴散**，在那個形狀附近重新長出細節
（臉、頭髮、毛、鞋帶）。不是模型學會了什麼，是另一個專門補細節的模型、用比較大的圖（1022 px）再看一次照片。

跑在第二套環境 /workspace/img3d-venv2（跟 TRELLIS.2 同一套），由 app.py 開啟，用 workerlib 的 JSON lines 通訊。

  python worker_refine.py          正式模式（要 NVIDIA 顯卡；預設設定要整張 24 GB）
  python worker_refine.py --fake   假模式：不載模型，把輸入網格加上看得出來的細紋（只用來測介面、通訊、後處理）
     IMG3D_FAKE_REFINE_OOM=1   → 預設設定（num_latents > 16384）回報顯示記憶體不足，省記憶體的設定可以
     IMG3D_FAKE_REFINE_OOM=2   → 怎樣都顯示記憶體不足
     IMG3D_FAKE_REFINE_DRIFT=1 → 輸出比輸入寬 25 %（輪廓跑掉：把關要擋下來）
     IMG3D_FAKE_REFINE_CRASH=1 → 執行到一半直接結束（跟 TRELLIS.2 的 IMG3D_FAKE_CRASH 分開）
     IMG3D_FAKE_REFINE_BLOB_SEEDS=44,45 → 這幾個種子憑空長出一塊

指令：
  run     從頭做到一個網格（一般的二次精修）
  sample  只跑擴散，把 latent 存成檔案（第七輪「臉多試幾次」：每個種子一個檔案，4 MB）
  decode  latent 檔案 → 網格；給 bounds（六個數字）就只解那個方塊（只看頭）。位置**沒有**校正，見 facepick.fix_frame

上游的用法照 scripts/infer_dit_refine.py（固定版本見 setup.sh 的 ULTRASHAPE_COMMIT），差別：
  - 不用 enable_model_cpu_offload（--low_vram）：固定的那一版會出錯
    （"Cannot generate a cpu tensor from a generator of type cuda"：產生器建在 cuda，卸載之後管線說自己在 cpu）
  - 權重用 torch.load(weights_only=True)（不執行權重檔裡的程式）
  - 模型先在 CPU 轉成半精度再搬上顯卡（結果跟官方先搬上去再轉一樣，載入時顯示記憶體高峰比較低）
  - flash_attn：只在只給圖片遮罩時才會用到（我們不給）。這套環境沒有真的 flash_attn 才放一個替身，
    替身寫在紀錄資料夾裡、只加在這個程式的 sys.path 最後面，不會蓋掉任何真的套件
"""
import workerlib  # noqa: I001 — 一定要第一個 import（保護通訊管道）

import argparse
import contextlib
import gc
import hashlib
import json
import os
import sys
import time

WS = os.environ.get("IMG3D_WS", "/workspace")
ULTRASHAPE_DIR = os.environ.get("ULTRASHAPE_DIR", os.path.join(WS, "UltraShape-1.0"))
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(WS, "weights"))
CKPT = os.path.join(WEIGHTS_DIR, "UltraShape", "ultrashape_v1.pt")
CONFIG = os.path.join(ULTRASHAPE_DIR, "configs", "infer_dit_refine.yaml")
STUB_DIR = os.environ.get("IMG3D_REFINE_STUBS", os.path.join(WS, "img-to-3d", ".refine-stubs"))

# 跟官方範例一樣：表面取樣 20 萬 4800 個尖角點＋20 萬 4800 個均勻點
SHARP_POINTS = 204800
UNIFORM_POINTS = 204800
DEFAULTS = {"steps": 30, "num_latents": 32768, "octree": 1024, "chunk": 8000, "scale": 0.99, "seed": 42}

# 表面取樣固定用這個：同一個網格 → 同一組體素（跟種子無關）。種子只決定體素的順序和雜訊。
# 以前沒有固定：體素有 3 % 不一樣、順序全部不一樣，所以「同一個種子」其實每次都是另一個結果（spec-round7 §1.1）
SURFACE_SEED = 0

FAKE = False
PIPE = None
VOXEL_RES = 128
STUBBED = []

FLASH_STUB = '''"""替身（img-to-3d 的二次精修背景程式自己寫的）：這套環境沒有 flash_attn。
UltraShape 只有在給了圖片遮罩時才會呼叫它，我們不給，所以不會真的用到。"""


def flash_attn_varlen_func(*args, **kwargs):
    raise RuntimeError("flash_attn 沒有安裝（替身）：二次精修不應該走到這裡，把紀錄包傳回來")
'''


# ───────────────────────── 可以重做的表面取樣 ─────────────────────────

_DRAWS = [0]             # 這次讀網格已經取樣幾次（_seeded_numpy 進去時歸零）


@contextlib.contextmanager
def _seeded_numpy(seed):
    """上游的 surface_loaders 用沒給種子的 np.random.rand 和 np.random.default_rng()：這裡面全部固定，出去還原。"""
    import numpy as np
    orig, state, count = np.random.default_rng, np.random.get_state(), [0]

    def rng(s=None):
        if s is None:
            count[0] += 1
            s = [int(seed), count[0]]
        return orig(s)
    np.random.default_rng = rng
    np.random.seed(int(seed) % 2**32)
    _DRAWS[0] = 0
    try:
        yield
    finally:
        np.random.default_rng = orig
        np.random.set_state(state)


def _sample_pointcloud(mesh, num=200000):
    """跟上游的 sample_pointcloud 一樣，只差種子固定：trimesh 的 mesh.sample() 用它自己的亂數，上面那個管不到。"""
    import numpy as np
    import torch
    import trimesh
    _DRAWS[0] += 1
    points, face_idx = trimesh.sample.sample_surface(mesh, num, seed=SURFACE_SEED * 1000 + _DRAWS[0])[:2]
    normals = mesh.face_normals[face_idx]
    return (torch.from_numpy(np.asarray(points).astype(np.float32)),
            torch.from_numpy(np.asarray(normals).astype(np.float32)))


def _seed_loader(module):
    """把上游 surface_loaders 模組裡的 sample_pointcloud 換成上面那個（只換一次）。"""
    if getattr(module, "sample_pointcloud", None) is None:
        raise RuntimeError("上游的 surface_loaders 沒有 sample_pointcloud，取樣沒辦法固定（跑 upstream_contract.py）")
    module.sample_pointcloud = _sample_pointcloud          # 合約：upstream_contract.py


def _load_surface(loader, mesh_path, scale):
    """讀網格、取樣表面；同一個檔案每次都得到一樣的點。"""
    with _seeded_numpy(SURFACE_SEED):
        return loader(mesh_path, normalize_scale=scale)   # 合約：upstream_contract.py


# ───────────────────────── 正式模式 ─────────────────────────

def _paths():
    """上游原始碼放到 sys.path 最前面；flash_attn 真的沒有才把替身放在最後面。"""
    import importlib.util
    if ULTRASHAPE_DIR not in sys.path:
        sys.path.insert(0, ULTRASHAPE_DIR)
    if importlib.util.find_spec("flash_attn") is None and "flash_attn" not in STUBBED:
        os.makedirs(STUB_DIR, exist_ok=True)
        with open(os.path.join(STUB_DIR, "flash_attn.py"), "w", encoding="utf-8") as fh:
            fh.write(FLASH_STUB)
        sys.path.append(STUB_DIR)
        STUBBED.append("flash_attn")
        workerlib.log("flash_attn 沒有安裝：用替身（只有圖片遮罩會用到，我們不給）")


def load_real(req, progress):
    global PIPE, VOXEL_RES
    if PIPE is not None:
        return {"load_secs": 0.0}
    t0 = time.time()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not os.path.exists(CKPT):
        raise FileNotFoundError("找不到二次精修的權重 %s（重跑 start.ps1）" % CKPT)
    _paths()
    progress(0.05, "載入二次精修程式…")
    import torch
    from omegaconf import OmegaConf
    from ultrashape.pipelines import UltraShapePipeline
    from ultrashape import surface_loaders
    from ultrashape.utils.misc import instantiate_from_config   # 合約：upstream_contract.py

    _seed_loader(surface_loaders)
    cfg = OmegaConf.load(CONFIG)
    p = cfg.model.params
    VOXEL_RES = int(p.vae_config.params.voxel_query_res)
    progress(0.15, "建立模型（含 DINOv2 圖片編碼器）…")
    vae = instantiate_from_config(p.vae_config)
    dit = instantiate_from_config(p.dit_cfg)
    conditioner = instantiate_from_config(p.conditioner_config)
    scheduler = instantiate_from_config(p.scheduler_cfg)
    image_processor = instantiate_from_config(p.image_processor_cfg)
    progress(0.4, "讀權重（7.4 GB，第一次約 1 分鐘）…")
    weights = torch.load(CKPT, map_location="cpu", weights_only=True)
    vae.load_state_dict(weights["vae"], strict=True)
    dit.load_state_dict(weights["dit"], strict=True)
    conditioner.load_state_dict(weights["conditioner"], strict=True)
    del weights
    gc.collect()
    progress(0.75, "搬上顯卡…")
    for m in (vae, dit, conditioner):
        m.eval()
        m.to(dtype=torch.float16)
        m.to("cuda")
    gc.collect()
    if hasattr(vae, "enable_flashvdm_decoder"):
        vae.enable_flashvdm_decoder()      # 合約：upstream_contract.py
    pipe = UltraShapePipeline(vae=vae, model=dit, scheduler=scheduler, conditioner=conditioner,   # 合約：upstream_contract.py
                              image_processor=image_processor, device="cuda", dtype=torch.float16)
    PIPE = pipe
    return {"load_secs": round(time.time() - t0, 1), "stubbed": list(STUBBED),
            "vram_gb": round(torch.cuda.memory_allocated() / 2**30, 2)}


def _settings(req):
    s = dict(DEFAULTS)
    for k in s:
        if req.get(k) is not None:
            s[k] = type(DEFAULTS[k])(req[k])
    return s


def _image(req):
    """主程式去背好的圖；沒有透明背景 → ValueError（中文）。"""
    from PIL import Image
    image = Image.open(req["image"])
    image.load()
    err = workerlib.check_alpha(image)
    if err:
        raise ValueError(err)
    return image


def _cells(pc, res):
    """點 (N, 3) → 每個點在哪一格（跟上游 voxelize_from_point 一樣的算法）。"""
    import torch
    return torch.clamp(torch.floor((pc + 1.0) / 2.0 * res).long(), 0, res - 1)


def _head_fine(pc, head, seed, num_latents):
    """實驗 E3（spec-round7 §9，預設不用）：頭的那一個球裡面改用 256 格的體素，其他地方還是 128 格（編號 × 2）。
    不重複填滿：有幾格就幾個 token（最多 num_latents）。回傳 (1, k, 3)，座標是 256 格的。"""
    import torch
    coarse = _cells(pc, VOXEL_RES)
    centre = (coarse.float() + 0.5) * (2.0 / VOXEL_RES) - 1.0
    c = torch.tensor([float(x) for x in head["c"]], device=pc.device, dtype=torch.float32)
    inside = (centre - c).norm(dim=-1) <= float(head["r"])     # 用格子的中心分：一格不會一半粗一半細
    idx = torch.unique(torch.cat([coarse[~inside] * 2, _cells(pc.float()[inside], VOXEL_RES * 2)]), dim=0)
    torch.manual_seed(int(seed))
    return idx[torch.randperm(len(idx), device=idx.device)][:int(num_latents)].unsqueeze(0)


def _surface_voxels(mesh_path, s, head=None):
    """網格 → 有表面的體素（1, k, 3）。同一個網格、同一個種子 → 完全一樣。
    回傳 (voxel_idx, {"voxels": 有幾格, "voxels_sha": 這組格子的指紋})。"""
    import torch
    from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
    from ultrashape.utils import voxelize_from_point   # 合約：upstream_contract.py
    loader = SharpEdgeSurfaceLoader(num_sharp_points=SHARP_POINTS, num_uniform_points=UNIFORM_POINTS)
    surface = _load_surface(loader, mesh_path, s["scale"]).to("cuda", dtype=torch.float16)
    pc = surface[:, :, :3]
    cells = torch.unique(_cells(pc[0], VOXEL_RES), dim=0).cpu().numpy().astype("<i2")     # 排好的
    info = {"voxels": int(len(cells)), "voxels_sha": hashlib.sha1(cells.tobytes()).hexdigest()[:12]}
    if head:
        return _head_fine(pc[0], head, s["seed"], s["num_latents"]), info
    torch.manual_seed(s["seed"])          # 體素抽樣用全域亂數：固定種子才重做得出來
    _, voxel_idx = voxelize_from_point(pc, s["num_latents"], resolution=VOXEL_RES)
    return voxel_idx, info


def _step_cb(progress, steps, lo, span):
    def cb(step_idx, _t, _out):
        progress(lo + span * (step_idx + 1) / float(max(1, steps)), "精修中（第 %d／%d 步）…" % (step_idx + 1, steps))
    return cb


def run_real(req, progress):
    import torch
    import trimesh

    if PIPE is None:
        load_real(req, progress)
    s = _settings(req)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    image = _image(req)
    progress(0.05, "在原本的網格上取樣 40 萬個點…")
    voxel_idx, vinfo = _surface_voxels(req["mesh"], s)
    generator = torch.Generator("cuda").manual_seed(s["seed"])
    steps = int(s["steps"])
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        meshes, _lat = PIPE(image=image, voxel_cond=voxel_idx, generator=generator, box_v=1.0,   # 合約：upstream_contract.py
                            mc_level=0.0, octree_resolution=int(s["octree"]), num_inference_steps=steps,
                            num_chunks=int(s["chunk"]), enable_pbar=False,
                            callback=_step_cb(progress, steps, 0.1, 0.7), callback_steps=1)
    mesh = meshes[0] if isinstance(meshes, list) else meshes
    if mesh is None or len(mesh.faces) == 0:
        raise RuntimeError("二次精修沒有產生出表面")
    progress(0.9, "存檔…")
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    wt = bool(tm.is_watertight)
    tm.export(req["out"])
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.empty_cache()
    return dict({"n_faces_raw": int(len(tm.faces)), "watertight_raw": wt, "secs": round(time.time() - t0, 1),
                 "vram_peak_gb": peak, "settings": s}, **vinfo)


def sample_real(req, progress):
    """只跑擴散：圖片＋網格 → latent 檔案（req["latents"]）。解碼是 decode 的事。"""
    import torch

    if PIPE is None:
        load_real(req, progress)
    s = _settings(req)
    head = req.get("head") if req.get("head_fine") else None
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    image = _image(req)
    progress(0.05, "在原本的網格上取樣 40 萬個點…")
    voxel_idx, vinfo = _surface_voxels(req["mesh"], s, head)
    generator = torch.Generator("cuda").manual_seed(s["seed"])
    steps = int(s["steps"])
    more = {} if req.get("guidance") is None else {"guidance_scale": float(req["guidance"])}
    old_res = PIPE.model.voxel_query_res
    try:
        if head:
            PIPE.model.voxel_query_res = VOXEL_RES * 2      # 位置編碼：座標是 256 格的（合約：upstream_contract.py）
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lat, _ = PIPE(image=image, voxel_cond=voxel_idx, generator=generator,   # 合約：upstream_contract.py
                          output_type="latent", num_inference_steps=steps, enable_pbar=False,
                          callback=_step_cb(progress, steps, 0.1, 0.85), callback_steps=1, **more)
    finally:
        PIPE.model.voxel_query_res = old_res
    tmp = req["latents"] + ".tmp"
    torch.save({"v": 1, "latents": lat.detach().to("cpu").clone(), "voxel_idx": voxel_idx[0].to("cpu", torch.int16),
                "seed": int(s["seed"]), "settings": s}, tmp)
    os.replace(tmp, req["latents"])
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.empty_cache()
    return dict({"secs": round(time.time() - t0, 1), "vram_peak_gb": peak, "settings": s,
                 "tokens": int(voxel_idx.shape[1])}, **vinfo)


def _actual_res(octree):
    """解碼器實際用的最細格數（1024 → 1008）；facepick.actual_res 是同一個算法（測試會比對）。"""
    r = [int(octree)]
    while r[-1] // 2 >= 63:
        r.append(r[-1] // 2)
    return (round(r[-1] / 4) * 4 - 1) * 2 ** (len(r) - 1)


def _bounds(req):
    b = req.get("bounds")
    if not b:
        return None
    b = [float(x) for x in b]
    if len(b) != 6 or not all(b[i] < b[i + 3] for i in range(3)):
        raise ValueError("bounds 要六個數字（最小的三個、最大的三個）")
    return b


def _bad_latents(path, why):
    return RuntimeError("候選的資料檔讀不出來（%s）：%s" % (os.path.basename(str(path)), why))


def decode_real(req, progress):
    """latent 檔案 → 網格（req["out"]）。給 bounds → 只解那個方塊，裡面沒有表面就回 {"empty": true}（不是錯誤）。"""
    import torch
    import trimesh

    path = req["latents"]
    if not os.path.exists(path):
        raise _bad_latents(path, "檔案不見了")
    box = _bounds(req)
    if PIPE is None:
        load_real(req, progress)
    s = _settings(req)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        d = torch.load(path, map_location="cuda", weights_only=True)
        lat = d["latents"]
        ok = d.get("v") == 1 and lat.ndim == 3 and lat.shape[0] == 1 and lat.shape[2] == 64
    except MemoryError:
        raise
    except Exception as e:   # noqa: BLE001 — 壞檔、不是我們存的檔
        if workerlib.is_oom(e):
            raise
        raise _bad_latents(path, repr(e)[:200]) from e
    if not ok:
        raise _bad_latents(path, "格式不對")
    progress(0.2, "解出網格…")
    # 不改 latent 的型別：跟 run 裡面取樣完直接解碼的一模一樣
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        meshes = PIPE._export(lat, "trimesh", box if box else 1.0, 0.0, int(s["chunk"]), int(s["octree"]), None,   # 合約：upstream_contract.py
                              enable_pbar=False)
    mesh = meshes[0] if isinstance(meshes, list) else meshes
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.empty_cache()
    r = {"octree": int(s["octree"]), "actual": _actual_res(s["octree"]), "vram_peak_gb": peak}
    if mesh is None or len(mesh.faces) == 0:
        if box:
            return dict(r, empty=True, n_faces_raw=0, watertight_raw=None, secs=round(time.time() - t0, 1))
        raise RuntimeError("二次精修沒有產生出表面")
    progress(0.9, "存檔…")
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    wt = bool(tm.is_watertight) if not box else None       # 切出來的一塊一定不封閉，不用算
    tm.export(req["out"])
    return dict(r, n_faces_raw=int(len(tm.faces)), watertight_raw=wt, secs=round(time.time() - t0, 1))


# ───────────────────────── 假模式 ─────────────────────────

def load_fake(req, progress):
    time.sleep(0.2)
    return {"load_secs": 0.2, "fake": True}


def _fake_faults(s):
    """假裝當掉／顯示記憶體不足（run 和 sample 共用）。"""
    if os.environ.get("IMG3D_FAKE_REFINE_CRASH") == "1":
        workerlib.log("IMG3D_FAKE_REFINE_CRASH=1：假裝當掉")
        os._exit(3)
    oom = os.environ.get("IMG3D_FAKE_REFINE_OOM", "")
    if oom == "2" or (oom == "1" and s["num_latents"] > 16384):
        raise MemoryError("CUDA out of memory (fake, num_latents %d)" % s["num_latents"])


def _fake_shape(mesh_path, s, seed, phase=0.0):
    """輸入的網格＋看得出來的細紋。seed：BLOB_SEEDS 比對用；phase：紋路的相位（候選之間要不一樣）。回傳 (頂點, 面)。"""
    import numpy as np
    import trimesh
    m = trimesh.load(mesh_path, force="mesh", process=False)
    m = trimesh.Trimesh(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces), process=True)
    while len(m.faces) < 60000:
        m = m.subdivide()
    # 跟官方的讀檔一樣先正規化到 ±scale（輸出的位置、大小跟輸入不一樣，後面的流程本來就會重新縮放）
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2.0)
    m.apply_scale(2.0 * s["scale"] / float(max(hi - lo)))
    # 「細節」：看得出來的細紋（越細的設定紋路越密）
    v = np.asarray(m.vertices)
    k = 60.0 if s["num_latents"] > 16384 else 40.0
    bump = 0.006 * np.sin(k * v[:, 0] + phase) * np.sin(k * v[:, 1] + phase) * np.sin(k * v[:, 2] + phase)
    v = v + m.vertex_normals * bump[:, None]
    if os.environ.get("IMG3D_FAKE_REFINE_DRIFT") == "1":
        v = v * np.array([1.25, 1.0, 1.0])
    faces = np.asarray(m.faces)
    if str(seed) in os.environ.get("IMG3D_FAKE_REFINE_BLOB_SEEDS", "").split(","):
        b = trimesh.creation.icosphere(3, 0.22)                 # 這幾個種子會「跑掉」：憑空長出一塊
        b.apply_translation(v[int(np.argmax(v[:, 1]))] + np.array([0.0, 0.05, 0.0]))
        faces = np.vstack([faces, np.asarray(b.faces) + len(v)])
        v = np.vstack([v, np.asarray(b.vertices)])
    return v, faces


def _fake_holes(v, faces):
    """真的輸出不封閉（實驗 R1：386 萬面、不封閉）：挖幾個小洞。"""
    import numpy as np
    import trimesh
    out = trimesh.Trimesh(v, faces, process=False)
    keep = np.ones(len(out.faces), bool)
    keep[:: max(1, len(out.faces) // 6)] = False
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return out


def run_fake(req, progress):
    s = _settings(req)
    t0 = time.time()
    _image(req)
    secs = float(os.environ.get("IMG3D_FAKE_SECS", "1"))
    progress(0.2, "（假）精修中…")
    time.sleep(0.3 * secs)
    _fake_faults(s)
    out = _fake_holes(*_fake_shape(req["mesh"], s, req.get("seed")))
    progress(0.8, "（假）存檔…")
    time.sleep(0.2 * secs)
    out.export(req["out"])
    return {"n_faces_raw": int(len(out.faces)) * 20, "watertight_raw": bool(out.is_watertight),
            "secs": round(time.time() - t0, 1), "vram_peak_gb": None, "settings": s, "fake": True,
            "voxels": 0, "voxels_sha": "fake"}


def sample_fake(req, progress):
    """假的 latent 檔案：記住網格和種子的 JSON，decode_fake 再照著做出來。"""
    s = _settings(req)
    t0 = time.time()
    _image(req)
    secs = float(os.environ.get("IMG3D_FAKE_SECS", "1"))
    progress(0.2, "（假）精修中…")
    time.sleep(0.3 * secs)
    _fake_faults(s)
    if not os.path.exists(req["mesh"]):
        raise FileNotFoundError(req["mesh"])
    with open(req["latents"], "w", encoding="utf-8") as fh:
        json.dump({"v": 1, "fake": True, "mesh": os.path.abspath(req["mesh"]), "seed": int(s["seed"]), "settings": s}, fh)
    progress(1.0, "（假）存檔…")
    return {"secs": round(time.time() - t0, 1), "vram_peak_gb": None, "settings": s, "fake": True,
            "voxels": 0, "voxels_sha": "fake", "tokens": int(s["num_latents"])}


def decode_fake(req, progress):
    """假的解碼：跟 run_fake 一樣的形狀，紋路的相位跟種子有關；輸出跟真的一樣往方塊的角落縮一點點（facepick.fix_frame 會還原）。"""
    import numpy as np
    s = _settings(req)
    t0 = time.time()
    box = _bounds(req)
    try:
        with open(req["latents"], encoding="utf-8") as fh:
            d = json.load(fh)
        if d["v"] != 1:
            raise ValueError("v")
        seed, mesh, num = int(d["seed"]), d["mesh"], int(d["settings"]["num_latents"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise _bad_latents(req.get("latents"), repr(e)[:200]) from e
    progress(0.2, "（假）解出網格…")
    time.sleep(0.1 * float(os.environ.get("IMG3D_FAKE_SECS", "1")))
    v, faces = _fake_shape(mesh, dict(s, num_latents=num), seed, 0.7 * seed)
    bmin = np.array(box[:3] if box else [-1.0] * 3)
    actual = _actual_res(s["octree"])
    r = {"octree": int(s["octree"]), "actual": actual, "vram_peak_gb": None, "fake": True}
    if box:
        ok = ((v >= bmin) & (v <= np.array(box[3:]))).all(axis=1)
        faces = faces[ok[faces].all(axis=1)]
        if not len(faces):
            return dict(r, empty=True, n_faces_raw=0, watertight_raw=None, secs=round(time.time() - t0, 1))
    out = _fake_holes(bmin + (v - bmin) * actual / float(int(s["octree"]) + 1), faces)
    out.export(req["out"])
    return dict(r, n_faces_raw=int(len(out.faces)) * 20, watertight_raw=bool(out.is_watertight) if not box else None,
                secs=round(time.time() - t0, 1))


def main():
    global FAKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    FAKE = args.fake
    if FAKE:
        workerlib.serve({"load": load_fake, "run": run_fake, "sample": sample_fake, "decode": decode_fake}, "refine（假）")
    else:
        workerlib.serve({"load": load_real, "run": run_real, "sample": sample_real, "decode": decode_real}, "refine")


if __name__ == "__main__":
    main()
