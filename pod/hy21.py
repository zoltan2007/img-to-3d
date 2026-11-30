# -*- coding: utf-8 -*-
"""Hunyuan3D-2.1：取樣一次、留下潛在向量（latent），之後要多細就解碼幾次（第五輪）。

  sample(pipe, image, steps, guidance, seed)   → latent（numpy float16，4096 × 64，約 0.5 MB）
  decode(pipe, latent, octree, decoder)        → (trimesh, info)：同一個形狀，網格解析度 256／384／512／768
  save_latent(d, latent, info) / load_latent(d) 存成 <資料夾>/latent.npy

為什麼這樣做：以前「更細」等於重新抽一次獎（換一個形狀）。分成取樣、解碼兩段之後，
更細就是「同一個形狀、取得更密」，保證是同一個東西，而且不用再取樣（只花解碼的時間）。

解碼器：
  dense  密的格子（(res+1)³ 個點全算，上游預設）
  hier   只算表面附近（這個檔案的 HierDecoder，注意力是精確的，不是近似）
  flash  FlashVDM（每塊只挑前幾名的 key，是近似；只給草稿用）

hier 為什麼自己寫：上游的 HierarchicalVolumeDecoding（Hunyuan3D-2 和 2.1 固定的版本都一樣）把格子編號換成座標時
用了整數型別（格距 0.0105 變成 0），第二層開始查詢點全部擠在同一個角落，接著 torch.cat 空清單。
2026-11-30 在真的顯卡上看到的（自我測試 G08）。做法照上游，只有座標改成浮點數。

上游的呼叫：pipe(..., output_type="latent", callback=…) 和 pipe._export(...)（私有函式，
upstream_contract.py 有檢查；不在了就照 _export 的內容自己做一次）。
這個檔案 import 時不需要 torch（測試、假模式用 fake_latent／fake_decode）。
"""
import os
import time

import numpy as np

LATENT_FILE = "latent.npy"
LATENT_SHAPE = (4096, 64)
# 精細（512）用哪個解碼器——實驗 E1（2026-11-30，RTX 3090）：hier512 跟 dense512 算出來一模一樣
# （897,782 面、表面差 0.000 mm），5 秒對 103 秒 → 用 "hier"
FINE_DECODER = "hier"
# 更細（768）用哪個解碼器（dense 的 769³ 格子要 4.55 億次查詢，不實際）
FINER_DECODER = "hier"
FINER_OCTREE = 768
DECODERS = ("dense", "hier", "flash")
# hier 超過這個解析度就改用 32 位元算（座標範圍 ±1.01，16 位元浮點數在 0.5–1 之間一格是 0.0005，
# 768 的格距 0.0026 只有 5 格）。實驗 E1（2026-11-30，RTX 3090，公仔圖）：768 用 16 和 32 位元算出來的表面
# 只差 0.013 mm（p95，150 mm 高），32 位元要 42 秒、16 位元 17 秒 → 不值得，關掉（設成很大的數）。
HIER_FP32_ABOVE = 10**9
HIER_MIN_RES = 63


class Cancelled(Exception):
    """取樣中途 should_stop() 回傳 True。"""


def _log(log, msg):
    try:
        (log or print)(msg)
    except Exception:   # noqa: BLE001
        pass


# ───────────────────────── 真的（要顯卡） ─────────────────────────

def sample(pipe, image, steps, guidance, seed, on_step=None, should_stop=None):
    """取樣（擴散那一段），不解碼。image = RGBA 的 PIL 圖（已經 frame_square 過）。回傳 float16 (4096, 64)。
    on_step(frac)：每一步呼叫一次；should_stop() 回傳 True → 丟 Cancelled（下一步之前）。"""
    import torch
    n = max(1, int(steps))

    def cb(i, _t, _out):
        if on_step is not None:
            on_step(min(1.0, (int(i) + 1) / float(n)))
        if should_stop is not None and should_stop():
            raise Cancelled()

    # 合約：upstream_contract.py（__call__ 的 output_type="latent" 直接回傳 latents，不解碼）
    out = pipe(image=image, num_inference_steps=n, guidance_scale=float(guidance),
               generator=torch.manual_seed(int(seed)), output_type="latent", enable_pbar=False,
               callback=cb, callback_steps=1)
    lat = out[0] if isinstance(out, (list, tuple)) else out
    if getattr(lat, "dim", None) is not None and lat.dim() == 3:
        lat = lat[0]
    return lat.float().cpu().numpy().astype(np.float16)


class HierDecoder(object):
    """只算表面附近：先用粗的格子全算一次，之後每一層只在「上一層表面附近」的格子點查詢（其他留 NaN）。
    介面跟上游的 volume decoder 一樣（vae.latents2mesh 會呼叫它）。回傳 (1, D, D, D) 的 float32。"""

    def __init__(self, fp32_above=None):
        self.fp32_above = HIER_FP32_ABOVE if fp32_above is None else fp32_above
        self.queries = 0

    @staticmethod
    def _dilate(vol):
        import torch.nn.functional as F
        return F.max_pool3d(vol[None, None], kernel_size=3, stride=1, padding=1)[0, 0]

    def _query(self, geo_decoder, latents, pts, num_chunks):
        import torch
        out = []
        for a in range(0, pts.shape[0], num_chunks):
            q = pts[a:a + num_chunks][None].to(latents.dtype)
            out.append(geo_decoder(queries=q, latents=latents)[0, :, 0].float())
        self.queries += int(pts.shape[0])
        return torch.cat(out, dim=0)

    @staticmethod
    def _near_surface(grid, level):
        """正負號跟旁邊（六個方向）不一樣的格子點 = 表面穿過的地方。沒算過的格子（-10000）不算。"""
        import torch
        valid = grid > -9000
        sgn = torch.sign(grid - level)
        out = torch.zeros_like(valid)
        n = grid.shape[0]
        for ax in range(3):
            a, b = sgn.narrow(ax, 0, n - 1), sgn.narrow(ax, 1, n - 1)
            d = (a != b) & valid.narrow(ax, 0, n - 1) & valid.narrow(ax, 1, n - 1)
            out.narrow(ax, 0, n - 1).logical_or_(d)
            out.narrow(ax, 1, n - 1).logical_or_(d)
        return out

    def __call__(self, latents, geo_decoder, bounds=1.01, num_chunks=10000, mc_level=0.0,
                 octree_resolution=None, min_resolution=HIER_MIN_RES, **kwargs):
        import torch
        res = int(octree_resolution)
        levels = []
        r = res
        if r < min_resolution:
            levels.append(r)
        while r >= min_resolution:
            levels.append(r)
            r //= 2
        levels.reverse()
        if isinstance(bounds, (int, float)):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
        bmin = np.array(bounds[0:3], dtype=np.float32)
        bmax = np.array(bounds[3:6], dtype=np.float32)
        device = latents.device
        wide = res > self.fp32_above
        was = next(geo_decoder.parameters()).dtype
        if wide and was != torch.float32:
            geo_decoder.float()
            latents = latents.float()
        self.queries = 0
        try:
            with torch.no_grad():
                n0 = levels[0] + 1
                # 跟上游的密格子同一組座標（np.linspace，float32；順序 ij）
                ax = [torch.from_numpy(np.linspace(bmin[i], bmax[i], n0, dtype=np.float32)).to(device)
                      for i in range(3)]
                pts = torch.stack(torch.meshgrid(ax[0], ax[1], ax[2], indexing="ij"), dim=-1).reshape(-1, 3)
                grid = self._query(geo_decoder, latents, pts, num_chunks).view(n0, n0, n0)
                t_min = torch.tensor(bmin, dtype=torch.float32, device=device)
                for lv in levels[1:]:
                    n = lv + 1
                    step = torch.tensor((bmax - bmin) / float(lv), dtype=torch.float32, device=device)
                    near = (self._near_surface(grid, mc_level) | (grid.abs() < 0.95)).to(torch.float16)
                    last = lv == levels[-1]
                    if not last:
                        near = self._dilate(near)
                    ix, iy, iz = torch.where(near > 0)
                    del near
                    mark = torch.zeros((n, n, n), dtype=torch.float16, device=device)
                    mark[ix * 2, iy * 2, iz * 2] = 1
                    for _ in range(2 if last else 1):
                        mark = self._dilate(mark)
                    idx = torch.where(mark > 0)
                    del mark
                    if idx[0].numel() == 0:
                        raise RuntimeError("no surface（第 %d 層找不到表面附近的格子）" % lv)
                    pts = torch.stack(idx, dim=1).to(torch.float32) * step + t_min      # 浮點數座標（上游錯在這裡）
                    vals = self._query(geo_decoder, latents, pts, num_chunks)
                    del pts
                    grid = torch.full((n, n, n), -10000.0, dtype=torch.float32, device=device)
                    grid[idx] = vals
                    del idx, vals
                grid[grid == -10000.0] = float("nan")
                return grid[None]
        finally:
            if wide and was != torch.float32:
                geo_decoder.to(was)


def set_decoder(pipe, decoder, log=print):
    """切換 VAE 的解碼器。回傳真的設成哪一個；出錯就退回 "dense"（記一行）。"""
    try:
        # 合約：upstream_contract.py
        if decoder == "hier":
            # 先照上游的方式設好表面擷取（mc），再把它壞掉的 HierarchicalVolumeDecoding 換成這裡的
            pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=False, topk_mode="mean", mc_algo="mc")
            pipe.vae.volume_decoder = HierDecoder()
        elif decoder == "flash":
            pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
        else:
            pipe.vae.enable_flashvdm_decoder(enabled=False)
            return "dense"
        return decoder
    except Exception as e:   # noqa: BLE001
        _log(log, "Hunyuan3D-2.1 解碼器切換失敗（%s → dense）：%r" % (decoder, e))
        try:
            pipe.vae.enable_flashvdm_decoder(enabled=False)
        except Exception:   # noqa: BLE001
            pass
        return "dense"


def drop_nonfinite(mesh):
    """只算表面附近的解碼器，沒算到的格子是 NaN：碰到不是有限數的頂點的面刪掉。回傳 (網格, 刪了幾個面)。"""
    v = np.asarray(mesh.vertices)
    ok = np.isfinite(v).all(axis=1)
    if ok.all():
        return mesh, 0
    keep = ok[np.asarray(mesh.faces)].all(axis=1)
    bad = int((~keep).sum())
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    return mesh, bad


def _export(pipe, lat, octree, num_chunks):
    """pipe._export 的內容（_export 不在了才用；跟 pipelines.py:658-691 一樣的順序）。"""
    if hasattr(pipe, "_export"):
        # 合約：upstream_contract.py（私有函式）
        return pipe._export(lat, output_type="trimesh", box_v=1.01, mc_level=0.0, num_chunks=int(num_chunks),
                            octree_resolution=int(octree), mc_algo=None, enable_pbar=False)
    from hy3dshape.pipelines import export_to_trimesh
    x = pipe.vae(1.0 / pipe.vae.scale_factor * lat)
    out = pipe.vae.latents2mesh(x, bounds=1.01, mc_level=0.0, num_chunks=int(num_chunks),
                                octree_resolution=int(octree), mc_algo=None, enable_pbar=False)
    return export_to_trimesh(out)


def decode(pipe, latent, octree, decoder, num_chunks=8000, log=print):
    """同一個 latent → 網格。回傳 (trimesh, info)；info = octree、decoder、secs、faces_raw、vram_peak_gb、nan_faces。"""
    import torch
    t0 = time.time()
    used = set_decoder(pipe, decoder, log)
    if int(octree) > 512 and used == "dense":
        raise RuntimeError("finer decode unavailable（只算表面附近的解碼器開不起來，768 不能用密的格子算）")
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:   # noqa: BLE001
        pass
    with torch.inference_mode():
        lat = torch.from_numpy(np.asarray(latent, dtype=np.float16)[None]).to(pipe.device, pipe.dtype)
        out = _export(pipe, lat, octree, num_chunks)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    if mesh is None:
        raise RuntimeError("no surface（這個形狀沒有取出表面）")
    mesh, bad = drop_nonfinite(mesh)
    from hy3dshape import DegenerateFaceRemover, FloaterRemover
    mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
    try:
        vram = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:   # noqa: BLE001
        vram = None
    return mesh, {"octree": int(octree), "decoder": used, "secs": round(time.time() - t0, 2),
                  "faces_raw": int(len(mesh.faces)), "vram_peak_gb": vram, "nan_faces": bad}


# ───────────────────────── 存、讀 ─────────────────────────

def save_latent(d, latent, info=None):
    """存成 d/latent.npy。回傳要寫進 meta["latent"] 的 dict。"""
    a = np.asarray(latent, dtype=np.float16)
    np.save(os.path.join(d, LATENT_FILE), a)
    meta = {"model": "hunyuan21", "shape": list(a.shape), "dtype": "float16"}
    meta.update(info or {})
    return meta


def load_latent(d, pipe=None):
    """讀 d/latent.npy；沒有 → None。形狀跟模型的不一樣 → ValueError。"""
    p = os.path.join(d, LATENT_FILE)
    if not os.path.exists(p):
        return None
    a = np.load(p)
    want = tuple(getattr(getattr(pipe, "vae", None), "latent_shape", None) or LATENT_SHAPE)
    if tuple(a.shape) != want:
        raise ValueError("latent 形狀 %s 跟模型的 %s 不一樣" % (tuple(a.shape), want))
    return a.astype(np.float16)


# ───────────────────────── 假的（測試、--fake） ─────────────────────────

def fake_latent(seed):
    """假的 latent。第一列前 4 格記著種子（0–255 的整數，float16 存得剛好），fake_decode 才知道是哪個形狀。"""
    lat = np.random.RandomState(int(seed) % (2**31)).randn(*LATENT_SHAPE).astype(np.float16)
    v = int(seed) % (2**31)
    lat[0, :4] = [(v >> (8 * i)) & 255 for i in range(4)]
    return lat


def fake_seed(latent):
    a = np.asarray(latent, dtype=np.float32)[0, :4]
    return int(sum(int(round(x)) << (8 * i) for i, x in enumerate(a)))


def fake_decode(latent, octree, seed, secs=0.0):
    """假的解碼：橢球（寬度、上半身往哪邊歪依種子不同）＋一圈放射狀的波紋，解析度越高面越多、波紋越明顯
    （所以「更細」跟「精細」量得出差別）。同樣的種子、解析度 → 一模一樣。"""
    import trimesh
    octree = int(octree)
    if seed is None:
        seed = fake_seed(latent)
    if secs:
        time.sleep(secs * (0.4 if octree <= 256 else 0.7 if octree <= 512 else 1.0))
    sub = 3 if octree <= 256 else 4 if octree <= 512 else 5
    amp = 0.0 if octree <= 256 else 0.004 if octree <= 512 else 0.010
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    v = np.asarray(m.vertices, dtype=np.float64)
    if amp:
        th = np.arctan2(v[:, 2], v[:, 0])
        v = v * (1.0 + amp * np.sin(14 * th) * np.cos(9 * v[:, 1]))[:, None]
    k = (int(seed) * 7) % 5
    sx = 0.80 + 0.08 * k
    v = v * (np.array([sx, 1.0, 0.7]) * 0.8)
    # 上半身往左或往右歪（依種子）：轉方位角做不出這種差別，所以輪廓分數分得出哪個種子才對
    lean = -1.2 + 0.6 * k
    v[:, 0] += lean * 0.8 * np.clip(v[:, 1] / 0.8, 0, None) ** 2
    return trimesh.Trimesh(v, np.asarray(m.faces), process=False)
