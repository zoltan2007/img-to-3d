#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r5_score.py — 第五輪規格的實驗小工具（只用 CPU，不用顯卡）：模型的輪廓跟去背圖比「容許邊界誤差的 IoU」。

  python r5_score.py <作品資料夾> [<作品資料夾> ...]
      讀 meta.json、cutout.png 和 GLB，印出各方位角 × 仰角 ×（有沒有左右鏡射）的 IoU 表（實驗 E0）
  python r5_score.py --cutout cutout.png a.glb b.glb ...
      幾個 GLB 跟同一張去背圖比，每個只印最佳值（實驗 E2、R1）

只用到這個專案自己的 render.py（跟縮圖同一個算圖器）、numpy、opencv、trimesh、Pillow。
規格 §5.4 的 pod/score.py 就是照這裡的做法寫的。放在 img-to-3d/tools/r5/，用 scp 傳到 Pod 的 /workspace/r5/。
"""
import json
import os
import sys

import cv2
import numpy as np
import trimesh
from PIL import Image

for _p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.dirname(os.path.abspath(__file__))):
    if _p and os.path.exists(os.path.join(_p, "render.py")):
        sys.path.insert(0, _p)
        break
import render  # noqa: E402

N = 256
FILL = 0.20


def core(mask, frac=0.035):
    """開運算（半徑跟 sqrt(面積) 成比例）去掉細的東西，只留最大塊。回傳 (核心, 半徑)。"""
    m = mask.astype(np.uint8)
    r = max(1, int(round(frac * np.sqrt(max(1, int(m.sum()))))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n > 2:
        o = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return o.astype(bool), r


def norm_tf(mask):
    """(s, tx, ty)：核心的重心移到正中間、核心面積變成 FILL·N²。"""
    c, _ = core(mask)
    if not c.any():
        c = mask
    ys, xs = np.nonzero(c)
    s = float(np.sqrt(FILL * N * N / float(len(xs))))
    return s, N / 2.0 - s * xs.mean(), N / 2.0 - s * ys.mean()


def warp(mask, tf):
    s, tx, ty = tf
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
    flag = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(mask.astype(np.uint8) * 255, M, (N, N), flags=flag) > 127


def silhouette(v, f, az, el, tf=None, size=N):
    """模型從 (az, el) 看過去的輪廓（正交投影）。tf 直接套在投影後的頂點上再畫，不用重新取樣。"""
    project, _c, _r, _R = render._camera(v, az, el, size, margin=0.04)
    sv = project(v)
    if tf is not None:
        s, tx, ty = tf
        sv = sv.copy()
        sv[:, 0] = sv[:, 0] * s + tx
        sv[:, 1] = sv[:, 1] * s + ty
    return render._raster(sv, f, size) >= 0


def tol_iou(P, R, t=2):
    """離對方 t 個像素以內的不算錯。回傳 (iou, 照片有模型沒有的比例, 模型多出來的比例)。"""
    k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    inter = int((P & R).sum())
    p_only = int((P & ~cv2.dilate(R.astype(np.uint8), k).astype(bool)).sum())
    r_only = int((R & ~cv2.dilate(P.astype(np.uint8), k).astype(bool)).sum())
    d = inter + p_only + r_only
    return (inter / float(d) if d else 0.0, p_only / float(max(1, P.sum())), r_only / float(max(1, R.sum())))


def pose_score(P, v, f, az, el, final=True):
    """一個姿勢的分數：先用 warp 找最好的 2D 縮放／位移，再直接在照片的座標裡重畫一次。"""
    raw = silhouette(v, f, az, el)
    if not raw.any():
        return 0.0, 1.0, 0.0, None
    s0, tx0, ty0 = norm_tf(raw)
    best = (-1.0, None)
    for ds in (0.95, 1.0, 1.05):
        for dx in (-3, 0, 3):
            for dy in (-3, 0, 3):
                tf = (s0 * ds, N / 2.0 - ds * (N / 2.0 - tx0) + dx, N / 2.0 - ds * (N / 2.0 - ty0) + dy)
                q = tol_iou(P, warp(raw, tf))[0]
                if q > best[0]:
                    best = (q, tf)
    if not final:
        return best[0], None, None, best[1]
    q = tol_iou(P, silhouette(v, f, az, el, best[1]))
    return q[0], q[1], q[2], best[1]


def thin_keep(P, R):
    c, r = core(P)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    thin = P & ~cv2.dilate(c.astype(np.uint8), k).astype(bool)
    if thin.sum() < 0.01 * P.sum():
        return None
    Rd = cv2.dilate(R.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return float((thin & Rd).sum()) / float(thin.sum())


def load_mesh(path, max_faces=60000):
    m = trimesh.load(path, force="mesh", process=False)
    if len(m.faces) > max_faces:
        try:
            import pymeshlab
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(m.vertices, dtype=np.float64),
                                       face_matrix=np.asarray(m.faces, dtype=np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(max_faces), preservetopology=True)
            c = ms.current_mesh()
            m = trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)
        except Exception as e:   # noqa: BLE001
            print("  （沒辦法簡化，照原樣算，會比較慢：%r）" % e)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def photo(path, flip=False):
    a = np.asarray(Image.open(path).convert("RGBA"))[..., 3] > 127
    if flip:
        a = a[:, ::-1]
    return warp(a, norm_tf(a))


def local_best(P, v, f, az0=0):
    best = None
    for el in (0, 10, 20):
        for az in (az0 - 15, az0, az0 + 15):
            q = pose_score(P, v, f, az, el)
            if best is None or q[0] > best[0]:
                best = (q[0], q[1], q[2], az, el, q[3])
    R = silhouette(v, f, best[3], best[4], best[5])
    return {"iou": round(best[0], 4), "missing": round(best[1], 4), "extra": round(best[2], 4),
            "az": best[3], "el": best[4], "thin_keep": thin_keep(P, R)}


def table(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    name = meta["files"].get("preview") or meta["files"]["glb"]
    v, f = load_mesh(os.path.join(d, name))
    print("== %s  %s  %s（%d 面，用來算的）" % (meta.get("id"), meta.get("model"), name, len(f)))
    azs = list(range(0, 360, 45))
    top = (-1, None)
    for flip in (False, True):
        P = photo(os.path.join(d, "cutout.png"), flip)
        print("  %s   az: %s" % ("鏡射  " if flip else "不鏡射", "  ".join("%5d" % a for a in azs)))
        for el in (0, 10, 20):
            row = []
            for az in azs:
                q = pose_score(P, v, f, az, el, final=False)[0]
                row.append(q)
                if q > top[0]:
                    top = (q, (az, el, flip))
            print("    el %2d      %s" % (el, "  ".join("%5.3f" % q for q in row)))
    az, el, flip = top[1]
    print("  最好：az=%d el=%d %s  IoU=%.3f" % (az, el, "鏡射" if flip else "不鏡射", top[0]))
    P = photo(os.path.join(d, "cutout.png"), flip)
    print("  在最好的方向附近細找：%s" % json.dumps(local_best(P, v, f, az), ensure_ascii=False))
    if az != 0 or flip:
        print("  照規格的假設（az=0、不鏡射）：%s" % json.dumps(local_best(photo(os.path.join(d, "cutout.png")), v, f, 0),
                                                          ensure_ascii=False))


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--cutout":
        P = photo(argv[1])
        for g in argv[2:]:
            v, f = load_mesh(g)
            r = local_best(P, v, f, 0)
            print("%-60s sil=%.1f missing=%.3f extra=%.3f thin_keep=%s az=%d el=%d" % (
                g[-60:], 100 * r["iou"], r["missing"], r["extra"],
                "-" if r["thin_keep"] is None else "%.2f" % r["thin_keep"], r["az"], r["el"]))
        return 0
    for d in argv:
        table(d.rstrip("/"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
