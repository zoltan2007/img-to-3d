# -*- coding: utf-8 -*-
"""第八輪「頭單獨重做」：把照片裡的頭裁出來當成一件單獨的東西生成，再接回身體（只用 CPU：numpy、OpenCV、trimesh、manifold3d）。

為什麼：全身照裡的臉很小，粗的形狀根本沒有臉，精修只能把錯的形狀變銳利。頭自己當一張照片，模型就有整個畫面可以用。

  crop(rgba, box)                 去背圖＋臉的框 → 只有頭（含頭髮、帽子、一小段脖子）的去背圖、左上角的位置
  camera(mesh, rgba, view)        模型座標 → 照片座標（x 右、y 上、z 朝向鏡頭；單位 = 照片的像素）
  place(...)                      頭放回照片裡原本的位置和大小；深度看不出來，用脖子對脖子決定
  join(body, head, face)          切掉舊的頭（只切含臉的那一塊、只切在脖子）、接上新的，結果是封閉的
  band(...)                       切口在後頸留下的一圈平台補成斜坡
  blend(raw, refined, ...)        頭髮用精修過的、臉用精修前的（精修常把眼睛刻成凹痕，頭髮卻清楚很多）
  swap(...)                       放回去＋接起來一次做完

接不起來（脖子對不到、切不出舊的頭、接完不封閉）→ SwapError，訊息是給使用者看的中文；絕不交出接壞的東西。
座標：做事的時候全部在「身體那張照片」的座標，最後才轉回身體模型的座標。
"""
import numpy as np

import render
import score

VIEW_MARGIN = 0.04          # score.silhouette 的相機留邊
SIDE = 1.15                 # 裁切範圍：臉的框左右各多幾倍框寬
UP = 1.35                   # 往上最多幾倍框高（帽子）
NECK = (0.06, 0.32)         # 臉的框底下再留幾倍框高（一小段脖子）：最少、最多；碰到肩膀（突然變寬）就停
WIDER = 1.2                 # 一列比目前最窄的寬這麼多倍 = 到肩膀了
PAD = 0.08                  # 裁好以後四周的透明邊（長邊的比例）
MIN_PX = 96                 # 頭在照片裡短邊小於這麼多像素 → 太小，不做
VIEW_IOU = 0.80             # 頭的輪廓對照片至少要這麼像，不然位置不能相信
BODY_IOU = 0.50
CUT = 0.05                  # 從新的頭的底部往上多少（× 頭高）切
SLAB = 0.12                 # 切口下面多厚的範圍要清掉舊頭髮的髮尾（× 頭高）
MAX_SLIDE = 0.6             # 脖子對脖子最多移動多少（× 頭高）；超過就是找錯東西
CRUMB = 2e-5                # 小於整件這個比例的碎屑丟掉
FACE_R = 0.38               # 留精修前那張臉的範圍（半徑 = 幾倍框寬）
BLEND_GAP = 0.02            # 精修前後的表面離這麼近才當成同一塊（× 頭的最長邊）
BLEND_LOSS = 0.03           # 混合以後掉下來的碎塊超過這個比例 → 不混合


class SwapError(Exception):
    """接不起來；訊息可以直接給使用者看。"""


# ───────────────────────── 照片 ─────────────────────────

def crop(rgba, box):
    """回傳 (頭的 RGBA, (x0, y0) 裁切的左上角在原圖的位置)。x0、y0 可以是負的（四周補了透明邊）。
    臉的框下緣再往下一點當脖子，上面的東西只留跟臉連在一起的那一塊（旁邊的燈、舉起來的手不連著就不會進來）。"""
    import cv2
    a = np.array(rgba.convert("RGBA"))
    H, W = a.shape[:2]
    x, y, w, h = [float(t) for t in box]
    x0, x1 = int(max(0, round(x - SIDE * w))), int(min(W, round(x + w + SIDE * w)))
    y0, y1 = int(max(0, round(y - UP * h))), int(min(H, round(y + h + NECK[1] * h)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise SwapError("臉的框在照片外面，再點一次臉的中間。")
    c = a[y0:y1, x0:x1].copy()
    solid = (c[..., 3] > 127).astype(np.uint8)
    r = max(1, int(round(0.03 * w)))                       # 細細黏在一起的（髮尾碰到肩上的東西）先分開
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(solid, k)
    n, lab = cv2.connectedComponents(core)
    fx, fy = x + w / 2 - x0, y + h / 2 - y0
    q = int(max(2, w / 4))
    near = lab[max(0, int(fy) - q):int(fy) + q, max(0, int(fx) - q):int(fx) + q]
    ids = np.bincount(near.ravel(), minlength=max(n, 1))
    ids[0] = 0
    if not ids.any():
        raise SwapError("框裡沒有東西，再點一次臉的中間。")
    grown = cv2.dilate((lab == int(ids.argmax())).astype(np.uint8), cv2.dilate(k, k)) & solid
    keep = grown.astype(bool)
    # 碰不到臉那一塊的細髮絲：跟留下來的連著就要
    n2, lab2 = cv2.connectedComponents((solid.astype(bool) & ~_far(core, lab, int(ids.argmax()), k)).astype(np.uint8))
    hit = np.unique(lab2[keep])
    keep |= np.isin(lab2, hit[hit > 0])
    c[..., 3] = np.where(keep, c[..., 3], 0)
    wide = keep.sum(1).astype(float)                       # 從下巴往下找肩膀
    a0, a1, narrow = int(y + 0.95 * h - y0), int(y + (1 + NECK[0]) * h - y0), np.inf
    for i in range(max(0, a0), len(wide)):
        if wide[i] and wide[i] < narrow:
            narrow = wide[i]
        if i > a1 and wide[i] > WIDER * narrow:
            c[i:, :, 3] = 0
            break
    ys, xs = np.nonzero(c[..., 3] > 0)
    c = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    x0, y0 = x0 + int(xs.min()), y0 + int(ys.min())
    if min(c.shape[:2]) < MIN_PX:
        raise SwapError("頭在照片裡只有 %d 像素，太小了，單獨重做也不會比較清楚。換一張解析度高一點、或臉比較大的照片。"
                        % min(c.shape[:2]))
    p = int(round(PAD * max(c.shape[:2])))
    from PIL import Image
    return Image.fromarray(np.pad(c, ((p, p), (p, p), (0, 0)))), (x0 - p, y0 - p)


def _far(core, lab, keep, k):
    """別的東西（不是臉那一塊）佔的地方。"""
    import cv2
    return cv2.dilate(((lab > 0) & (lab != keep)).astype(np.uint8), cv2.dilate(k, k)).astype(bool)


# ───────────────────────── 相機 ─────────────────────────

def camera(mesh, rgba, view=None, min_iou=BODY_IOU, what="模型"):
    """模型座標 → 照片座標。回傳 {"A": 3×3, "t": 3, "az", "el", "iou"}：q = p @ A.T + t；A 是旋轉 × 縮放（行列式是正的）。"""
    try:
        fr = score.photo_frame(rgba)
    except ValueError:
        raise SwapError("去背圖是空的。")
    full = np.asarray(mesh.vertices, dtype=np.float64)
    v, f = score._light(full, np.asarray(mesh.faces, dtype=np.int64), score.LIGHT_FACES)
    vs = score.view_search(fr["P"], v, f, view)
    if vs["tf"] is None or vs["iou"] < min_iou:
        raise SwapError("%s的輪廓跟照片對不起來（%.0f%%），沒辦法知道頭要放在哪裡。" % (what, 100 * vs["iou"]))
    n = fr["n"]
    ps, px, py = fr["tf"]
    k = min(1.0, 1024.0 / max(rgba.size)) * ps
    project, c, rad, R = render._camera(full, vs["az"], vs["el"], n, margin=VIEW_MARGIN)
    s, tx, ty = vs["tf"]
    u = n * (1 - 2 * VIEW_MARGIN) / 2.0 / rad * s / k               # 1 個模型單位 = 幾個照片像素
    o = project(c[None])[0]
    A = R * u
    t = np.array([(o[0] * s + tx - px) / k, -(o[1] * s + ty - py) / k, 0.0]) - A @ c
    return {"A": A, "t": t, "az": float(vs["az"]), "el": float(vs["el"]), "iou": float(vs["iou"]), "px": float(u)}


def to_photo(points, cam):
    return np.asarray(points, dtype=np.float64) @ cam["A"].T + cam["t"]


def to_model(points, cam):
    return (np.asarray(points, dtype=np.float64) - cam["t"]) @ np.linalg.inv(cam["A"]).T


# ───────────────────────── 實體運算 ─────────────────────────

def solid(vertices, faces, what="模型"):
    import manifold3d as m3
    import trimesh
    m = trimesh.Trimesh(vertices, faces, process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    q = m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))
    q.merge()
    s = m3.Manifold(q)
    if s.status() != m3.Error.NoError or s.volume() == 0:
        raise SwapError("%s不是封閉的，不能接。先按「自動修補」重新存一次，或換一件。" % what)
    if s.volume() < 0:
        raise SwapError("%s的面朝裡面，不能接。" % what)
    return s


def verts(s):
    return np.asarray(s.to_mesh().vert_properties, dtype=np.float64)[:, :3]


def _box(lo, hi):
    import manifold3d as m3
    return m3.Manifold.cube([float(t) for t in np.asarray(hi) - lo]).translate([float(t) for t in lo])


def _section(v, f, y):
    """高度 y 的截面：[(中心 xz, 最小 xz, 最大 xz, 面積)]，只要外圈。"""
    import trimesh
    sec = trimesh.Trimesh(v, f, process=False).section(plane_origin=[0, float(y), 0], plane_normal=[0, 1, 0])
    out = []
    for q in ([] if sec is None else sec.discrete):
        p = q[:, [0, 2]]
        ar = abs(np.dot(p[:-1, 0], p[1:, 1]) - np.dot(p[1:, 0], p[:-1, 1])) / 2.0
        out.append(((p.min(0) + p.max(0)) / 2.0, p.min(0), p.max(0), float(ar)))
    return out


def _depth(v, f, lo, n):
    """照片上 lo（左下角）開始的 n×n 像素，每個像素最前面的深度（沒有 = -inf）。第 0 列 = 最上面。"""
    sv = np.asarray(v, dtype=np.float64) - [lo[0], 0, 0]
    sv[:, 1] = lo[1] + n - sv[:, 1]
    return render._raster(sv, f, int(n), with_depth=True)[1]


# ───────────────────────── 對位 ─────────────────────────

def place(bv, bf, hv, hf, log=print):
    """bv、hv：照片座標的頂點（頭的 z 還是任意的）。回傳頭要往前移多少 z。
    先讓臉的深度跟舊的臉差不多，再把脖子的截面對到身體的脖子。"""
    lo = np.floor(hv.min(0)[:2])
    n = int(np.ceil(np.ptp(hv, axis=0)[:2].max())) + 1
    a, b = _depth(hv, hf, lo, n), _depth(bv, bf, lo, n)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 0.4 * np.isfinite(a).sum():
        raise SwapError("新的頭跟身體上原本的頭沒有疊在一起，對不到位置。")
    dz = float(np.median(b[ok] - a[ok]))
    hlo, hh = hv[:, 1].min(), np.ptp(hv[:, 1])
    moves = []
    for f in (0.02, 0.05, 0.08):
        y = hlo + f * hh
        hs = [s for s in _section(hv + [0, 0, dz], hf, y) if s[3] > 2e-3 * hh * hh]
        bs = [s for s in _section(bv, bf, y) if s[3] > 2e-3 * hh * hh]
        if not hs or not bs:
            continue
        nk = max(hs, key=lambda s: s[3])
        bk = min(bs, key=lambda s: abs(s[0][0] - nk[0][0]) + 0.5 * abs(s[0][1] - nk[0][1]))
        # 身體的截面可能包含肩膀、領子：只有大小跟脖子差不多的時候中心才有意義
        ratio = (bk[2] - bk[1])[1] / max(1e-6, (nk[2] - nk[1])[1])
        moves.append((abs(np.log(max(ratio, 1e-3))), float(bk[0][1] - nk[0][1]), ratio))
    if moves:
        _w, mv, ratio = min(moves)
        if 0.4 < ratio < 2.5 and abs(mv) < MAX_SLIDE * hh:
            log("頭單獨重做：臉的深度移 %.0f px，脖子再移 %.0f px（粗細比 %.2f）" % (dz, mv, ratio))
            return dz + mv
    log("頭單獨重做：找不到對得上的脖子，只照臉的深度放（%.0f px）" % dz)
    return dz


# ───────────────────────── 接合 ─────────────────────────

def join(body, head, face, log=print):
    """body、head：manifold3d 實體（照片座標）。face：舊的臉上的一點。回傳 (實體, 資訊)。"""
    import manifold3d as m3
    from scipy.spatial import cKDTree
    add = m3.OpType.Add
    head = max(head.decompose(), key=lambda s: s.volume())
    hv = verts(head)
    lo, hi = hv.min(0), hv.max(0)
    s = hi - lo
    e = s * np.array([0.22, 0.22, 0.5])
    blo, bhi = lo - e, hi + e
    blo[1] = cut = lo[1] + CUT * s[1]
    inside, rest = body.split(_box(blo, bhi))
    parts = inside.decompose()
    if not parts:
        raise SwapError("身體上找不到原本的頭。")
    dist = [cKDTree(verts(p)).query(face)[0] for p in parts]
    k = int(np.argmin(dist))
    if dist[k] > 0.35 * s[1]:
        raise SwapError("身體上找不到原本的頭。")
    old = parts[k]
    ov = verts(old)
    foot = ov[ov[:, 1] < cut + 1e-3 * s[1]]
    if not len(foot):
        raise SwapError("原本的頭沒有跟身體連在一起，切不下來。")
    if old.volume() > 6 * head.volume():
        raise SwapError("切下來的那一塊比頭大太多（大概連到旁邊的東西了），不敢切。")
    keep = [p for i, p in enumerate(parts) if i != k]
    # 舊頭髮垂到切口下面的髮尾：切口下一層薄片裡、脖子外面、碰不到薄片底部的，刪掉
    nh = hv[hv[:, 1] < lo[1] + 0.06 * s[1]]
    nc = (nh.min(0) + nh.max(0)) / 2.0
    nr = float(np.percentile(np.linalg.norm((nh - nc)[:, [0, 2]], axis=1), 95)) * 0.6
    slo, shi = blo.copy(), bhi.copy()
    shi[1], slo[1] = cut, cut - SLAB * s[1]
    cyl = m3.Manifold.cylinder(float(shi[1] - slo[1]) * 1.02, nr, nr, 64).rotate([-90, 0, 0]).translate(
        [float(nc[0]), float(slo[1] - 0.01 * (shi[1] - slo[1])), float(nc[2])])
    zone, rest = rest.split(_box(slo, shi) - cyl)
    tree, eps, back, gone = cKDTree(foot), 1e-3 * s[1], [], 0
    for p in zone.decompose():
        pv = verts(p)
        top = pv[pv[:, 1] > cut - eps]
        if pv[:, 1].min() <= slo[1] + eps or not len(top) or tree.query(top)[0].min() > 0.01 * s[1]:
            back.append(p)
        else:
            gone += 1
    out = m3.Manifold.batch_boolean([rest, head] + back + keep, add)
    ps = sorted(out.decompose(), key=lambda p: -p.volume())
    total = sum(p.volume() for p in ps)
    ps = [p for p in ps if p.volume() > CRUMB * total]
    # 新的頭一定要跟身體是同一塊
    tip = hv[hv[:, 1].argmax()]
    on = [i for i, p in enumerate(ps) if cKDTree(verts(p)).query(tip)[0] < 1e-2 * s[1]]
    if not on or ps[on[0]].volume() < 1.5 * head.volume():
        raise SwapError("新的頭沒有碰到身體，接不起來（脖子對不到）。")
    out = m3.Manifold.batch_boolean(ps, add)
    info = {"pieces": len(ps), "tips": gone, "old_ratio": round(old.volume() / head.volume(), 2),
            "neck_px": round(nr / 0.6, 1)}
    log("頭單獨重做：接好了 %s" % info)
    return out, info


def _outline(loc, y, nc, W, n, lim):
    """高度 y 的截面，每個角度最外面的半徑（單位 W；只看離脖子中心 lim·W 以內的）。角度 0 = 正後方。沒有 = NaN。"""
    import trimesh
    seg = trimesh.intersections.mesh_plane(loc, [0, 1, 0], [0, float(y), 0])
    R = np.full(n, np.nan)
    if not len(seg):
        return R
    seg = seg[:, :, [0, 2]] - nc[[0, 2]]
    p = (seg[:, None, 0] + (seg[:, 1] - seg[:, 0])[:, None] * np.linspace(0, 1, 6)[None, :, None]).reshape(-1, 2)
    r = np.hypot(p[:, 0], p[:, 1])
    i = (np.mod(np.arctan2(p[:, 0], -p[:, 1]), 2 * np.pi) / (2 * np.pi) * n).astype(int) % n
    o = np.zeros(n)
    ok = r < lim * W
    np.maximum.at(o, i[ok], r[ok])
    R[o > 0] = o[o > 0]
    return R / W


def band(joined, hv, log=print):
    """切口在後頸和兩側留下的一圈平台 → 一條平順的斜坡（低次曲線，前面漸漸消失）。脖子看不清楚（長頭髮蓋住）就不做。"""
    import manifold3d as m3
    import trimesh
    lo, s = hv.min(0), np.ptp(hv, axis=0)
    nh = hv[hv[:, 1] < lo[1] + 0.06 * s[1]]
    nc, W = (nh.min(0) + nh.max(0)) / 2.0, float(np.ptp(nh[:, 0]))
    g = joined.to_mesh()
    v, f = np.asarray(g.vert_properties, dtype=np.float64)[:, :3], np.asarray(g.tri_verts)
    k = (np.abs(v - nc) < [1.3 * W, 0.3 * s[1], 1.3 * W]).all(1)
    loc = trimesh.Trimesh(v, f[k[f].any(1)], process=False)
    n = 180
    th = np.arange(n) * 2 * np.pi / n
    a = np.minimum(th, 2 * np.pi - th)
    back = a < np.radians(125)
    F = np.c_[np.ones(n), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]

    def fit(y0, y1, lim, m=5):
        R = np.stack([_outline(loc, lo[1] + y * s[1], nc, W, n, lim) for y in np.linspace(y0, y1, m)])
        A, b = np.tile(F, (m, 1)), R.ravel()
        ok = np.isfinite(b) & np.tile(back, m)
        if ok.sum() < 0.6 * m * back.sum():
            return None
        w = np.ones(ok.sum())
        for _ in range(40):                                # 貼在凹凸的外側
            c = np.linalg.lstsq(A[ok] * w[:, None], b[ok] * w, rcond=None)[0]
            w = np.where(b[ok] - A[ok] @ c > 0, 3.0, 1.0)
        return F @ c
    R1, R0 = fit(CUT - 0.014, CUT - 0.004, 1.05), fit(CUT + 0.010, CUT + 0.030, 0.85)
    if R1 is None or R0 is None or np.median((R1 - R0)[back]) < 0.04:
        return joined
    R0 = np.minimum(R0, 0.50)
    R1 = np.clip(R1 - 0.05, R0 + 0.04, 0.98)
    fr = np.clip((np.radians(112) - a) / np.radians(50), 0, 1)
    fr = fr * fr * (3 - 2 * fr)
    Y, rings = np.linspace(CUT - 0.03, CUT + 0.12, 70), []
    for y in Y:                                            # 上端收進脖子裡面，前面整個在裡面：只看得到後面那條斜坡
        t = np.clip((y - CUT + 0.004) / 0.085, 0, 1)
        R = R0 - 0.03 + (R1 - R0 + 0.03) * (1 - t) ** 2.2 - np.clip(CUT - 0.004 - y, 0, 1) * 9 - t ** 3 * 0.05
        R = np.maximum(0.05 + (R - 0.05) * fr, 0.03)
        rings.append(np.c_[nc[0] + W * R * np.sin(th), np.full(n, lo[1] + y * s[1]), nc[2] - W * R * np.cos(th)])
    m = len(Y)
    V = np.vstack(rings + [[[nc[0], lo[1] + Y[0] * s[1], nc[2]], [nc[0], lo[1] + Y[-1] * s[1], nc[2]]]])
    i = np.arange(n)
    j = (i + 1) % n
    T = [q for r in range(m - 1) for q in (np.c_[r * n + i, r * n + j, (r + 1) * n + j],
                                           np.c_[r * n + i, (r + 1) * n + j, (r + 1) * n + i])]
    T = np.vstack(T + [np.c_[np.full(n, m * n), j, i], np.c_[np.full(n, m * n + 1), (m - 1) * n + i, (m - 1) * n + j]])
    try:
        b = solid(V, T, "斜坡")
    except SwapError:
        b = solid(V, T[:, ::-1], "斜坡")
    big = CRUMB * joined.volume()
    ps = [p for p in (joined + b).decompose() if p.volume() > big]          # 夾在中間的小空洞（體積是負的）也填掉
    if len(ps) > sum(p.volume() > big for p in joined.decompose()):
        return joined
    out = m3.Manifold.batch_boolean(ps, m3.OpType.Add)
    log("頭單獨重做：後頸補了斜坡（平台寬 %.0f px）" % (np.median((R1 - R0)[back]) * W))
    return out


# ───────────────────────── 頭髮用精修過的、臉用精修前的 ─────────────────────────

def align(moving, fixed, n=40000):
    """精修模型的輸出會整體縮放、偏一點（實測幾 %）→ 對回原本的位置。回傳 4×4。"""
    import trimesh
    from scipy.spatial import cKDTree
    a = trimesh.sample.sample_surface(fixed, 5 * n, seed=0)[0]
    p = np.asarray(trimesh.sample.sample_surface(moving, n, seed=1)[0])
    tree, T = cKDTree(a), np.eye(4)
    for _ in range(60):
        d, i = tree.query(p, workers=-1)
        k = d < np.quantile(d, 0.85)
        M = trimesh.registration.procrustes(p[k], a[i[k]], reflection=False, scale=True)[0]
        p = trimesh.transform_points(p, M)
        T = M @ T
        if np.abs(M - np.eye(4)).max() < 1e-6:
            break
    return T


def blend(raw, refined, cam, box, log=print):
    """raw、refined：trimesh（refined 已經 align 過）。cam：raw 的相機（camera 的結果）。box：臉的框，在裁出來那張圖的像素。
    臉的範圍用 raw，其他用 refined；兩個表面幾乎重疊，接縫附近先把 refined 平滑地推到 raw 上。回傳 trimesh；混合不了 → SwapError。"""
    import manifold3d as m3
    import scipy.sparse as sp
    import trimesh
    from scipy.spatial import cKDTree
    x, y, w, h = [float(t) for t in box]
    cx, cy, r = x + w / 2, -(y + h / 2), FACE_R * w
    q = to_photo(raw.vertices, cam)
    near = q[np.hypot(q[:, 0] - cx, q[:, 1] - cy) < 0.15 * r]
    if not len(near):
        raise SwapError("臉的位置對不到。")
    z0, z1 = near[:, 2].max() - 0.42 * w, near[:, 2].max() + 0.6 * w
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    ring = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    hull = trimesh.convex.convex_hull(to_model(np.r_[np.c_[ring, np.full(96, z0)], np.c_[ring, np.full(96, z1)]], cam))
    face = solid(hull.vertices, hull.faces, "臉")
    R = trimesh.Trimesh(refined.vertices, refined.faces, process=True)
    v = np.asarray(R.vertices, dtype=np.float64)
    q = to_photo(v, cam)
    rad = np.abs(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - r)
    gap = np.where((q[:, 2] > z0 - 2) & (q[:, 2] < z1), rad, np.inf)
    wg = np.clip(1 - (gap - 0.01 * w) / (0.07 * w), 0, 1)
    wg = wg * wg * (3 - 2 * wg)
    idx = np.nonzero(wg > 0)[0]
    if not len(idx):
        raise SwapError("臉的位置對不到。")
    pts, fi = trimesh.sample.sample_surface(raw, 1000000, seed=0)
    d, i = cKDTree(pts).query(v[idx], workers=-1)
    nrm = np.asarray(raw.face_normals)[np.asarray(fi)[i]]
    along = ((np.asarray(pts)[i] - v[idx]) * nrm).sum(1)
    good = (d < BLEND_GAP * float(max(raw.extents))) & ((nrm * np.asarray(R.vertex_normals)[idx]).sum(1) > 0.3)
    E, N = R.edges_unique, len(v)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)).tocsr()
    deg = np.maximum(1, np.asarray(A.sum(1)))
    dl = np.zeros((N, 4))
    dl[idx[good]] = np.c_[nrm * along[:, None], np.ones(len(idx))][good]
    for _ in range(14):                                    # 整塊一起慢慢移，不會把面扯破
        dl = 0.5 * dl + 0.5 * (A @ dl) / deg
    v = v + dl[:, :3] / np.maximum(dl[:, 3:], 0.15) * np.clip(dl[:, 3:] * 1.5, 0, 1) * wg[:, None]
    out = (solid(raw.vertices, raw.faces, "頭") ^ face) + (solid(v, R.faces, "精修過的頭") - face)
    ps = sorted(out.decompose(), key=lambda p: -p.volume())
    lost = 1 - ps[0].volume() / sum(p.volume() for p in ps)
    if lost > BLEND_LOSS:
        raise SwapError("精修前後的頭差太多，混不起來。")
    g = ps[0].to_mesh()
    log("頭單獨重做：頭髮用精修過的、臉用原本的（貼上 %d／%d 點，掉 %.2f%%）" % (good.sum(), len(idx), 100 * lost))
    return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)


# ───────────────────────── 全部 ─────────────────────────

def swap(body, cb, head, ch, off, face_px, log=print):
    """body、head：trimesh；cb、ch：各自的相機（camera 的結果）；off：crop 的左上角；face_px：臉的中心在整張照片上的位置。
    回傳 (接好的 trimesh（身體模型的座標）, 資訊)。資訊的 face = 新的臉上的一點（身體模型的座標）。"""
    import trimesh
    bv = to_photo(body.vertices, cb)
    hv = to_photo(head.vertices, ch) + [off[0], -off[1], 0.0]
    bf, hf = np.asarray(body.faces), np.asarray(head.faces)
    fx, fy = float(face_px[0]), -float(face_px[1])
    hv[:, 2] += place(bv, bf, hv, hf, log)
    r = max(2, int(0.03 * np.ptp(hv[:, 1])))

    def front(v, f):
        z = _depth(v, f, (fx - r, fy - r), 2 * r).max()
        return np.array([fx, fy, z]) if np.isfinite(z) else None
    face = front(bv, bf)
    if face is None:
        raise SwapError("照片上臉的位置，模型上沒有東西。")
    out, info = join(solid(bv, bf, "身體"), solid(hv, hf, "頭"), face, log)
    try:
        out = band(out, hv, log)
    except Exception as e:   # noqa: BLE001 — 斜坡只是好看，做不出來就算了
        log("頭單獨重做：後頸的斜坡沒做（%r）" % e)
    g = out.to_mesh()
    m = trimesh.Trimesh(to_model(np.asarray(g.vert_properties)[:, :3], cb), np.asarray(g.tri_verts), process=False)
    if not m.is_watertight:
        raise SwapError("接起來以後不是封閉的，這個不能用。")
    new = front(hv, hf)
    info.update(face=[float(t) for t in to_model((face if new is None else new)[None], cb)[0]],
                scale=round(ch["px"] / cb["px"], 4))
    return m, info


def old_head(body, cb, crop_rgba, off):
    """--fake 用：把身體上原本的頭切下來、放大，當成「單獨生成的頭」。回傳 trimesh。"""
    import trimesh
    bv = to_photo(body.vertices, cb)
    a = np.asarray(crop_rgba)[..., 3] > 127
    ys, xs = np.nonzero(a)
    lo = np.array([off[0] + xs.min(), -(off[1] + ys.max() + 1.0), bv[:, 2].min() - 1])
    hi = np.array([off[0] + xs.max() + 1.0, -(off[1] + ys.min()) + 1.0, bv[:, 2].max() + 1])
    ps = (solid(bv, np.asarray(body.faces), "身體") ^ _box(lo, hi)).decompose()
    if not ps:
        raise SwapError("身體上找不到原本的頭。")
    g = max(ps, key=lambda q: q.volume()).to_mesh()
    v = np.asarray(g.vert_properties, dtype=np.float64)[:, :3]
    c = (v.min(0) + v.max(0)) / 2.0
    # 照片的座標已經是相機正對著的方向：直接當成頭的模型座標（仰角跟評分找到的可能差一點，不影響測試）
    return trimesh.Trimesh((v - c) * (2.0 / float(np.ptp(v, axis=0).max())), np.asarray(g.tri_verts), process=False)
