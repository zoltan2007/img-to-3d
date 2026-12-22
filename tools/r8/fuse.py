"""Front half of one head + back half of another, blended as distance fields. fuse.py FRONT BACK OUT cutz band"""
import sys, time, itertools; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage import measure
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
G = int(sys.argv[7]) if len(sys.argv) > 7 else 300
def fill(a):
    v, f, g0, p, dim = a; xs = g0[0] + (np.arange(dim[0]) + .5) * p + 1e-7; ys = g0[1] + (np.arange(dim[1]) + .5) * p + 1e-7; cnt = np.zeros((dim[0], dim[1], dim[2] + 1), np.int16); T = v[f]
    i0, i1 = np.searchsorted(xs, T[:, :, 0].min(1)), np.searchsorted(xs, T[:, :, 0].max(1)); k0, k1 = np.searchsorted(ys, T[:, :, 1].min(1)), np.searchsorted(ys, T[:, :, 1].max(1)); ok = np.nonzero((i1 > i0) & (k1 > k0))[0]
    for j in ok:
        t = T[j]; X, Y = np.meshgrid(xs[i0[j]:i1[j]], ys[k0[j]:k1[j]], indexing="ij"); e1, e2 = t[1] - t[0], t[2] - t[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-14: continue
        dx, dy = X - t[0, 0], Y - t[0, 1]; U = (dx * e2[1] - dy * e2[0]) / det; V = (e1[0] * dy - e1[1] * dx) / det; q = (U >= 0) & (V >= 0) & (U + V < 1)
        if q.any(): z = t[0, 2] + U[q] * e1[2] + V[q] * e2[2]; kz = np.clip(np.ceil((z - g0[2]) / p - .5).astype(int), 0, dim[2]); I, K = np.nonzero(q); np.add.at(cnt, (I + i0[j], K + k0[j], kz), 1)
    occ = (np.cumsum(cnt, axis=2)[:, :, :-1] % 2).astype(bool); occ = nd.binary_fill_holes(occ)
    return (nd.distance_transform_edt(occ) - nd.distance_transform_edt(~occ)).astype(np.float32)
if __name__ == "__main__":
    t0 = time.time(); ld = lambda p: trimesh.load(p, force="mesh", process=False); F, B = ld(sys.argv[1]), ld(sys.argv[2]); cutz, band = float(sys.argv[4]), float(sys.argv[5])
    a = trimesh.sample.sample_surface(F, 150000, seed=0)[0]; b = trimesh.sample.sample_surface(B, 25000, seed=1)[0]; tr = cKDTree(a); best = None
    s0 = np.ptp(F.vertices[:, 1]) / np.ptp(B.vertices[:, 1])
    for az in (-30, -15, 0, 15, 30):
        M = trimesh.transformations.rotation_matrix(np.radians(az), [0, 1, 0]) @ np.diag([s0, s0, s0, 1]); p = trimesh.transform_points(b, M); d = F.bounds.mean(0) - (p.min(0) + p.max(0)) / 2; T = trimesh.transformations.translation_matrix(d) @ M; p = p + d
        for _ in range(40): dd, i = tr.query(p, workers=-1); k = dd < np.quantile(dd, .7); m = trimesh.registration.procrustes(p[k], a[i[k]], reflection=False, scale=True)[0]; p = trimesh.transform_points(p, m); T = m @ T
        q = np.mean(np.minimum(tr.query(p)[0], .1)); print("start az", az, "gap %.4f" % q, "scale %.3f" % np.cbrt(np.linalg.det(T[:3, :3])))
        if best is None or q < best[0]: best = (q, T)
    B.apply_transform(best[1]); r = best[1][:3, :3] / np.cbrt(np.linalg.det(best[1][:3, :3])); print("rotation", np.degrees(trimesh.transformations.euler_from_matrix(np.vstack([np.c_[r, [0] * 3], [0, 0, 0, 1]]))).round(1)); B.export(sys.argv[3].replace(".glb", "-B.glb"))
    lo = np.minimum(F.bounds[0], B.bounds[0]) - .04; hi = np.maximum(F.bounds[1], B.bounds[1]) + .04; p = (hi - lo).max() / G; dim = np.ceil((hi - lo) / p).astype(int)
    with ProcessPoolExecutor(2) as ex: DF, DB = ex.map(fill, [(np.asarray(m.vertices, float), np.asarray(m.faces), lo, p, dim) for m in (F, B)])
    z = lo[2] + (np.arange(dim[2]) + .5) * p; w = np.clip((z - (cutz - band / 2)) / band, 0, 1); w = w * w * (3 - 2 * w)
    y = lo[1] + (np.arange(dim[1]) + .5) * p; yn = np.clip((y - (F.bounds[0][1] + .22)) / .12, 0, 1); W = 1 - (1 - w)[None, None, :] * yn[None, :, None]       # the neck and collar stay from the front head
    c = 14; D = W * np.clip(DF, -c, c) + (1 - W) * np.clip(DB, -c, c); D = nd.gaussian_filter(D, float(sys.argv[6]) if len(sys.argv) > 6 else 1.4); vv, ff, _, _ = measure.marching_cubes(np.pad(D, 1, constant_values=-c), 0); vv = (vv - 1 + .5) * p + lo; o = trimesh.Trimesh(vv, ff[:, ::-1]); 
    if o.volume < 0: o.invert()
    ps = o.split(only_watertight=False); o = max(ps, key=lambda x: len(x.faces)); o.export(sys.argv[3]); print("pieces", len(ps), len(o.faces), "watertight", o.is_watertight, "voxel %.4f" % p, round(time.time() - t0), "s")
