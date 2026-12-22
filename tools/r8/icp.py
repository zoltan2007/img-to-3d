"""Best similarity transform refined -> source; how much of the feature shift is global?"""
import sys, numpy as np, trimesh
from scipy.spatial import cKDTree
S = trimesh.load(sys.argv[1], force="mesh", process=False); R = trimesh.load(sys.argv[2], force="mesh", process=False)
a = trimesh.sample.sample_surface(S, 200000, seed=0)[0]; b = trimesh.sample.sample_surface(R, 40000, seed=1)[0]; tr = cKDTree(a); T = np.eye(4); p = b.copy()
d0 = tr.query(p)[0]
for _ in range(60):
    d, i = tr.query(p); k = d < np.quantile(d, .85); M = trimesh.registration.procrustes(p[k], a[i[k]], reflection=False, scale=True)[0]; p = trimesh.transform_points(p, M); T = M @ T
d1 = tr.query(p)[0]; s = np.cbrt(np.linalg.det(T[:3, :3])); r = T[:3, :3] / s; ang = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
print("median gap %.4f -> %.4f  scale %.4f  rotation %.2f deg  shift" % (np.median(d0), np.median(d1), s, ang), T[:3, 3].round(4), "axis", trimesh.transformations.rotation_from_matrix(np.vstack([np.c_[r, [0, 0, 0]], [0, 0, 0, 1]]))[1].round(2)); np.save(sys.argv[3], T)
