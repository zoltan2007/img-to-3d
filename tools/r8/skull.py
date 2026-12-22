"""Back of the head: give the hair under the hat the curve of a skull (before the hat goes on). skull.py IN OUT amount"""
import sys; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh
from scipy.spatial import cKDTree
src, out, SK = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = trimesh.load(src, force="mesh", process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=True); v = np.asarray(m.vertices, float)
st = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
H = np.ptp(v[:, 1]); y = (v[:, 1] - v[:, 1].min()) / H; neck = (y < .16); ax = np.array([(v[neck, 0].min() + v[neck, 0].max()) / 2, 0, (v[neck, 2].min() + v[neck, 2].max()) / 2])
r = v - ax; r[:, 1] = 0; rn = r / np.maximum(1e-6, np.linalg.norm(r, axis=1))[:, None]
prof = st(y, .06, .32) * (1 - .8 * st(y, .30, .50))
g = prof * st(-rn[:, 2], -.15, .85) * st(-r[:, 2], -.05, .25)
w = v + rn * np.array([.6, 0, 1.0]) * (SK * g)[:, None]
o = trimesh.Trimesh(w, m.faces, process=False); o.export(out); print("skull", o.is_watertight, "max %.0f %% of head height" % (100 * SK * g.max() / H))
