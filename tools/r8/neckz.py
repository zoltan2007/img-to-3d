"""Depth is not visible in the photo: slide the head along the viewing direction until its neck sits on the body's neck."""
import sys; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render
b, h, out = sys.argv[1:4]; ld = lambda p: trimesh.load(p, force="mesh", process=False); B, H = ld(b), ld(h); R = render._rot(0, 10)
bv, hv = B.vertices @ R.T, H.vertices @ R.T; lo, hi = hv.min(0), hv.max(0); s = hi - lo
def sec(m, v, y, near):
    c = trimesh.Trimesh(v, m.faces, process=False).section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0]); best = None
    for q in c.discrete:
        ar = abs(np.dot(q[:-1, 0], q[1:, 2]) - np.dot(q[1:, 0], q[:-1, 2])) / 2; d = abs(q[:, 0].mean() - near[0]) + .5 * abs(q[:, 2].mean() - near[2])
        if ar > 5e-4 and (best is None or d < best[0]): best = (d, q.min(0), q.max(0), ar)
    return best
n = hv[hv[:, 1] < lo[1] + .06 * s[1]]; near = (n.min(0) + n.max(0)) / 2
for f in (.02, .05, .08): a, c = sec(H, hv, lo[1] + f * s[1], near), sec(B, bv, lo[1] + f * s[1], near); print(f, "head x %s z %s" % (np.r_[a[1][0], a[2][0]].round(3), np.r_[a[1][2], a[2][2]].round(3)), "| body x %s z %s" % (np.r_[c[1][0], c[2][0]].round(3), np.r_[c[1][2], c[2][2]].round(3)))
f = .05; a, c = sec(H, hv, lo[1] + f * s[1], near), sec(B, bv, lo[1] + f * s[1], near); dz = ((c[1] + c[2]) / 2 - (a[1] + a[2]) / 2)[2]
print("slide", round(float(dz), 4), "= %.0f %% of head height" % (100 * dz / s[1])); hv[:, 2] += dz; H.vertices = hv @ R; H.export(out)
