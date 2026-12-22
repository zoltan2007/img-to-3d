"""what the photo shows on the head: eyes (iris, lashes), brows, mouth, clips, cross -> masks at 4x the crop's pixels"""
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as nd
K = 4; im = Image.open("out7/figh-in.png").convert("RGBA"); W, H = im.size
a = np.array(im.resize((W * K, H * K), Image.LANCZOS)); rgb = a[..., :3]; al = a[..., 3] > 128
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); h, s, v = [hsv[..., i].astype(int) for i in range(3)]
yy, xx = np.mgrid[:H * K, :W * K] / K
box = lambda x0, y0, x1, y1: (xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)
eyes = box(104, 140, 148, 170) | box(172, 153, 204, 184); red = ((h < 10) | (h > 168)) & (s > 95) & (v > 60)
iris = red & eyes; dark = (v < 95) & al
lash = dark & eyes; clips = dark & box(80, 82, 142, 150) & ~box(104, 146, 150, 172)
cross = (s < 60) & (v > 150) & box(124, 28, 156, 72); mouth = red & 1 & box(144, 192, 170, 210); mouth = ((h < 12) | (h > 165)) & (s > 60) & box(146, 194, 170, 208)
def clean(m, r, n): 
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)); m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    l, c = nd.label(m); z = nd.sum(m, l, range(1, c + 1)); return np.isin(l, [i + 1 for i in np.argsort(-np.asarray(z))[:n] if z[i] > 60])
M = {"iris": clean(iris, 9, 2), "lash": clean(lash & ~iris, 5, 4), "clips": clean(clips, 5, 4), "cross": clean(cross, 7, 1), "mouth": clean(mouth, 7, 1)}
np.savez_compressed("out7/masks.npz", **M); o = rgb.copy(); 
for (n, m), c in zip(M.items(), ((255, 255, 0), (0, 255, 0), (255, 0, 255), (255, 80, 0), (0, 255, 255))): o[m] = (.35 * o[m] + .65 * np.array(c)).astype(np.uint8); print(n, m.sum() / K / K)
Image.fromarray(np.hstack([rgb, o])).save("out7/masks.png")
