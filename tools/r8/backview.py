"""AI-drawn back/side views of the head (shown to the user first). FLUX.2-klein-4B, Apache-2.0"""
import torch, time, sys
from PIL import Image
from diffusers import Flux2KleinPipeline
t = time.time(); p = Flux2KleinPipeline.from_pretrained("/workspace/weights/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda"); print("loaded", round(time.time() - t), flush=True)
i = Image.open("/workspace/r7/figh-cut-1.png").convert("RGBA"); s = 1024; k = s * .85 / max(i.size); i = i.resize((int(i.width * k), int(i.height * k)), 3); bg = Image.new("RGB", (s, s), "white"); bg.paste(i, ((s - i.width) // 2, (s - i.height) // 2), i); bg.save("/workspace/r7/flux-in.png")
base = "The same collectible figure head, same blue bob hair, same dark blue ribbed beret, same collar, same lighting, plain white background. "
Q = {"back": base + "Camera rotated 180 degrees: seen from directly behind, the back of the head, no face visible, the back of the beret and the hair at the nape.",
     "left": base + "Camera rotated 90 degrees: exact side profile, the face looks to the left edge of the picture.",
     "right": base + "Camera rotated 90 degrees: exact side profile, the face looks to the right edge of the picture."}
for name, q in Q.items():
    for seed in (1, 2):
        t = time.time(); o = p(image=bg, prompt=q, height=s, width=s, guidance_scale=1.0, num_inference_steps=4, generator=torch.Generator("cuda").manual_seed(seed)).images[0]; o.save(f"/workspace/r7/flux-{name}-{seed}.jpg", quality=92); print(name, seed, round(time.time() - t, 1), flush=True)
print("FLUX DONE", torch.cuda.max_memory_allocated() // 2**20, "MB")
