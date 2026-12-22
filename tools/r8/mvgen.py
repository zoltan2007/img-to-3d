"""Photo (front) + AI-drawn left/back/right -> Hunyuan3D-2mv, a few combinations."""
import sys
sys.path.insert(0, "/workspace/r7")
import r7_setup as S
src = open(S.__file__, encoding="utf-8").read()
i = src.index("        for name, prompt, style in PROMPTS:"); j = src.index('        print("DONE"', i)
src = src[:i] + '''        import numpy as _np, torch
        from PIL import Image as _I
        V = {"front": _I.open("/workspace/r7/figh-cut-1.png").convert("RGBA")}
        for tag, f in (("left", "left-1"), ("back", "back-2"), ("right", "right-2")):
            cut, _c, _p = app.prep_single("/workspace/r7/flux-%s.jpg" % f, True, 0, False); V[tag] = cut; cut.save("/workspace/r7/mv-cut-%s.png" % tag)
        with app.ARB.use("hy2mv", lambda *a, **k: None) as pipe:
            for name, use in (("all", ("front", "left", "back", "right")), ("fb", ("front", "back")), ("fbr", ("front", "back", "right"))):
                for seed in (45, 46):
                    def one():
                        m = pipe(image={k: V[k] for k in use}, num_inference_steps=50, guidance_scale=5.0, octree_resolution=384, num_chunks=20000, generator=torch.manual_seed(seed), output_type="trimesh")[0]
                        m.export(at("mv-%s-%d.glb" % (name, seed))); return {"faces": len(m.faces)}
                    step("mv %s %d" % (name, seed), one)
''' + src[j:]
sys.argv = ["r7_setup.py"]
exec(compile(src, S.__file__, "exec"), {"__name__": "__main__", "__file__": S.__file__})
