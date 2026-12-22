"""The head as an object of its own: cut-out head -> coarse mesh, several models and seeds (app.py's own code)."""
import sys, os, shutil, time, json, traceback
sys.path.insert(0, "/workspace/r7")
import r7_setup as S
JOBS = [j.split(":") for j in sys.argv[2].split(",")]      # model:seed:upscale
IMG, TAG = sys.argv[1], sys.argv[3]
src = open(S.__file__, encoding="utf-8").read()
i = src.index("        for name, prompt, style in PROMPTS:"); j = src.index('        print("DONE"', i)
src = src[:i] + '''        import __main__ as _m
        for model, seed, up in JOBS:
            def one():
                cut, _ck, pinfo = app.prep_single(IMG, False, 0, up == "1")
                d, meta = app.new_entry("single", model); meta.update(title=TAG, prep=pinfo)
                cut = app.store_input(IMG, d, cut) or cut
                p = app.auto_params(model, "fine", 400000, int(seed)); p.pop("auto", None)
                app.generate_one(model, d, meta, cut, p, app.print_opts(150, True, 0), None)
                n = "%s-%s-%s-%s" % (TAG, model, seed, up)
                shutil.copy(os.path.join(d, meta["files"]["glb"]), at(n + ".glb")); shutil.copy(os.path.join(d, "cutout.png"), at(TAG + "-cut-%s.png" % up))
                sc = meta.get("score") or {}
                return {"n": n, "score": sc.get("total"), "view": sc.get("view")}
            step("head " + model + seed, one)
''' + src[j:]
sys.argv = ["r7_setup.py"]
exec(compile(src, S.__file__, "exec"), {"__name__": "__main__", "__file__": S.__file__, "JOBS": JOBS, "IMG": IMG, "TAG": TAG})
