#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-9 picture bench: many different pictures through the page's own code, one row per result (GPU; the page must be
off). Finds what the tool is bad at, and shows after a change whether it got better or worse on ALL of them.

  python bench.py draw  LIST.json            [{"name": …, "prompt": …, "seed": 7}, …] → IN/NAME.png (plain prompt, colour)
  python bench.py run   TAG [--models hunyuan21,triposg] [--only a,b] [--seed 45] [--preset fine]
  python bench.py sheet TAG [--only a,b]     (CPU) one strip per picture: photo | front | 3/4 | side | back, per model

IN  = $R9_DIR/in (put your own pictures there; do not commit them), results in $R9_DIR/TAG/NAME-MODEL.{glb,json}.
A result that exists is skipped, so an interrupted run can be started again.
"""
import argparse
import glob
import json
import os
import runpy
import shutil
import sys
import time
import traceback
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get("R9_DIR", "/workspace/r9")
IN = os.path.join(DIR, "in")
VIEWS = ((0, 8), (40, 15), (90, 5), (180, 10))


def pod_dir():
    for p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.join(_HERE, "..", "..", "pod")):
        if p and os.path.exists(os.path.join(p, "headswap.py")):
            return os.path.abspath(p)
    raise SystemExit("pod folder not found (IMG3D_POD_DIR)")


def pictures(only):
    xs = sorted(glob.glob(os.path.join(IN, "*.png")) + glob.glob(os.path.join(IN, "*.jpg")))
    xs = [(os.path.splitext(os.path.basename(p))[0], p) for p in xs]
    return [x for x in xs if not only or x[0] in only]


def draw(app, a):
    keep, app.build_prompt = app.build_prompt, lambda text, *_a, **_k: text       # the page asks for one matte colour
    try:
        for it in json.load(open(a.tag, encoding="utf-8")):
            dst = os.path.join(IN, it["name"] + ".png")
            if os.path.exists(dst):
                continue
            t = time.time()
            out = app.t2i_generate(it["prompt"], "", 1, int(it.get("seed", 7)), False, False, None,
                                   progress=lambda *x, **k: None)
            shutil.copy(out[1]["files"][0], dst)
            print("STEP draw", it["name"], round(time.time() - t), "s", flush=True)
    finally:
        app.build_prompt = keep


def bench(app, a):
    od = os.path.join(DIR, a.tag)
    os.makedirs(od, exist_ok=True)
    for model in a.models.split(","):                      # model by model: every change of model costs a load
        for name, path in pictures(a.only):
            base = os.path.join(od, "%s-%s" % (name, model))
            if os.path.exists(base + ".json"):
                continue
            t = time.time()
            try:
                cut, ck, pinfo = app.prep_single(path, False, 0, True)
                d, meta = app.new_entry("single", model)
                meta.update(title=name, prep=pinfo)
                cut = app.store_input(path, d, cut) or cut
                p = app.auto_params(model, a.preset, 400000, a.seed)
                p.pop("auto", None)
                app.generate_one(model, d, meta, cut, p, app.print_opts(100, True, 0), None)
                shutil.copy(os.path.join(d, meta["files"]["glb"]), base + ".glb")
                shutil.copy(os.path.join(d, "cutout.png"), os.path.join(od, name + "-cut.png"))
                row = {"id": meta["id"], "score": meta.get("score"), "result": meta.get("result"),
                       "repair": meta.get("repair"), "metrics": meta.get("metrics"), "prep": pinfo}
            except Exception as e:   # noqa: BLE001 - go on with the rest
                traceback.print_exc()
                row = {"error": repr(e)[:300]}
            row["secs"] = round(time.time() - t, 1)
            with open(base + ".json", "w", encoding="utf-8") as fh:
                json.dump(row, fh, ensure_ascii=False, default=str)
            sc = row.get("score") or {}
            print("STEP", name, model, row["secs"], "s", row.get("error") or sc.get("total"), flush=True)


def auto(app, a):
    """The page's own path with 「自動」: picks the model, tries the other one when the outline is off."""
    od = os.path.join(DIR, a.tag)
    os.makedirs(od, exist_ok=True)
    for name, path in pictures(a.only):
        t = time.time()
        out = None
        for out in app.generate_single(path, "auto", 400000, 100, 50, 5.0, 512, "1024_cascade", True, a.seed, False,
                                       a.preset, 1, True, 0, False, 0, False, 0, progress=lambda *x, **k: None):
            pass
        d = app.store.entry_dir(app.OUT_DIR, out[10])
        m = app.store.read_meta(d)
        shutil.copy(os.path.join(d, m["files"]["glb"]), os.path.join(od, "%s-%s.glb" % (name, m["model"])))
        shutil.copy(os.path.join(d, "meta.json"), os.path.join(od, "%s-%s.json" % (name, m["model"])))
        shutil.copy(os.path.join(d, "cutout.png"), os.path.join(od, name + "-cut.png"))
        print("STEP auto", name, m["model"], round(time.time() - t, 1), "s", (m.get("score") or {}).get("sil"),
              json.dumps({"polish": m.get("polish"), "face": m.get("face_seen"), "close": (m.get("prep") or {}).get("close"),
                          "stages": (m.get("metrics") or {}).get("stages_s")}, ensure_ascii=False), flush=True)
        print(out[2], flush=True)


def sheet(a):
    from PIL import Image, ImageDraw
    sys.path.insert(0, pod_dir())
    import render
    import trimesh
    od, Z = os.path.join(DIR, a.tag), 420
    for name, _p in pictures(a.only):
        rows = sorted(glob.glob(os.path.join(od, name + "-*.glb")))
        rows = [r for r in rows if "-" not in os.path.basename(r)[len(name) + 1:-4]]
        dst = os.path.join(od, name + ".jpg")
        if not rows or (os.path.exists(dst) and os.path.getmtime(dst) > max(map(os.path.getmtime, rows))):
            continue
        o = Image.new("RGB", (Z * (1 + len(VIEWS)), Z * len(rows)), (235, 236, 240))
        dr = ImageDraw.Draw(o)
        for j, r in enumerate(rows):
            m = trimesh.load(r, force="mesh", process=False)
            meta = json.load(open(r[:-4] + ".json", encoding="utf-8"))
            az0 = ((meta.get("score") or {}).get("view") or {}).get("az") or 0
            cut = Image.open(os.path.join(od, name + "-cut.png")).convert("RGBA")
            cut = cut.crop(cut.getbbox())
            cut.thumbnail((Z - 10, Z - 10))
            o.paste(cut, ((Z - cut.width) // 2, j * Z + (Z - cut.height) // 2), cut)
            for i, (az, el) in enumerate(VIEWS):
                o.paste(render.render_view(m, az=az0 + az, el=el, size=Z, ss=2), ((i + 1) * Z, j * Z))
            dr.text((6, j * Z + 4), "%s  %s" % (os.path.basename(r)[:-4], (meta.get("score") or {}).get("total")), fill=(0, 0, 0))
        o.save(dst, quality=90)
        print("SHEET", dst, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["draw", "run", "auto", "sheet"])
    ap.add_argument("tag")
    ap.add_argument("--models", default="hunyuan21,triposg")
    ap.add_argument("--only", type=lambda s: s.split(","), default=None)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--preset", default="fine")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    os.makedirs(IN, exist_ok=True)
    if a.cmd == "sheet":
        return sheet(a)
    if a.cmd == "draw":
        a.tag = os.path.abspath(a.tag)

    def run(app, _level, _only=None):
        try:
            {"draw": draw, "auto": auto}.get(a.cmd, bench)(app, a)
        except BaseException:   # noqa: BLE001
            traceback.print_exc()
            print("DONE failed", flush=True)
            return 1
        print("DONE ok", flush=True)
        return 0

    m = types.ModuleType("selftest")                       # app.py --selftest imports this module and calls run()
    m.run = run
    sys.modules["selftest"] = m
    pod = pod_dir()
    sys.path.insert(0, pod)
    sys.argv = [os.path.join(pod, "app.py"), "--selftest", "gen"] + (["--fake"] if a.fake else [])
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
