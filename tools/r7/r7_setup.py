#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-7 inputs, made with the page's own code (GPU; the page must be idle): four text-to-image pictures, the cut-outs,
and the coarse 精細 meshes of the figures. Runs app.py exactly as its self-test does, so nothing is served and no
message is sent.

  python r7_setup.py [--fig /workspace/in/fig.png] [--fig-seed 45] [--dir /workspace/r7] [--fake]

--fig is your own figure photo (never put it in the repository); without it only FIG2 is used. Writes into --dir:
  fig2.png fig3.png cam.png obj2.png        the pictures (seed 42)
  fig-cut.png fig2-cut.png ...              cut-outs
  fig-coarse.glb fig2-coarse.glb            coarse meshes (Hunyuan3D-2.1, fine, 400 k faces)
  fig-view.json fig2-view.json              direction of the photo (for `r7.py locate --view`)
  setup.json                                gallery ids, seconds, scores
"""
import argparse
import json
import os
import runpy
import shutil
import sys
import time
import traceback
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = (       # original characters, clearly adult, fully clothed: these pictures may become public examples
    ("fig2", "一個原創的動漫風格成年女性旅行者公仔，短髮、戴貝雷帽、穿長大衣、長褲和靴子、站姿、全身、圓形素色底座，產品照", "公仔／玩具"),
    ("fig3", "一個原創的 Q 版兩頭身成年男性廚師公仔，留小鬍子、戴廚師帽、穿廚師外套和長褲、站姿，產品照", "公仔／玩具"),
    ("cam", "一台復古底片相機，方正的金屬機身，銳利的邊角，鏡頭和旋鈕，單一物體，產品照", "公仔／玩具"),
    ("obj2", "一個復古的桌上型收音機，單一物體，產品照", "公仔／玩具"),
)


def pod_dir():
    for p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.join(_HERE, "..", "..", "pod")):
        if p and os.path.exists(os.path.join(p, "facepick.py")):
            return os.path.abspath(p)
    raise SystemExit("pod folder with facepick.py not found (IMG3D_POD_DIR)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig", default="/workspace/in/fig.png")
    ap.add_argument("--fig-seed", type=int, default=45)
    ap.add_argument("--dir", default="/workspace/r7")
    ap.add_argument("--fake", action="store_true", help="no models (only checks that this script runs)")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    pod, res, failed = pod_dir(), {}, []

    def at(name):
        return os.path.join(a.dir, name)

    def step(name, fn):
        t = time.time()
        try:
            res[name] = dict(fn() or {}, secs=round(time.time() - t))
        except Exception as e:   # noqa: BLE001 - go on with the rest
            traceback.print_exc()
            res[name] = {"error": repr(e)[:300]}
            failed.append(name)
        with open(at("setup.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
        print("STEP", name, json.dumps(res[name], ensure_ascii=False, default=str), flush=True)

    def run(app, _level, _only=None):
        def picture(name, prompt, style):
            out = app.t2i_generate(prompt, style, 1, 42, False, False, None, progress=lambda *x, **k: None)
            shutil.copy(out[1]["files"][0], at(name + ".png"))

        def cutout(name, img):
            app.prep_single(img, False, 0, True)[0].save(at(name + "-cut.png"))

        def coarse(name, img, seed):
            cut, _ck, pinfo = app.prep_single(img, False, 0, True)
            d, meta = app.new_entry("single", "hunyuan21")
            meta.update(title=name.upper(), prep=pinfo)
            cut = app.store_input(img, d, cut) or cut
            p = app.auto_params("hunyuan21", "fine", 400000, seed)
            p.pop("auto", None)
            app.generate_one("hunyuan21", d, meta, cut, p, app.print_opts(150, True, 0), None)
            shutil.copy(os.path.join(d, "cutout.png"), at(name + "-cut.png"))
            shutil.copy(os.path.join(d, meta["files"]["glb"]), at(name + "-coarse.glb"))
            sc = meta.get("score") or {}
            with open(at(name + "-view.json"), "w", encoding="utf-8") as fh:
                json.dump(sc.get("view") or {}, fh)
            return {"id": meta["id"], "score": sc.get("total"), "view": sc.get("view")}
        for name, prompt, style in PROMPTS:
            step("t2i " + name, lambda: picture(name, prompt, style))
        for name in ("fig3", "cam", "obj2"):
            if os.path.exists(at(name + ".png")):
                step("cut " + name, lambda: cutout(name, at(name + ".png")))
        if os.path.exists(a.fig):
            step("fig", lambda: coarse("fig", a.fig, a.fig_seed))
        else:
            print("no figure photo at %s: FIG is skipped" % a.fig, flush=True)
        if os.path.exists(at("fig2.png")):
            step("fig2", lambda: coarse("fig2", at("fig2.png"), 45))
        print("DONE", "failed: %s" % ", ".join(failed) if failed else "all steps ok", flush=True)
        return 1 if failed else 0

    m = types.ModuleType("selftest")                       # app.py --selftest imports this module and calls run()
    m.run = run
    sys.modules["selftest"] = m
    sys.path.insert(0, pod)
    a.fig, a.dir = os.path.abspath(a.fig), os.path.abspath(a.dir)
    sys.argv = [os.path.join(pod, "app.py"), "--selftest", "gen"] + (["--fake"] if a.fake else [])
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
