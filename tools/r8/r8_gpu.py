#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-8 GPU check: 「頭單獨重做」 through the page's own submit functions and job queue (the page itself must not be
running: one card). Loads app.py exactly as its self-test does.

  python r8_gpu.py body NAME PHOTO [--seed 45]            photo → 精細 body (gallery entry), NAME-cut.png
  python r8_gpu.py draw NAME "PROMPT"                      text → NAME.png (then use `body`)
  python r8_gpu.py head NAME --box x,y,w,h [--tries 4]     the job: heads → joined entry
  python r8_gpu.py pick NAME INDEX [--fine]                「改用這個頭」 (--fine = 頭髮精修)

State is in /workspace/r8/state.json (NAME → gallery ids, seconds, memory). Never put your own photos in the repository.
Several steps in one load: separate them with `+` (… body a a.png + head a --box 1,2,3,4).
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
DIR = os.environ.get("R8_DIR", "/workspace/r8")
STATE = os.path.join(DIR, "state.json")


def load():
    try:
        with open(STATE, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save(st):
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(st, fh, ensure_ascii=False, indent=1, default=str)


def one(app, argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draw", "body", "head", "pick"])
    ap.add_argument("name")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--box")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--fine", action="store_true")
    a = ap.parse_args(argv)
    st = load()
    me = st.setdefault(a.name, {})
    t0 = time.time()
    if a.cmd == "draw":
        keep, app.build_prompt = app.build_prompt, lambda text, *_a, **_k: text     # the page asks for one matte colour
        try:
            out = app.t2i_generate(a.arg, "", 1, a.seed, False, False, None, progress=lambda *x, **k: None)
        finally:
            app.build_prompt = keep
        shutil.copy(out[1]["files"][0], os.path.join(DIR, a.name + ".png"))
        res = {}
    elif a.cmd == "body":
        cut, _ck, pinfo = app.prep_single(a.arg, False, 0, True)
        d, meta = app.new_entry("single", "hunyuan21")
        meta.update(title=a.name, prep=pinfo)
        cut = app.store_input(a.arg, d, cut) or cut
        p = app.auto_params("hunyuan21", "fine", 400000, a.seed)
        p.pop("auto", None)
        app.generate_one("hunyuan21", d, meta, cut, p, app.print_opts(150, True, 0), None)
        shutil.copy(os.path.join(d, "cutout.png"), os.path.join(DIR, a.name + "-cut.png"))
        me["body"] = meta["id"]
        res = {"id": meta["id"], "score": (meta.get("score") or {}).get("total")}
    else:
        if a.cmd == "head":
            app.submit_head(me["body"], 150, [float(t) for t in a.box.split(",")], a.tries, None)
        else:
            app.submit_hpick(me["head"], int(a.arg), a.fine, 150, None)
        j = app.JOBS.wait(app.JOBS.list()[0]["id"], 3600)
        res = {"status": j["status"], "error": j.get("error"), "entries": j.get("entries")}
        if j["status"] == "done" and j.get("entries"):
            gid = j["entries"][0]
            meta = app._detail(gid)[1]
            run = app.head_run(meta["head"]["run"])
            res.update(head=meta["head"], cands=run["cands"], metrics=meta.get("metrics"),
                       watertight=meta["result"].get("watertight"), score=(meta.get("score") or {}).get("total"))
            me["head" if a.cmd == "head" else "pick%s%s" % (a.arg, "f" if a.fine else "")] = gid
    res["secs"] = round(time.time() - t0, 1)
    me.setdefault("log", []).append({"cmd": argv, "res": res})
    save(st)
    print("STEP", " ".join(argv)[:60], json.dumps(res, ensure_ascii=False, default=str), flush=True)


def main():
    os.makedirs(DIR, exist_ok=True)
    fake = "--fake" in sys.argv
    steps, cur = [], []
    for t in [x for x in sys.argv[1:] if x != "--fake"] + ["+"]:
        if t == "+":
            steps += [cur] if cur else []
            cur = []
        else:
            cur.append(t)
    if not steps:
        raise SystemExit(__doc__)

    def run(app, _level, _only=None):
        app.setup_jobs()
        bad = 0
        for s in steps:
            try:
                one(app, s)
            except BaseException as e:   # noqa: BLE001 - go on with the next step
                traceback.print_exc()
                print("STEP", " ".join(s)[:60], "ERROR", repr(e)[:300], flush=True)
                bad += 1
        print("DONE", bad, "failed", flush=True)
        return int(bool(bad))

    m = types.ModuleType("selftest")                       # app.py --selftest imports this module and calls run()
    m.run = run
    sys.modules["selftest"] = m
    for p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.join(_HERE, "..", "..", "pod")):
        if p and os.path.exists(os.path.join(p, "headswap.py")):
            pod = os.path.abspath(p)
            break
    sys.path.insert(0, pod)
    sys.argv = [os.path.join(pod, "app.py"), "--selftest", "gen"] + (["--fake"] if fake else [])
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
