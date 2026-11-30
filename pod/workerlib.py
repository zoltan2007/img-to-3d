# -*- coding: utf-8 -*-
"""背景工作程序（worker）共用：JSON lines 通訊協定。

app.py 用 subprocess 開 worker（另一套 Python 環境），一行一個 JSON：
  要求  {"id": 1, "cmd": "load" | "run" | "ping" | "shutdown", ...參數}
  進度  {"id": 1, "progress": 0.4, "desc": "..."}
  結果  {"id": 1, "ok": true, ...}  或  {"id": 1, "ok": false, "error": "...", "oom": false}

模型檔案、圖片都用「檔案路徑」傳，管線上只有小小的 JSON。

這個檔案一被 import 就把真正的 stdout 藏起來：之後任何套件（含 C 擴充）往 fd 1 印東西，
都會跑到 stderr（也就是 worker 紀錄檔），不會弄壞通訊。所以 worker 一定要「第一個」import 它。
只用標準函式庫，假模式在任何 Python 都能跑。
"""
import json
import os
import sys
import time
import traceback

_proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")   # 真正的 stdout，只給通訊用
os.dup2(2, 1)                                                       # 其他寫到 fd 1 的東西改去 stderr
sys.stdout = sys.stderr


def send(obj):
    _proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _proto.flush()


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, file=sys.stderr, flush=True)


def is_oom(exc):
    name = type(exc).__name__
    return name == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def check_alpha(im):
    """worker 只收主程式去背好的 RGBA。回傳錯誤訊息（中文），沒問題回傳 None。"""
    if im.mode != "RGBA":
        return "圖片沒有透明背景（主程式應該先去背）"
    lo, hi = im.getchannel("A").getextrema()
    if lo == 255:
        return "圖片的透明通道全是不透明（去背沒成功）"
    if hi <= 204:
        return "去背後主體太淡或太小，換一張主體清楚的圖片"
    return None


def serve(handlers, name):
    """主迴圈。handlers = {"load": fn(req, progress), "run": fn(req, progress)}，回傳 dict。"""
    log("%s worker 啟動，pid %d，Python %s" % (name, os.getpid(), sys.version.split()[0]))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            log("看不懂的指令：", line[:200])
            continue
        rid = req.get("id")
        cmd = req.get("cmd")
        if cmd == "ping":
            send({"id": rid, "ok": True, "pong": True})
            continue
        if cmd == "shutdown":
            send({"id": rid, "ok": True})
            log("收到 shutdown，結束")
            return

        def progress(p, desc="", _rid=rid):
            send({"id": _rid, "progress": float(p), "desc": desc})

        fn = handlers.get(cmd)
        if fn is None:
            send({"id": rid, "ok": False, "error": "不認得的指令 %r" % cmd, "oom": False})
            continue
        t0 = time.time()
        try:
            out = fn(req, progress) or {}
            out.update({"id": rid, "ok": True})
            send(out)
            log("%s 完成，%.1f 秒" % (cmd, time.time() - t0))
        except Exception as e:   # noqa: BLE001 — 任何錯誤都要回報給主程式，不能讓 worker 默默死掉
            oom = is_oom(e)
            log("%s 失敗：" % cmd, repr(e))
            traceback.print_exc(file=sys.stderr)
            if oom:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:   # noqa: BLE001
                    pass
            send({"id": rid, "ok": False, "error": str(e) or type(e).__name__, "oom": oom})
    log("stdin 關閉，結束")
