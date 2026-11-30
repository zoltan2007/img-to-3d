# -*- coding: utf-8 -*-
"""這台是 RunPod 還是一般 Linux 主機：唯一的判斷點（shell 那邊是 envlib.sh 的 img3d_platform，規則一樣）。

  detect()             → {"kind": "runpod" | "generic", "pod_id", "public_ip", "ssh_port", "can_stop", "why"}
  base_url(info, port) → 網頁網址
  ram_limit_gb()       → 這個程式真正能用的記憶體上限（容器的上限，不是整台主機）
  ram_free_gb()        → 還能再用多少（上限 − 已經用掉的，不算可以回收的檔案快取）

RunPod = 找得到 RUNPOD_POD_ID：環境變數 → /proc/1/environ（容器 1 號程序）→ /etc/rp_environment（只讀、不執行）。
IMG3D_PLATFORM=runpod／generic 可以強制指定（測試、或判斷錯的時候）。
不叫 platform.py：那會蓋掉 Python 內建的 platform 模組。只用標準函式庫。
"""
import os
import socket

RP_FILE = "/etc/rp_environment"
PROC1 = "/proc/1/environ"


def _proc1_env(path=PROC1):
    """SSH 進來啟動的程式沒有 RunPod 的環境變數；容器的 1 號程序有（root 讀得到）。"""
    try:
        with open(path, "rb") as fh:
            raw = fh.read().split(b"\0")
    except OSError:
        return {}
    out = {}
    for item in raw:
        if b"=" in item:
            k, v = item.split(b"=", 1)
            out[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return out


def _rp_file_env(path=RP_FILE):
    """/etc/rp_environment：一行一個 export KEY="VALUE"。只解析，不執行。"""
    out = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line.startswith("export ") or "=" not in line:
                    continue
                k, v = line[len("export "):].split("=", 1)
                if len(v) >= 2 and v[0] == v[-1] == '"':
                    v = v[1:-1]
                out[k.strip()] = v
    except OSError:
        pass
    return out


def _lookup(name, sources):
    for src in sources:
        v = src.get(name)
        if v:
            return v
    return None


def detect(env=None, proc1=PROC1, rp_file=RP_FILE):
    """回傳這台的平台資訊。env 預設 os.environ；proc1／rp_file 給測試換掉。"""
    env = dict(os.environ if env is None else env)
    sources = [env, _proc1_env(proc1), _rp_file_env(rp_file)]
    pod_id = _lookup("RUNPOD_POD_ID", sources)
    forced = (env.get("IMG3D_PLATFORM") or "").strip().lower()
    if forced in ("runpod", "generic"):
        kind, why = forced, "IMG3D_PLATFORM=%s" % forced
    elif pod_id:
        kind, why = "runpod", "有 RUNPOD_POD_ID"
    else:
        kind, why = "generic", "沒有 RUNPOD_POD_ID"
    info = {"kind": kind, "pod_id": pod_id if kind == "runpod" else None,
            "public_ip": _lookup("RUNPOD_PUBLIC_IP", sources), "ssh_port": _lookup("RUNPOD_TCP_PORT_22", sources),
            "why": why}
    # 能不能自動停機（真的能不能用要看金鑰，idle_guard.RunpodStopper.available() 再判斷）
    info["can_stop"] = bool(env.get("IMG3D_STOP_CMD")) or (kind == "runpod" and bool(pod_id))
    return info


def lan_ip():
    """第一個不是 127.x 的 IPv4（UDP connect 不會真的送封包）。找不到回傳 ""。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        return "" if ip.startswith("127.") else ip
    except OSError:
        return ""
    finally:
        s.close()


def base_url(info, port, host=None, env=None):
    """runpod：https://<pod>-<port>.proxy.runpod.net（不知道 Pod 編號 → ""）。
    generic：IMG3D_PUBLIC_URL；沒有的話，只聽本機（127.0.0.1）→ http://127.0.0.1:<port>，
    否則 http://<區網 IP>:<port>。"""
    env = os.environ if env is None else env
    if info.get("kind") == "runpod":
        return "https://%s-%d.proxy.runpod.net" % (info["pod_id"], port) if info.get("pod_id") else ""
    pub = (env.get("IMG3D_PUBLIC_URL") or "").strip().rstrip("/")
    if pub:
        return pub
    if host in (None, "", "127.0.0.1", "localhost"):
        return "http://127.0.0.1:%d" % port
    ip = lan_ip()
    return "http://%s:%d" % (ip, port) if ip else ""


def default_host(info, env=None):
    """網頁要聽哪個位址：RunPod 0.0.0.0（平台的代理會接進來）；一般主機只聽本機，要給區網用就設 IMG3D_HOST。"""
    env = os.environ if env is None else env
    if env.get("IMG3D_HOST"):
        return env["IMG3D_HOST"]
    return "0.0.0.0" if info.get("kind") == "runpod" else "127.0.0.1"


if __name__ == "__main__":
    import json
    print(json.dumps(detect(), ensure_ascii=False))


# ───────────────────────── 記憶體（容器的上限，不是整台主機） ─────────────────────────
# RunPod 便宜的機器（2026-11-30 實機：RTX 3090 社群機）/proc/meminfo 說 131 GB，那是整台主機；
# 這個容器的上限（cgroup）其實只有 31 GB，超過就被系統直接砍掉（結束代碼 -9，沒有任何錯誤訊息）。

CGROUP = "/sys/fs/cgroup"


def _read_int(path):
    try:
        with open(path) as fh:
            t = fh.read().strip()
    except OSError:
        return None
    return int(t) if t.isdigit() else None


def _meminfo(path="/proc/meminfo"):
    out = {}
    try:
        with open(path) as fh:
            for line in fh:
                k, _, v = line.partition(":")
                v = v.split()
                if v and v[0].isdigit():
                    out[k] = int(v[0]) * 1024
    except OSError:
        pass
    return out


def ram_limit_gb(cgroup=CGROUP, meminfo="/proc/meminfo", env=None):
    """能用的記憶體上限（GB）：主機總量、cgroup 上限（v2 memory.max／v1 memory.limit_in_bytes）、
    RUNPOD_MEM_GB 三個裡最小的。都讀不到回傳 None。"""
    env = os.environ if env is None else env
    cands = []
    total = _meminfo(meminfo).get("MemTotal")
    if total:
        cands.append(total / 2**30)
    for name in ("memory.max", "memory/memory.limit_in_bytes"):
        v = _read_int(os.path.join(cgroup, name))
        if v and v < 2**60:                      # v1 沒設上限是一個天文數字；v2 是 "max"（不是數字）
            cands.append(v / 2**30)
    try:
        rp = float(env.get("RUNPOD_MEM_GB") or 0)
    except ValueError:
        rp = 0
    if rp > 0:
        cands.append(rp)
    return min(cands) if cands else None


def ram_free_gb(cgroup=CGROUP, meminfo="/proc/meminfo", env=None):
    """還能再用多少（GB）。有 cgroup 上限：上限 − (目前用量 − 可以回收的檔案快取)；沒有：MemAvailable。"""
    limit = ram_limit_gb(cgroup, meminfo, env)
    mi = _meminfo(meminfo)
    avail = mi.get("MemAvailable")
    used = _read_int(os.path.join(cgroup, "memory.current"))
    stat = os.path.join(cgroup, "memory.stat")
    if used is None:
        used = _read_int(os.path.join(cgroup, "memory/memory.usage_in_bytes"))
        stat = os.path.join(cgroup, "memory/memory.stat")
    if limit is None or used is None:
        return avail / 2**30 if avail else None
    st = {}
    try:
        with open(stat) as fh:
            for line in fh:
                k, _, v = line.partition(" ")
                if v.strip().isdigit():
                    st[k] = int(v)
    except OSError:
        pass
    if "total_inactive_file" in st:                # cgroup v1：total_* 才含子群組
        cache = st.get("total_inactive_file", 0) + st.get("total_active_file", 0)
    else:
        cache = st.get("inactive_file", 0) + st.get("active_file", 0)
    free = limit - max(0, used - cache) / 2**30
    if avail:
        free = min(free, avail / 2**30)
    return max(0.0, free)
