# -*- coding: utf-8 -*-
"""PowerShell 的粗略檢查（這裡沒有 pwsh）：字串、註解、here-string、括號配對、BOM＋CRLF、保留變數名稱、
只差大小寫的變數名稱（PowerShell 變數不分大小寫）。真的解析要在 Windows 跑 tools/check-ps.ps1。

  python img-to-3d/tests/pscheck.py img-to-3d/start.ps1 img-to-3d/fetch.ps1
check(path, ascii_ok=False)：ascii_ok=True 時純 ASCII 的檔案不用 BOM（tools/check-ps.ps1）。
"""
import re
import sys

RESERVED = {"host", "input", "args", "error", "home", "pid", "pwd", "true", "false", "null", "this", "_",
            "psitem", "matches", "lastexitcode", "env", "psscriptroot", "psboundparameters",
            "erroractionpreference", "outputencoding", "myinvocation"}


def check(path, ascii_ok=False):
    with open(path, "rb") as fh:
        raw = fh.read()
    errs = []
    if not raw.startswith(b"\xef\xbb\xbf") and not (ascii_ok and all(b < 128 for b in raw)):
        errs.append("no UTF-8 BOM")
    body = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    if b"\n" in body.replace(b"\r\n", b""):
        errs.append("bare LF line endings")
    s = body.decode("utf-8").replace("\r\n", "\n")
    stack = []
    i, n, line = 0, len(s), 1
    pairs = {"(": ")", "{": "}", "[": "]"}

    def push(c):
        stack.append((c, line))

    def pop(c):
        if not stack or pairs[stack[-1][0]] != c:
            errs.append("line %d: unexpected %r (stack %s)" % (line, c, stack[-3:]))
        else:
            stack.pop()

    def dq(i):
        # double-quoted string starting after the quote; handles `x, "" and $( ... ) nesting
        nonlocal line
        depth = 0
        while i < n:
            c = s[i]
            if c == "\n":
                line += 1
            if c == "`":
                i += 2
                continue
            if depth == 0 and c == '"':
                if i + 1 < n and s[i + 1] == '"':
                    i += 2
                    continue
                return i + 1
            if c == "$" and i + 1 < n and s[i + 1] == "(":
                depth += 1
                i += 2
                continue
            if depth and c == "(":
                depth += 1
            elif depth and c == ")":
                depth -= 1
            elif depth and c == "'":
                j = s.index("'", i + 1)
                i = j + 1
                continue
            elif depth and c == '"':
                i = dq(i + 1)
                continue
            i += 1
        errs.append("unterminated double-quoted string")
        return n

    while i < n:
        c = s[i]
        if c == "\n":
            line += 1
            i += 1
        elif s.startswith("<#", i):
            j = s.find("#>", i)
            line += s[i:j].count("\n")
            i = j + 2
        elif c == "#":
            j = s.find("\n", i)
            i = n if j < 0 else j
        elif s.startswith("@'\n", i) or s.startswith('@"\n', i):
            q = s[i + 1]
            j = s.find("\n" + q + "@", i + 2)
            if j < 0:
                errs.append("line %d: unterminated here-string" % line)
                break
            line += s[i:j + 3].count("\n")
            i = j + 3
        elif c == "'":
            j = i + 1
            while True:
                k = s.find("'", j)
                if k < 0:
                    errs.append("line %d: unterminated single-quoted string" % line)
                    k = n
                    break
                if k + 1 < n and s[k + 1] == "'":
                    j = k + 2
                    continue
                break
            line += s[i:k].count("\n")
            i = k + 1
        elif c == '"':
            i = dq(i + 1)
        elif c == "`":
            i += 2
        elif c in "({[":
            push(c)
            i += 1
        elif c in ")}]":
            pop(c)
            i += 1
        else:
            i += 1
    if stack:
        errs.append("unclosed brackets: %s" % stack)
    # variables
    params = set()
    m = re.search(r"\bparam\s*\((.*?)\n\)", s, re.S)
    if m:
        params = {v.lower() for v in re.findall(r"\$(\w+)\s*(?:=|,|\n|$)", m.group(1))}
    allvars = {}
    for v in re.findall(r"\$(\w+)", s):
        allvars.setdefault(v.lower(), set()).add(v)
    for v, spellings in allvars.items():
        if v in ("host", "input"):
            errs.append("uses reserved $%s" % v)
        if len(spellings) > 1 and v not in RESERVED:
            errs.append("same variable spelled differently: %s" % sorted(spellings))
    for p in params:
        if p in RESERVED:
            errs.append("param collides with automatic variable $%s" % p)
    return errs, sorted(params)


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        e, params = check(p)
        print("%s: %s  params=%s" % (p, "OK" if not e else "; ".join(e), ",".join(params)))
        bad += bool(e)
    sys.exit(1 if bad else 0)
