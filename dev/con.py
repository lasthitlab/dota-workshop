#!/usr/bin/env python3
"""con.py: a running Dota 2 client's console over VConsole2, for the addon's dev loop.

Start the client with the addon and its VConsole server, e.g. Steam launch options
    -vconsole -vconport 29000 -lhl_dev_sdk 1 +dota_launch_custom_game lasthit_mid dota
(-lhl_dev_sdk 1 loads dev_debug.lua, the DebugSDK that eval / assert / dump use). A daemon keeps ONE connection to
$LHL_VCON (default 127.0.0.1:29000) and logs every PRNT line to RUN/vcon.log (on connect the game replays its
buffered output); the CLI talks to it over RUN/con.sock (started on first use). RUN = $LHL_DEV_RUN, default
dev/run/. Packet header: type, u16 version, u32 length, u16 handle (CON_RAW=1: raw stream to RUN/vcon.raw).

  con.py cmd "<console command>" [--wait REGEX] [--timeout S]   send; print output (until REGEX matches, else ~0.7 s)
  con.py wait REGEX [--timeout S]           block until a NEW line matches (dota_wait_for)
  con.py tail [-n N] [--grep RX] [--follow]
  con.py eval "<lua>" | -  (stdin)          via the DebugSDK (lhl_eval): prints the JSON result
  con.py assert "<lua expr>"                exit 0 on PASS, 1 on FAIL/error
  con.py dump [state|heroes|units|lobby]
  con.py shot                               grab the game window -> RUN/shots/shot_HHMMSS.png; prints the path
  con.py errors [--mark]                    Lua / script errors since the last mark (--mark: set the mark now)
  con.py status | daemon | stop-daemon
Exit codes: 0 ok, 1 command failed / wait timed out, 2 no connection to the game.
"""
import argparse, glob, json, os, re, socket, struct, subprocess, sys, threading, time, uuid

DEV = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.realpath(os.environ.get("LHL_DEV_RUN") or os.path.join(DEV, "run"))
os.makedirs(RUN, exist_ok=True)
_host, _port = (os.environ.get("LHL_VCON") or "127.0.0.1:29000").rsplit(":", 1)
VCON = (_host, int(_port))
CSOCK, LOG = (os.path.join(RUN, n) for n in ("con.sock", "vcon.log"))
VCON_VERSION = 212  # the VConsole2 packet version field
ERR_RX = re.compile(r"script error|stack traceback|\.lua:\d+:|attempt to (call|index|perform|compare|concatenate)|"
                    r"Error running|Script Runtime Error|SCRIPT ERROR|\bLua error|Uncaught|(Syntax|Type|Reference|Range)Error")  # Lua + Panorama JS


# ----------------------------------------------------------------------------------------------------------- daemon
class Daemon:
    def __init__(self):
        self.lines, self.lock, self.sock, self.connected_at = [], threading.Condition(), None, None
        self.log = open(LOG, "a", buffering=1)

    def game_loop(self):
        while True:
            try:
                s = socket.create_connection(VCON, timeout=5)
                # (an immediate EOF, e.g. while the game is starting: retry)
                buf, first = b"", True
                s.settimeout(None)
                while True:
                    d = s.recv(1 << 16)
                    if not d:
                        break
                    if first:
                        self.sock, self.connected_at, first = s, time.time(), False
                        self._add([f"-- [con] connected {time.strftime('%H:%M:%S')}"])
                    if os.environ.get("CON_RAW"):
                        open(os.path.join(RUN, "vcon.raw"), "ab").write(d)
                    buf += d
                    while len(buf) >= 12:
                        # header: type, u16 version, u32 length incl. the 12-byte header, u16 handle
                        # (dota2tools/vconsole.py's ">IHH" coincides only below 64 KB: the cvar dump is ~420 KB)
                        _, length, _ = struct.unpack(">HIH", buf[4:12])
                        if length < 12 or len(buf) < length:
                            break
                        kind, body, buf = buf[:4], buf[12:length], buf[length:]
                        if kind == b"PRNT" and len(body) > 28:
                            txt = body[28:].split(b"\0")[0].decode("utf-8", "replace")
                            self._add(txt.splitlines() or [""])
                if not first:
                    self._add([f"-- [con] disconnected {time.strftime('%H:%M:%S')}"])
            except OSError:
                pass
            self.sock = None
            time.sleep(2)

    def _add(self, new):
        with self.lock:
            self.lines.extend(new)
            for ln in new:
                self.log.write(ln + "\n")
            self.lock.notify_all()

    def send(self, cmd):
        if self.sock is None:
            raise OSError("not connected")
        body = cmd.encode() + b"\0"
        self.sock.sendall(b"CMND" + struct.pack(">HIH", VCON_VERSION, 12 + len(body), 0) + body)

    def wait(self, rx, since, timeout):
        rx, end, i = re.compile(rx), time.time() + timeout, since
        with self.lock:
            while True:
                for j in range(i, len(self.lines)):
                    if rx.search(self.lines[j]):
                        return j
                i = len(self.lines)
                left = end - time.time()
                if left <= 0:
                    return None
                self.lock.wait(left)

    def handle(self, req):
        op = req.get("op")
        with self.lock:
            mark = len(self.lines)
        if op == "status":
            return {"connected": self.sock is not None, "lines": mark, "since": self.connected_at}
        if op == "lines":
            since = req.get("since", 0)
            if since < 0:
                since = max(0, mark + since)
            return {"lines": self.lines[since:mark], "mark": mark}
        if op == "wait":
            j = self.wait(req["rx"], req.get("since", mark), req.get("timeout", 30))
            with self.lock:
                return {"match": j, "lines": self.lines[req.get("since", mark):(j + 1 if j is not None else len(self.lines))],
                        "mark": len(self.lines)}
        if op == "cmd":
            self.send(req["cmd"])
            if req.get("rx"):
                j = self.wait(req["rx"], mark, req.get("timeout", 30))
            else:
                j = None
                time.sleep(req.get("settle", 0.7))
            with self.lock:
                end = j + 1 if j is not None else len(self.lines)
                return {"match": j, "lines": self.lines[mark:end], "mark": mark}
        if op == "stop":
            os._exit(0)
        return {"error": f"unknown op {op}"}

    def serve(self):
        threading.Thread(target=self.game_loop, daemon=True).start()
        try:
            os.unlink(CSOCK)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX); srv.bind(CSOCK); srv.listen(8)
        while True:
            c, _ = srv.accept()
            threading.Thread(target=self._client, args=(c,), daemon=True).start()

    def _client(self, c):
        with c:
            f = c.makefile("rwb")
            try:
                req = json.loads(f.readline())
                try:
                    resp = self.handle(req)
                except OSError as e:
                    resp = {"error": str(e), "noconn": True}
                f.write((json.dumps(resp) + "\n").encode()); f.flush()
            except Exception as e:  # a broken client must not stop the daemon
                try:
                    f.write((json.dumps({"error": repr(e)}) + "\n").encode()); f.flush()
                except OSError:
                    pass


# ----------------------------------------------------------------------------------------------------------- client
def call(req, timeout=None):
    for attempt in range(2):
        try:
            s = socket.socket(socket.AF_UNIX); s.connect(CSOCK)
            break
        except OSError:
            if attempt:
                sys.exit("con.py: cannot reach the daemon")
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "daemon"], stdout=subprocess.DEVNULL,
                             stderr=open(os.path.join(RUN, "con_daemon.err"), "a"), start_new_session=True)
            for _ in range(50):
                time.sleep(0.1)
                if os.path.exists(CSOCK):
                    break
    s.settimeout(timeout)
    f = s.makefile("rwb"); f.write((json.dumps(req) + "\n").encode()); f.flush()
    resp = json.loads(f.readline())
    if resp.get("noconn"):
        print("con.py: the game's VConsole is not connected (client still starting, or down)", file=sys.stderr); sys.exit(2)
    return resp


def ensure_connected(timeout=5):
    end = time.time() + timeout
    while True:
        if call({"op": "status"})["connected"]:
            return
        if time.time() > end:
            print("con.py: the game's VConsole is not connected (client still starting, or down)", file=sys.stderr); sys.exit(2)
        time.sleep(0.5)


def sdk(cmd, args, timeout):
    """One DebugSDK call: returns the decoded JSON reply."""
    ensure_connected()
    rid = uuid.uuid4().hex[:8]
    if cmd in ("lhl_eval", "lhl_assert"):
        h = args.encode().hex(); n = 400
        chunks = [h[i:i + n] for i in range(0, len(h), n)] or [""]
        for c in chunks[:-1]:
            call({"op": "cmd", "cmd": f"lhl_evalpart {rid} {c}", "settle": 0})
        line = f"{cmd} {rid} {chunks[-1]}"
    else:
        line = f"{cmd} {rid} {args}".strip()
    r = call({"op": "cmd", "cmd": line, "rx": rf"^\[LHL\] {rid} (\d+)/\1 ", "timeout": timeout}, timeout + 5)
    if r["match"] is None:
        unknown = [l for l in r["lines"] if "Unknown command" in l or "unknown command" in l]
        raise SystemExit(f"con.py: no reply from {cmd} in {timeout} s" + (" (SDK not loaded: -lhl_dev_sdk 1, game "
                                                                         "in the addon?)" if unknown else ""))
    parts = {}
    for l in r["lines"]:
        m = re.match(rf"^\[LHL\] {rid} (\d+)/(\d+) (.*)$", l)
        if m:
            parts[int(m.group(1))] = m.group(3)
    return json.loads("".join(parts[k] for k in sorted(parts)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="op", required=True)
    p = sp.add_parser("cmd"); p.add_argument("command"); p.add_argument("--wait"); p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--settle", type=float, default=0.7, help="without --wait: collect output this long")
    p = sp.add_parser("wait"); p.add_argument("rx"); p.add_argument("--timeout", type=float, default=60)
    p = sp.add_parser("tail"); p.add_argument("-n", type=int, default=40); p.add_argument("--grep"); p.add_argument("--follow", "-f", action="store_true")
    p = sp.add_parser("eval"); p.add_argument("code"); p.add_argument("--timeout", type=float, default=10)
    p = sp.add_parser("assert"); p.add_argument("expr"); p.add_argument("--timeout", type=float, default=10)
    p = sp.add_parser("dump"); p.add_argument("section", nargs="?", default="state")
    sp.add_parser("shot")
    p = sp.add_parser("errors"); p.add_argument("--mark", action="store_true")
    sp.add_parser("status"); sp.add_parser("daemon"); sp.add_parser("stop-daemon")
    a = ap.parse_args()

    if a.op == "daemon":
        return Daemon().serve()
    if a.op == "stop-daemon":
        try:
            call({"op": "stop"}, 2)
        except Exception:
            pass
        return
    if a.op == "status":
        print(json.dumps(call({"op": "status"}))); return
    if a.op == "cmd":
        ensure_connected()
        r = call({"op": "cmd", "cmd": a.command, "rx": a.wait, "timeout": a.timeout, "settle": a.settle}, a.timeout + a.settle + 5)
        print("\n".join(r["lines"]))
        sys.exit(1 if a.wait and r["match"] is None else 0)
    if a.op == "wait":
        r = call({"op": "wait", "rx": a.rx, "timeout": a.timeout}, a.timeout + 5)
        if r["match"] is None:
            print(f"con.py: no line matching {a.rx!r} in {a.timeout} s", file=sys.stderr); sys.exit(1)
        print(r["lines"][-1]); return
    if a.op == "tail":
        rx = re.compile(a.grep) if a.grep else None
        r = call({"op": "lines", "since": 0 if rx else -a.n})
        ls = [l for l in r["lines"] if not rx or rx.search(l)][-a.n:]
        print("\n".join(ls), flush=True)
        mark = r["mark"]
        while a.follow:
            r = call({"op": "wait", "rx": rx.pattern if rx else ".", "since": mark, "timeout": 3600}, None)
            for l in r["lines"]:
                if not rx or rx.search(l):
                    print(l, flush=True)
            mark = r["mark"]
        return
    if a.op in ("eval", "assert"):
        code = sys.stdin.read() if getattr(a, "code", getattr(a, "expr", None)) == "-" else getattr(a, "code", None) or a.expr
        res = sdk("lhl_" + a.op, code, a.timeout)
        print(json.dumps(res))
        sys.exit(0 if res.get("ok") and (a.op == "eval" or res.get("pass")) else 1)
    if a.op == "dump":
        res = sdk("lhl_dump", a.section, 10)
        print(json.dumps(res.get("v") if res.get("ok") else res, indent=1)); sys.exit(0 if res.get("ok") else 1)
    if a.op == "shot":
        # (Linux / X11) the retail client has no `jpeg` / `screenshot` command: grab the dota2 X window with xprop and
        # ImageMagick's import, ~0.15 s, real rendered pixels incl. the 3D view and Panorama
        out = subprocess.run(["xprop", "-root", "_NET_CLIENT_LIST"], capture_output=True, text=True).stdout
        wid = None
        for w in re.findall(r"\b0[xX][0-9a-fA-F]+\b", out):  # (X window ids)
            if '"dota2"' in subprocess.run(["xprop", "-id", w, "WM_CLASS"], capture_output=True, text=True).stdout:
                wid = w
        if not wid:
            sys.exit("con.py: no dota2 window")
        f = os.path.join(RUN, "shots", time.strftime("shot_%H%M%S.png"))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        subprocess.run(["import", "-window", wid, f], check=True)
        print(f); return
    if a.op == "errors":
        mf = os.path.join(RUN, "errmark")
        r = call({"op": "lines", "since": 0})
        if a.mark:
            open(mf, "w").write(str(r["mark"])); return
        since = int(open(mf).read()) if os.path.exists(mf) else 0
        errs = [l for l in r["lines"][since:] if ERR_RX.search(l) and not l.startswith("[LHL]")]
        print("\n".join(errs) if errs else f"no Lua errors in {len(r['lines']) - since} lines since the mark")
        sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
