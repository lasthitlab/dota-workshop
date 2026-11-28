"""run_lua.py SCRIPT.lua [CWD]: run a Lua 5.1 script in LuaJIT 2.1 with the JIT off, as Dota's VScript VM runs Lua.

The game's server and bot VMs are LuaJIT 2.1 interpreters (no JIT compiler, no ffi / io / os). This runner uses the
LuaJIT 2.1 that the lupa package embeds, calls jit.off() before the script and gives it the globals the scripts here
expect: now() (a wall clock in seconds, time.perf_counter) and print (captured; also echoed with --echo). A stock
`luajit -joff` works as well when the script defines now from os.clock.

    python lua_net/run_lua.py lua_net/time_step.lua
    python -c "import run_lua; lines = run_lua.run(source)"   (from lua_net/)
"""
import os
import sys
import time
from pathlib import Path


def runtime():
    """A fresh LuaJIT 2.1 state with the JIT off, plus now()."""
    from lupa import luajit21
    L = luajit21.LuaRuntime(unpack_returned_tuples=True)
    L.execute("jit.off(); jit.flush()")
    assert L.eval("jit.status() == false"), "the JIT is still on"
    L.globals().now = time.perf_counter
    return L


def run(source: str, cwd: str | None = None, echo: bool = False) -> list[str]:
    """Run Lua source text; return the lines it printed."""
    L = runtime()
    out = []

    def pr(*a):
        line = "\t".join("nil" if x is None else str(x) if not isinstance(x, float) or x != int(x) or abs(x) > 2**53 else
                         str(int(x)) for x in a)
        out.append(line)
        if echo:
            print(line, flush=True)
    L.globals().print = pr
    old = os.getcwd()
    try:
        if cwd:
            os.chdir(cwd)
        L.execute(source)
    finally:
        os.chdir(old)
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).read_text()
    run(src, sys.argv[2] if len(sys.argv) > 2 else None, echo=True)


if __name__ == "__main__":
    main()
