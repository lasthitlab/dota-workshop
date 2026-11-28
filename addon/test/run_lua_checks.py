"""run_lua_checks.py: syntax-check every addon .lua and run test/lobby_test.lua in LuaJIT 2.1 with the JIT off (the
server VM's Lua), through lua_net/run_lua.py (lupa). Exit 1 on a syntax error or a failed check. From anywhere:

    python addon/test/run_lua_checks.py
"""
import sys
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADDON.parent / "lua_net"))
import run_lua  # noqa: E402


def main():
    bad = 0
    L = run_lua.runtime()
    compile_ = L.eval("function(s, n) local f, e = loadstring(s, n); return e end")
    for f in sorted((ADDON / "game").rglob("*.lua")) + sorted((ADDON / "test").glob("*.lua")):
        err = compile_(f.read_text(encoding="utf-8"), "@" + str(f.relative_to(ADDON)))
        print(("syntax FAIL " + err) if err else f"syntax ok   {f.relative_to(ADDON)}")
        bad += err is not None
    src = f'VSCRIPTS = "{ADDON / "game/scripts/vscripts"}/"\ndofile("{ADDON / "test/lobby_test.lua"}")\n'
    try:
        for line in run_lua.run(src, echo=True):
            pass
    except Exception as e:  # lobby_test.lua raises when a check fails
        print("lobby_test.lua: " + str(e).splitlines()[0])
        bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
