"""smoke.py STEM [--rt DIR] [--seconds S] [--luabot FILE] [--opt k=v ...]: luabot.lua for S game seconds in the mock API.

luabot/test/mock_api.lua stands in for the game (two heroes, creep waves, towers; no engine). The bot VM's
worker_runtime/<name> loads are served from DIR (default luabot/rt/, where lua_net/build_model.py writes STEM's
files). Think() runs three times per 0.1 s from DotaTime -1 (the bot's think rate), with the Workshop addon's shipped
options plus --opt overrides. Prints the bot's orders, one line each, and a summary; exits 1 on a Lua error. A check
that the whole runtime runs on a built model (observation, forward, heads, items, orders), not a measure of play.

    python luabot/test/smoke.py l4h --seconds 60
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lua_net"))
import run_lua  # noqa: E402

SHIPPED = dict(drill_pull_at=0.01, drill_pull_attack=1, bot_net_argmax=1, bot_net_gate_sample=1, bot_net_type_sample=1,
               bot_net_cell_sample=1, bot_net_legal=1, bot_net_towers=1, bot_net_commit_swing=1, bot_net_items="1",
               luabot_q8wide=1, luabot_q8wm=511, luabot_rune_move=1, bot_net_seed=7)


def lua_val(v):
    return repr(v) if isinstance(v, str) else str(v)


def run(stem, rt, seconds, luabot, opts, seed=1):
    cfg = {**SHIPPED, **opts, "luabot_stem": stem}
    src = f'''
local RTDIR, LUABOT = {lua_val(str(rt))}, {lua_val(str(luabot))}
local dofile0 = dofile
function dofile(p)
  local n = p:match("^worker_runtime/(.*)$")
  if n then if not n:find("%.lua$") then n = n .. ".lua" end return dofile0(RTDIR .. "/" .. n) end
  return dofile0(p)
end
MOCK_SEED = {seed}
dofile0({lua_val(str(Path(__file__).resolve().parent / "mock_api.lua"))})
LUABOT_CFG = {{{", ".join(f"{k} = {lua_val(v)}" for k, v in cfg.items())}}}
dofile0(LUABOT)
local n, t0 = 0, now()
while MOCK.t < {seconds} do
  for _ = 1, 3 do MOCK.tick(1 / 30); Think(); n = n + 1 end
end
for _, l in ipairs(MOCK.log) do print("ORDER " .. l) end
print(string.format("THINKS %d, %.2f ms each", n, (now() - t0) / n * 1e3))
'''
    return run_lua.run(src)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stem")
    ap.add_argument("--rt", type=Path, default=ROOT / "luabot/rt")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--luabot", type=Path, default=ROOT / "luabot/rt/luabot.lua")
    ap.add_argument("--opt", action="append", default=[])
    a = ap.parse_args()
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        opts[k] = float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v
    lines = run(a.stem, a.rt.resolve(), a.seconds, a.luabot.resolve(), opts)
    kinds = {}
    for l in lines:
        print(l)
        if l.startswith("ORDER"):
            k = l.split()[2]
            kinds[k] = kinds.get(k, 0) + 1
    print("orders:", ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "none")


if __name__ == "__main__":
    main()
