"""test_botnet.py: botnet.lua on the two golden fixtures, and its refusals.

    python luabot/test/test_botnet.py        (or pytest luabot/test)

fixtures/nf49 and fixtures/nf45 are tiny random models (width 16, 2 mixer layers, 2 core layers of 4 heads, band 6)
of the two layouts, 16 frames each, with a reference forward's float32 outputs in ref.npz: nf49 has the offset-bias
LayerNorm core, nf45 the rotary RMSNorm core (the core's explicit metadata: no biases or offset tables in the file). They pin the forward of both layouts; lua_net/parity_dotabc.py checks
the 45-column forward against dota-bc-bot's JAX code directly.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lua_net"))
import parity_check  # noqa: E402
import run_lua  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"


def test_fixtures():
    for d in ("nf49", "nf45"):
        assert parity_check.check(FIX / d, tol=1e-5) == 0, d


def load_error(edit, lua_edit: str = "") -> str:
    """bn2lua.py, then botnet.load, on the nf45 fixture after edit(lines) (and the Lua statements lua_edit on the
    chunk's table w); the error text of the first that refuses ('' when it loads)."""
    import subprocess
    lines = (FIX / "nf45/model.txt").read_text().splitlines()
    edit(lines)
    with tempfile.TemporaryDirectory() as tmp:
        src, net = Path(tmp) / "m.txt", Path(tmp) / "net.lua"
        src.write_text("\n".join(lines) + "\n")
        r = subprocess.run([sys.executable, str(ROOT / "lua_net/bn2lua.py"), str(src), str(net)], capture_output=True,
                           text=True)
        if r.returncode != 0:
            return "bn2lua: " + r.stderr
        L = run_lua.runtime()
        ok, err = L.eval("pcall")(L.eval(f'function() local w = dofile("{net}")\n{lua_edit}\nreturn '
                                        f'dofile("{ROOT / "luabot/rt/botnet.lua"}").load(w) end'))
        return "" if ok else str(err)


def test_refusals():
    assert load_error(lambda l: None) == ""

    def unknown(l):
        l.append("mystery.w 2 0 0")
    assert "mystery.w" in load_error(unknown)

    def bias(l):  # a core bias in a rotary-core file (the format before the core's explicit metadata)
        l.append("tattn0.qkv.b 48 " + " ".join(["0"] * 48))
    assert "export it again" in load_error(bias)

    def rel(l):  # an offset table in a rotary-core file
        l.append("tattn0.rel 24 " + " ".join(["0"] * 24))
    assert "export it again" in load_error(rel)

    def half(l):  # trope without trms
        l[:] = [x for x in l if not x.startswith("trms ")]
    assert "rotary" in load_error(half)

    def nocrop(l):  # no crop meta
        l[:] = [x for x in l if not x.startswith("crop ")]
    assert "crop" in load_error(nocrop)

    # botnet.lua's own checks (a chunk bn2lua.py would not write)
    none = lambda l: None  # noqa: E731
    assert "re-export" in load_error(none, 'w.t["tattn0.o.b"] = {}')
    assert "re-export" in load_error(none, 'w.t["tattn1.rel"] = {}')
    assert "no tensor crop" in load_error(none, "w.t.crop = nil")
    assert "rotary" in load_error(none, "w.t.trope = nil")


def test_crops():
    """new_state(net, {crop = C, hist = H}): step t of window w = floor(t / C) equals a fresh one-context state run from
    step max(0, w C - H) to t (the core's carry and the heads, exactly), for H 0 (a reset per window), H < C, H > C."""
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        net = Path(tmp) / "net.lua"
        subprocess.run([sys.executable, str(ROOT / "lua_net/bn2lua.py"), str(FIX / "nf45/model.txt"), str(net)], check=True,
                       stdout=subprocess.DEVNULL)
        L = run_lua.runtime()
        f = L.eval(f'''function(C, H)
  local botnet = dofile("{ROOT / "luabot/rt/botnet.lua"}")
  local net = botnet.load(dofile("{net}"))
  local frames = dofile("{FIX / "nf45/frames.lua"}")
  local function snap(o, st) local v = {{}} for i = 1, net.W do v[#v + 1] = st.carry[i] end
    for i = 1, 6 do v[#v + 1] = o.type[i] end for i = 1, 64 do v[#v + 1] = o.cell[i] end return v end
  local st = botnet.new_state(net, {{crop = C, hist = H}})
  local bad = 0
  for t = 0, #frames - 1 do
    local a = snap(botnet.step(net, st, frames[t + 1], t), st)
    local s0 = math.max(0, math.floor(t / C) * C - H)
    local r = botnet.new_state(net)
    local b
    for u = s0, t do b = snap(botnet.step(net, r, frames[u + 1]), r) end
    for i = 1, #a do if a[i] ~= b[i] then bad = bad + 1 end end
  end
  return bad
end''')
        for C, H in ((6, 0), (6, 4), (4, 6), (5, 10)):
            assert f(C, H) == 0, (C, H)


if __name__ == "__main__":
    test_fixtures()
    test_refusals()
    test_crops()
    print("ok")
