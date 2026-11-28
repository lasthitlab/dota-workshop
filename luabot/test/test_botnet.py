"""test_botnet.py: botnet.lua on the two golden fixtures, and its refusals.

    python luabot/test/test_botnet.py        (or pytest luabot/test)

fixtures/nf49 and fixtures/nf45 are tiny random models (width 16, 2 mixer layers, 2 core layers of 4 heads, band 6)
of the two layouts, 16 frames each, with a reference forward's float32 outputs in ref.npz: nf49 has the offset-bias
LayerNorm core, nf45 the rotary RMSNorm core. They pin the forward of both layouts; lua_net/parity_dotabc.py checks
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


def load_error(edit) -> str:
    """botnet.load on the nf45 fixture after edit(lines); the error text ('' when it loads)."""
    lines = (FIX / "nf45/model.txt").read_text().splitlines()
    edit(lines)
    with tempfile.TemporaryDirectory() as tmp:
        src, net = Path(tmp) / "m.txt", Path(tmp) / "net.lua"
        src.write_text("\n".join(lines) + "\n")
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "lua_net/bn2lua.py"), str(src), str(net)], check=True,
                       stdout=subprocess.DEVNULL)
        L = run_lua.runtime()
        ok, err = L.eval("pcall")(L.eval(f'function() return dofile("{ROOT / "luabot/rt/botnet.lua"}")'
                                        f'.load(dofile("{net}")) end'))
        return "" if ok else str(err)


def test_refusals():
    assert load_error(lambda l: None) == ""

    def unknown(l):
        l.append("mystery.w 2 0 0")
    assert "mystery.w" in load_error(unknown)

    def bias(l):  # a non-zero core bias in the rotary core
        i = next(k for k, x in enumerate(l) if x.startswith("tattn0.qkv.b "))
        f = l[i].split(); f[2] = "0.5"; l[i] = " ".join(f)
    assert "zero" in load_error(bias)

    def half(l):  # trope without trms
        l[:] = [x for x in l if not x.startswith("trms ")]
    assert "trms" in load_error(half)


if __name__ == "__main__":
    test_fixtures()
    test_refusals()
    print("ok")
