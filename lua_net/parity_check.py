"""parity_check.py DIR [--int8] [--tol X]: botnet.lua on DIR's model and frames against DIR's reference outputs.

DIR holds frames.lua (the frames as Lua tables), ref.npz (the reference forward's outputs: type [T, 6], cell [T, 64],
target [T, 16 + NR], chg [T, 1], slot [T, 6], cast_unit [T, 6, 16], cast_cell [T, 6, 64], core [T, W]) and the model as
net.lua (bn2lua.py's chunk) or model.txt (converted into a temporary net.lua first). parity_dotabc.py gen writes such a
directory from dota-bc-bot's JAX forward; luabot/test/fixtures/ holds two small ones.

run_parity.lua runs in LuaJIT 2.1 with the JIT off (run_lua.py). Prints max |ref - Lua| per head and for the core
state; the masks (-1e9 entries) must agree exactly. Exit 1 when a mask differs or a difference exceeds the tolerance
(default 1e-3; float32 against double gives ~1e-6 relative). --int8: the int8 forward (only printed, never failed).
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
U, NCELL = 16, 64


def lua_outputs(net: Path, frames: Path, int8: bool = False) -> tuple[np.ndarray, list[str]]:
    sys.path.insert(0, str(HERE))
    import run_lua
    head = (f'BOTNETF, NETF, FRAMESF, MODES, INT8 = "{HERE.parent / "luabot/rt/botnet.lua"}", "{net}", "{frames}", '
            f'{{"sliding"}}, {"true" if int8 else "false"}\n')
    lines = run_lua.run(head + (HERE / "run_parity.lua").read_text())
    A = np.array([[float(v) for v in l.split()[3:]] for l in lines if l.startswith("STEP")])
    return A, [l for l in lines if not l.startswith("STEP")]


def check(d: Path, int8: bool = False, tol: float = 1e-3) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        net = d / "net.lua"
        if not net.exists():
            net = Path(tmp) / "net.lua"
            subprocess.run([sys.executable, str(HERE / "bn2lua.py"), str(d / "model.txt"), str(net)], check=True,
                           stdout=subprocess.DEVNULL)
        A, info = lua_outputs(net, d / "frames.lua", int8)
    for l in info:
        print(l)
    c = np.load(d / "ref.npz")
    T, W = c["core"].shape
    nt = c["target"].shape[1]
    sizes = dict(type=6, cell=NCELL, target=nt, chg=1, slot=6, cast_unit=6 * U, cast_cell=6 * NCELL, core=W)
    assert A.shape == (T, sum(sizes.values()) + 1), (A.shape, T)
    i, parts, bad = 0, [], 0
    for k, n in sizes.items():
        lv, cv = A[:, i:i + n], c[k].reshape(T, -1); i += n
        ml, mc = lv < -1e8, cv < -1e8
        if not np.array_equal(ml, mc):
            parts.append(f"{k} MASK DIFFERS ({int((ml != mc).sum())})"); bad += 1; continue
        dd = np.abs(lv - cv)[~mc]; s = np.abs(cv[~mc])
        bad += bool(dd.max() > tol)
        parts.append(f"{k} max|d| {dd.max():.2e} (|ref| max {s.max():.2f})")
    print(f"{d.name}{' int8' if int8 else ''}: W {W}, {T} steps: " + "; ".join(parts))
    if int8:
        return 0
    print("PASS" if bad == 0 else f"FAIL ({bad} heads over {tol} or with a mask difference)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    sys.exit(check(a.dir, a.int8, a.tol))


if __name__ == "__main__":
    main()
