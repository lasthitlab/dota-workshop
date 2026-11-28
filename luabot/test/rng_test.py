"""rng_test.py: luabot/rt/rng.lua's streams (test/rng_test.lua, LuaJIT 2.1 with the JIT off) against rng_ref.txt,
the same draws from LLVM libc++'s std::mt19937 / mt19937_64 / seed_seq / generate_canonical / discrete_distribution
(5010 lines: raw words, uniforms, discrete draws incl. the all-zero and one-element cases). Exit 1 on a difference."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lua_net"))
import run_lua  # noqa: E402


def main():
    got = run_lua.run(f'RT = "{HERE.parent / "rt"}"\n' + (HERE / "rng_test.lua").read_text())
    want = (HERE / "rng_ref.txt").read_text().splitlines()
    bad = next((i for i in range(max(len(got), len(want))) if i >= len(got) or i >= len(want) or got[i] != want[i]), None)
    if bad is None:
        print(f"rng: {len(want)} lines identical")
        return 0
    print(f"rng: line {bad + 1} differs: lua {got[bad] if bad < len(got) else None!r} ref {want[bad] if bad < len(want) else None!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
