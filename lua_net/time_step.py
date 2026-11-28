"""time_step.py DIR [--int8]: lua_net/time_step.lua on DIR's model (net.lua or model.txt) and frames.lua, in LuaJIT 2.1
with the JIT off. DIR as parity_check.py's, with more than 300 frames (parity_dotabc.py gen writes 330)."""
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_lua  # noqa: E402


def main():
    d = Path(sys.argv[1]).resolve()
    int8 = "--int8" in sys.argv[2:]
    with tempfile.TemporaryDirectory() as tmp:
        net = d / "net.lua"
        if not net.exists():
            net = Path(tmp) / "net.lua"
            subprocess.run([sys.executable, str(HERE / "bn2lua.py"), str(d / "model.txt"), str(net)], check=True,
                           stdout=subprocess.DEVNULL)
        head = (f'BOTNETF, NETF, FRAMESF, INT8 = "{HERE.parent / "luabot/rt/botnet.lua"}", "{net}", '
                f'"{d / "frames.lua"}", {"true" if int8 else "false"}\n')
        run_lua.run(head + (HERE / "time_step.lua").read_text(), echo=True)


if __name__ == "__main__":
    main()
