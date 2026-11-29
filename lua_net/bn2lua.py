"""bn2lua.py IN OUT.lua: a policy weight file as the Lua chunk luabot/rt/botnet.lua loads.

IN is any of the weight file's encodings: text ("bot_net" header, one "name n v1 .. vn" line per tensor; dota-bc-bot's
model.txt), float64 binary ("bot_netb"), float32 binary ("bot_netf") or bf16 binary ("bot_neth"; dota-bc-bot's
model.bin, meta tensors as float64). The header is "MAGIC VERSION W NF NG MAXU NTYPE NCELL".

Accepted layouts (anything else is refused):
  * version 3 (the temporal attention core), MAXU 16, NTYPE 6, NCELL 64;
  * NF 45 / NG 78, dota-bc-bot's: "layout" [5, world, history, band, bounty period], "crop" [the training crop's loss
    steps], "tower_t2" [the tower tier split], the rotary core with explicit metadata ("tattn" [blocks, heads, band],
    "trope", "trms"; no core biases, no offset tables: a file from before that format is refused);
  * NF 49 / NG 90, the shipped l4h model's (with the derived last-hitting columns 34 hits to kill, 35 landing time;
    "layout" [4, world, history, no_time, glob_add 0, band(, bounty period)]; the offset-bias core: biases and the
    offset tables tattnN.rel);
  * the rune-spot target keys "remb" and the ability max-pool "abmax.*" present.

The output is `return {W =, version =, NF =, NG =, layout = {..}, t = {["name"] = {v1, ..}, ..}}`: the layout meta
moves out of the tensor table into `layout`, and the offset-bias core's offset tables are cut to the layout's band (the
core's window). Parameters are rounded to float32 and printed as the shortest decimal that reads back to that float32;
the meta tensors are kept exact. Each tensor is its own function in the chunk (LuaJIT's per-function constant limits),
in chunks of CHUNK values.
"""
import sys
from pathlib import Path

import numpy as np

MAXU, NTYPE, NCELL = 16, 6, 64
# unit columns -> (globals, layout meta version, its lengths, name)
LAYOUTS = {49: (90, 4, (6, 7), "49 / 90 (with the derived last-hitting columns)"), 45: (78, 5, (5,), "45 / 78 (dota-bc-bot)")}
LAYOUT_TENSOR = "layout"
META = {"tattn", "trope", "trms", "self_mask", "type_logprior", "policy_version", "no_self_seen", "crop", "tower_t2"}
CORE_LINEAR = ("qkv", "o", "ff1", "ff2")
CHUNK = 32768


def read(path):
    """Read a weight file.

    Returns:
        (version, W, NF, NG, layout meta as a list, {name: float64 array}).
    """
    data = Path(path).read_bytes()
    nl = data.index(b"\n")
    head = data[:nl].split()
    magic, (version, W, nf, ng, maxu, ntype, ncell) = head[0].decode(), (int(v) for v in head[1:8])
    assert magic in ("bot_net", "bot_netb", "bot_netf", "bot_neth"), f"{path}: not a weight file ({head[:1]})"
    assert version == 3, f"{path}: version {version}; only version 3 (the temporal attention core) is supported"
    assert (maxu, ntype, ncell) == (MAXU, NTYPE, NCELL), f"{path}: header {head}: not 16 units / 6 types / 64 cells"
    assert nf in LAYOUTS and LAYOUTS[nf][0] == ng, f"{path}: {nf} unit columns / {ng} globals; supported: {[(k, v[0]) for k, v in LAYOUTS.items()]}"
    t = {}
    if magic == "bot_net":
        for line in data[nl + 1:].decode().splitlines():
            f = line.split()
            if f:
                t[f[0]] = np.array(f[2:], np.float64)
                assert len(t[f[0]]) == int(f[1]), f[:2]
    else:
        i = nl + 1
        while i < len(data):
            e = data.index(b"\n", i)
            f = data[i:e].split()
            if not f:
                break
            name, n = f[0].decode(), int(f[1]); i = e + 1
            if magic == "bot_netb" or (magic == "bot_neth" and f[2:3] == [b"d"]):
                t[name] = np.frombuffer(data, "<f8", n, i).copy(); i += 8 * n
            elif magic == "bot_netf":
                t[name] = np.frombuffer(data, "<f4", n, i).astype(np.float64); i += 4 * n
            else:
                assert f[2:3] == [b"h"], f
                h = np.frombuffer(data, "<u2", n, i).astype(np.uint32) << 16; i += 2 * n
                t[name] = h.view(np.float32).astype(np.float64)
    v = t.pop(LAYOUT_TENSOR, None)
    assert v is not None and v[0] == LAYOUTS[nf][1] and len(v) in LAYOUTS[nf][2], f"{path}: layout meta {v}"
    assert v[0] != 4 or v[4] == 0, f"{path}: layout {v}: glob_add 1 (no model uses it; not supported)"
    assert "remb" in t and len(t["remb"]) == 2 * W and "abmax.o.w" in t, f"{path}: no rune-spot keys / ability max-pool"
    assert "tattn" in t, f"{path}: no temporal attention core"
    band = int(v[5] if v[0] == 4 else v[3])
    L, H, T = (int(x) for x in t["tattn"])
    if v[0] == 5:  # dota-bc-bot: the rotary core, its explicit metadata
        old = sorted(k for k in t if k.startswith("tattn") and (k.endswith(".rel") or k.endswith(".b")))
        assert not old, (f"{path}: core offset tables / biases ({old[:2]}): a dota-bc-bot file from before the core's "
                         "explicit metadata; export it again")
        assert "trope" in t and "trms" in t and T == band, f"{path}: core meta {t['tattn']}, band {band}, rotary markers"
        for k in ("crop", "tower_t2"):
            assert k in t and len(t[k]) == 1, f"{path}: no {k} meta"
        assert "no_self_seen" not in t and "self_mask" not in t, f"{path}: 49-column markers in a 45-column file"
    else:  # l4h: the offset-bias core, its tables cut to the band
        assert "trope" not in t and "trms" not in t, f"{path}: a rotary core in a 49-column file"
        assert T >= band, f"{path}: core offset tables of {T} under the band {band}"
        for l in range(L):
            assert all(f"tattn{l}.{k}.b" in t for k in CORE_LINEAR), f"{path}: tattn{l} without its biases"
            t[f"tattn{l}.rel"] = t[f"tattn{l}.rel"].reshape(H, T)[:, :band].ravel()
        t["tattn"] = np.array([L, H, band], np.float64)
    return version, W, nf, ng, [float(x) for x in v], t


def lua_numbers(v, exact):
    if exact:
        return ",".join(repr(float(x)) for x in v)
    f = v.astype(np.float32)
    assert np.isfinite(f).all()
    return ",".join(np.format_float_positional(x, unique=True, trim="-") if 1e-4 <= abs(x) < 1e6 or x == 0
                    else np.format_float_scientific(x, unique=True, trim="-") for x in f)


def main():
    assert len(sys.argv) == 3, __doc__
    src, out = sys.argv[1], Path(sys.argv[2])
    version, W, nf, ng, layout, t = read(src)
    parts = [f"-- {Path(src).name} (bn2lua.py): version {version}, width {W}, {LAYOUTS[nf][3]} layout\n",
             "local t = {}\n"]
    for name, v in t.items():
        exact = name in META
        if len(v) <= CHUNK:
            parts.append(f't["{name}"] = (function() return {{{lua_numbers(v, exact)}}} end)()\n')
        else:  # several functions appended into one array
            parts.append('do local a, n = {}, 0\n')
            for s in range(0, len(v), CHUNK):
                parts.append(f'for _, x in ipairs((function() return {{{lua_numbers(v[s:s + CHUNK], exact)}}} end)()) do n = n + 1; a[n] = x end\n')
            parts.append(f't["{name}"] = a end\n')
    lay = ",".join(repr(x) for x in layout)
    parts.append(f"return {{W = {W}, version = {version}, NF = {nf}, NG = {ng}, layout = {{{lay}}}, t = t}}\n")
    out.write_text("".join(parts))
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB, {sum(len(v) for v in t.values())} values, {len(t)} tensors")


if __name__ == "__main__":
    main()
