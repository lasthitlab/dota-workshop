"""build_model.py MODEL.txt --map MAPDIR [--ground GROUND.json] [--game GAME.json] [--stem STEM] [--out DIR]: a weight
file as the bot's two Lua files.

Dota's bot VM has no file access beyond loading Lua chunks, so the model ships as Lua:

  DIR/<stem>_net.lua  the network (bn2lua.py; parameters rounded to float32)
  DIR/<stem>_tab.lua  the side tables: from MODEL_inputs.txt the abilities, modifiers, modifier kinds and KV rows
                      (`T.kv`), from MODEL_items.txt the item head (`T.items`), from MODEL_game.json the game values
                      of the model's KV set (`T.game`: tower stats, the backdoor rule, the clock's periods, the heroes'
                      and creeps' KV attack values), and from the map the ground-height grid (`T.ground`) and the power
                      rune spots (`T.map.runes`)

MODEL.txt is dota-bc-bot's export (model.txt with model_inputs.txt, model_items.txt and model_game.json beside it) or
the shipped release model. DIR defaults to luabot/rt/ and STEM to MODEL's stem; the addon selects a model by its stem.
GAME.json (default MODEL_game.json) is dota-bc-bot's `python -m dotabc.export game BUILD OUT.json` for the build the
training data was parsed on.

MAPDIR is one of dota-tables's dotatables/maps/<id>/ (the map the training data was built on): its ground.json.gz, the ground
grid {"origin": int, "step": int, "cells": N, "rows": N lists of N integer heights}, rows[gy][gx] the height at world
(origin + gx * step, origin + gy * step), and its fog file fow.bin.gz (FOW3) with the rune spawners. --ground replaces
the map's grid (a model trained on another grid). Neither is part of this repository.

    python lua_net/build_model.py ~/models/l4h_u50.txt --map ~/dota-tables/dotatables/maps/7fc24ff13fcbe684 \
        --ground ~/maps/ground_l4h.json --stem l4h
"""
import argparse
import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS_MAGIC = "inputs 1"


def num(x: str) -> str:
    v = float(x)
    return repr(v) if v != int(v) or abs(v) > 2**52 else str(int(v))


def lua_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def arr(vals) -> str:
    return "{" + ",".join(vals) + "}"


def kv_tables(path: Path) -> list[str]:
    """T.kv: ab name -> {id, behavior bits}; mod name -> id; mkind id -> kind; aura kind; abkv[id * 100 + level] ->
    KV row (all-zero rows dropped: an absent row reads as zeros); hero key -> {id, row}; unit rows by unit type."""
    lines = path.read_text().splitlines()
    assert lines[0] == INPUTS_MAGIC, f"{path}: header {lines[0]!r}, expected {INPUTS_MAGIC!r}"
    ab, mod, mkind, abkv, hero, unit = [], [], [], [], [], {}
    aura, lmax = 0, 0
    for line in lines[1:]:
        f = line.split()
        if not f:
            continue
        k = f[0]
        if k == "kinds":
            for j, x in enumerate(f[1:], 1):
                if x == "aura":
                    aura = j
        elif k == "abkv":
            i, lvl, row = int(f[1]), int(f[2]), f[3:]
            lmax = max(lmax, lvl)
            if any(float(x) != 0 for x in row):
                abkv.append(f"[{i * 100 + lvl}]={arr(num(x) for x in row)}")
        elif k == "ab":
            ab.append(f"[{lua_str(f[2])}]={{{int(f[1])},{int(f[3])}}}")
        elif k == "mod":
            mod.append(f"[{lua_str(f[2])}]={int(f[1])}")
            if len(f) > 3:
                mkind.append(f"[{int(f[1])}]={int(f[3])}")
        elif k == "hero":
            hero.append(f"[{lua_str(f[2])}]={{{int(f[1])},{arr(num(x) for x in f[3:])}}}")
        elif k == "unit":
            unit[int(f[1])] = arr(num(x) for x in f[3:])
        elif k != "vocab":
            raise ValueError(f"{path}: unknown line kind {k!r}")
    assert unit, f"{path}: no unit rows"
    units = [unit.get(i, "{}") for i in range(max(unit) + 1)]  # [1] = unit type 0 (none): empty
    out = ["T.kv = {}",
           f"T.kv.aura = {aura}", f"T.kv.abkv_lmax = {lmax}",
           "T.kv.ab = (function() return " + arr(ab) + " end)()",
           "T.kv.mod = (function() return " + arr(mod) + " end)()",
           "T.kv.mkind = (function() return " + arr(mkind) + " end)()",
           "T.kv.hero = (function() return " + arr(hero) + " end)()",
           "T.kv.unit = " + arr(units),
           "T.kv.abkv = {}"]
    for s in range(0, len(abkv), 2000):  # (LuaJIT's per-function constant limits)
        out.append("for k, v in pairs((function() return " + arr(abkv[s:s + 2000]) + " end)()) do T.kv.abkv[k] = v end")
    return out


def items(path: Path) -> list[str]:
    """T.items: "bot_net_items 1 E SD W ND NC S", the item names, effect modifiers, then per tensor name n values."""
    toks = path.read_text().split()
    assert toks[0] == "bot_net_items" and toks[1] == "1", f"{path}: header {toks[:2]}"
    E, SD, W, ND, NC, S = (int(x) for x in toks[2:8])
    assert (ND, NC, S) == (5, 3, 9), (ND, NC, S)
    i, out = 8, [f"T.items = {{E = {E}, SD = {SD}, W = {W}, id = {{}}, effect = {{}}, t = {{}}}}"]
    while i < len(toks):
        name, n = toks[i], int(toks[i + 1])
        vals = toks[i + 2:i + 2 + n]
        i += 2 + n
        if name == "names":
            out.append("T.items.names = " + arr(lua_str(v) for v in vals))  # id = index (from 0)
        elif name == "effects":
            out.append("T.items.effect = " + arr(lua_str("" if v == "-" else v) for v in vals))
        else:
            key = {"usable": "usable", "mana_cost": "cost", "need_charge": "need", "static": "stat"}.get(name)
            body = "(function() return " + arr(num(v) for v in vals) + " end)()"
            out.append(f"T.items.{key} = {body}" if key else f"T.items.t[{lua_str(name)}] = {body}")
    out.append("for i, n in ipairs(T.items.names) do T.items.id[n] = i - 1 end")
    return out


def read_json(path: Path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


def rune_spots(path: Path) -> list[tuple[int, int, int]]:
    """The power rune spawners (RUNE_POWERUP_1, _2) of a FOW3 fog file (dota-parse's maps/<id>/fow.bin.gz: magic, the
    grid N, the tree count, N * N cell bytes, 12 bytes per tree, then the 4 spawners (x, y, z doubles): power top,
    power bottom, bounty top, bounty bottom), rounded as dota-parse's rune rows (Python round)."""
    b = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    assert b[:4] == b"FOW3", f"{path}: not a FOW3 fog file"
    n, nt = struct.unpack_from("<ii", b, 4)
    o = 12 + n * n + 12 * nt
    ns, = struct.unpack_from("<i", b, o)
    assert ns == 4, f"{path}: {ns} rune spawners (expected 4)"
    return [tuple(int(round(v)) for v in struct.unpack_from("<ddd", b, o + 4 + 24 * i)) for i in range(2)]


def game(path: Path) -> list[str]:
    """T.game: dota-bc-bot's model_game.json (dotabc.export.game_values) as Lua."""
    g = json.loads(path.read_text())
    assert g.get("version") == 1, f"{path}: version {g.get('version')}, expected 1"

    def lua(v):
        if isinstance(v, dict):
            return "{" + ",".join(f"[{lua_str(str(k))}]={lua(x)}" for k, x in v.items()) + "}"
        if isinstance(v, list):
            return "{" + ",".join(lua(x) for x in v) + "}"
        if isinstance(v, str):
            return lua_str(v)
        return num(str(v))
    for k in ("towers", "backdoor", "clock", "creeps", "heroes"):
        assert k in g, f"{path}: no {k!r}"
    return ["T.game = (function() return " + lua({k: g[k] for k in ("towers", "tower_t2", "backdoor", "clock", "creeps", "heroes", "kv_set")}) + " end)()"]


def ground(path: Path) -> list[str]:
    g = read_json(path)
    n, rows = int(g["cells"]), g["rows"]
    if len(rows) != n or any(len(r) != n for r in rows):
        raise ValueError(f"{path}: rows is not {n} x {n}")
    body = ",".join("{" + ",".join(str(int(h)) for h in r) + "}" for r in rows)
    return [f"T.ground = {{origin = {int(g['origin'])}, step = {int(g['step'])}, cells = {n}, rows = {{{body}}}}}"
            "  -- rows[gy + 1][gx + 1]"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--ground", type=Path)
    ap.add_argument("--game", type=Path)
    ap.add_argument("--stem")
    ap.add_argument("--out", type=Path, default=HERE.parent / "luabot/rt")
    a = ap.parse_args()
    m = a.model.resolve()
    stem = a.stem or m.stem
    a.out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "bn2lua.py"), str(m), str(a.out / f"{stem}_net.lua")], check=True)
    gp = a.ground or a.map / "ground.json.gz"
    gm = a.game or m.with_name(m.stem + "_game.json")
    runes = rune_spots(a.map / "fow.bin.gz")
    out = [f"-- {stem}_tab.lua (build_model.py): {m.stem}_inputs.txt, {m.stem}_items.txt, {gm.name}, map {a.map.name} "
           f"(ground {gp.name})", "local T = {}"]
    out += kv_tables(m.with_name(m.stem + "_inputs.txt")) + items(m.with_name(m.stem + "_items.txt")) + game(gm) + ground(gp)
    out.append("T.map = {runes = " + arr(arr(str(v) for v in r) for r in runes) + "}  -- RUNE_POWERUP_1, _2: x, y, z")
    out.append("return T")
    p = a.out / f"{stem}_tab.lua"
    p.write_text("\n".join(out) + "\n")
    print(f"{p}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
