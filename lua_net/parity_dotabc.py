"""parity_dotabc.py: botnet.lua against dota-bc-bot's JAX forward on synthetic frames.

    # 1. with dota-bc-bot's Python (jax + dotabc importable), from this repository's root:
    python lua_net/parity_dotabc.py gen MODEL.txt OUT [T] [SEED]
    # 2. with this repository's Python (numpy + lupa):
    python lua_net/parity_dotabc.py check OUT

gen writes OUT/net.lua (bn2lua.py), OUT/frames.lua (T random-but-valid frames, default 330: the core's ring of 256
wraps) and OUT/ref.npz: the dotabc policy's heads and core state in float32. The core's matmuls, which the trainer
runs in bf16, are run in float32 here (jnp.bfloat16 swapped for float32 during the call), so the comparison is float32
against double. The cast heads (conditioned on one slot in JAX) are evaluated once per slot.

The frames follow the trainer's input rules: our hero in slot 0 and their hero in slot 1 with one kind column each;
our "seen" bit (unit 0 feature 12) zero, as the trainer's expansion writes it; modifiers from the training subset, their
kinds and features computed as dotabc.inputs does; the ability rows' KV columns, the hero rows and the unit-type rows
taken from dotabc's tables at the frame's KV set. The Lua side gets those looked-up rows directly (as luabot.lua does
from the model's companion tables).

check is lua_net/parity_check.py OUT: run_parity.lua in LuaJIT with the JIT off (lua_net/run_lua.py), max |JAX - Lua|
per head and for the core state; masks must agree exactly.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
U, NSLOT, KA, KMOD, NCELL = 16, 6, 27, 8, 64


def lua(v):
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (list, tuple, np.ndarray)):
        return "{" + ",".join(lua(x) for x in v) + "}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def gen(model: Path, out: Path, T: int, seed: int) -> None:
    import jax
    import jax.numpy as jnp
    import dotabc.models.policy  # noqa: F401  (wires dotabc's feature tables into dotapolicy)
    from dotabc.consts import NG, NF
    from dotabc.data import features as inputs
    from dotabc.training import export
    from dotabc.training.train import TrainArgs
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "bn2lua.py"), str(model), str(out / "net.lua")], check=True)
    inputs.set_subset(TrainArgs.mod_vocab)
    inputs.set_kv_sets(TrainArgs.kv_sets)
    pol, W, extra = export.load(model)
    assert "trope" in extra and "trms" in extra, "not a rotary-core model"
    assert int(extra["mod_bag"][0]) == 1, "the reference runs the modifier bag on unpacked inputs (mod_bag 1)"
    r = np.random.default_rng(seed)
    nab, Fi = pol.abemb[...].shape[0], pol.inv1.w[...].shape[0]
    keep = np.array(sorted(inputs.KEEP), np.int32)
    nks = len(inputs.KVS)
    ks = int(r.integers(0, nks))
    hid = (int(r.integers(1, inputs.HKV_S.shape[1])), int(r.integers(1, inputs.HKV_S.shape[1])))
    X = r.random((T, U, NF)).astype(np.float32)
    X[:, :, [0, 1, 2, 3, 4, 14]] = 0
    X[:, 0, 0] = 1; X[:, 1, 1] = 1
    kind = r.integers(0, 4, (T, U))
    for c, k in ((2, 0), (3, 1), (4, 2), (14, 3)):
        X[:, 2:, c] = np.where(kind[:, 2:] == k, 1.0, 0.0)
    X[:, :, 26] = np.where(X[:, :, 14] > 0.5, r.choice([0.9, 1.72], (T, U)), X[:, :, 26])  # a tower's base damage / 100
    X[:, :, 12] = r.random((T, U)) < 0.6
    X[:, 0, 12] = 0
    M = r.random((T, U)) < 0.6; M[:, 0] = True
    G = r.random((T, NG)).astype(np.float32)
    A = r.random((T, 12, KA)).astype(np.float32)
    o_ = 2 + NSLOT
    A[:, :, 1] = np.arange(12)[None] >= NSLOT
    for c, q in ((1, 0.8), (6, 0.6), (8, 0.15), (18, 0.2)):
        A[:, :, o_ + c] = r.random((T, 12)) < q
    AI = r.integers(1, nab, (T, 12)).astype(np.int32)
    AM = r.random((T, 12)) < 0.7
    MI = np.where(r.random((T, U, KMOD)) < 0.3, r.choice(keep, (T, U, KMOD)), 0).astype(np.int32)
    MR = np.where(r.random((T, U, KMOD)) < 0.2, -1, r.integers(0, 900, (T, U, KMOD))).astype(np.int32)
    MS = r.integers(0, 6, (T, U, KMOD)).astype(np.int32)
    INV = r.random((T, 9, Fi)).astype(np.float32)
    OCC = r.random((T, 9)) < 0.5
    HI = np.array([[hid[0], hid[1], ks]], np.int32)
    # the looked-up rows the Lua side gets (dotabc's own functions)
    kvc = np.asarray(inputs.kv_cols(A, AI, np, np.full(AI.shape, ks)), np.float64)        # [T, 12, nkv] (f16 values)
    KI = inputs.KIND[MI]
    MF = np.asarray(inputs.mod_features(MR, MS, np, KI), np.float64)                         # [T, U, KMOD, 3]
    hrow = [np.asarray(inputs.HKV_S[ks, h], np.float64) for h in hid]
    utab = [[]] + [np.asarray(inputs.UKV_S[ks, i], np.float64).tolist() for i in range(1, inputs.UKV_S.shape[1])]
    # the JAX forward, float32 throughout (the core's bf16 swapped for float32)
    j = lambda a: jnp.asarray(a)[None]
    abmod = (j(MI), j(MR), j(MS), j(A), j(AI), j(AM), j(np.zeros(T, np.int32)), jnp.asarray(HI))
    bf16 = jnp.bfloat16
    ref = {}
    try:
        jnp.bfloat16 = jnp.float32
        for s in range(NSLOT):
            o = pol(j(X), j(G), j(M), attn="einsum", with_core=True, inv=(j(INV), j(OCC)), abmod=abmod,
                    cast_slot=jnp.full((1, T), s, jnp.int32), layout="dense")
            o = jax.tree_util.tree_map(lambda a: np.asarray(a, np.float64)[0], o)
            if s == 0:
                ref.update(type=o[0], cell=o[1], target=o[2], chg=o[3][:, None], slot=o[4][0], core=o[5])
                ref["cast_unit"] = np.zeros((T, NSLOT, U)); ref["cast_cell"] = np.zeros((T, NSLOT, NCELL))
            ref["cast_unit"][:, s] = o[4][1]; ref["cast_cell"][:, s] = o[4][2]
    finally:
        jnp.bfloat16 = bf16
    np.savez(out / "ref.npz", **ref)
    L = [f"-- parity_dotabc.py: {T} frames (seed {seed})\n", "local utab = " + lua(utab) + "\n", "local F = {}\n"]
    for t in range(T):
        fr = dict(x=X[t].ravel().astype(np.float64).tolist(), m=[bool(b) for b in M[t]], g=G[t].astype(np.float64).tolist(),
                  inv=INV[t].ravel().astype(np.float64).tolist(), occ=[bool(b) for b in OCC[t]],
                  ab=A[t].ravel().astype(np.float64).tolist(), abid=[int(v) for v in AI[t]], am=[bool(b) for b in AM[t]],
                  mi=[int(v) for v in MI[t].ravel()], mk=[int(v) for v in KI[t].ravel()], mf=MF[t].ravel().tolist(),
                  hid=list(hid))
        body = ",".join(f"{k}={lua(v)}" for k, v in fr.items())
        body += ",abkv={" + ",".join(lua(kvc[t, k].tolist()) for k in range(12)) + "}"
        body += ",hrow={" + ",".join(lua(h.tolist()) for h in hrow) + "}"
        L.append(f"F[{t + 1}] = (function() return {{{body},utab=utab}} end)()\n")
    L.append("return F\n")
    (out / "frames.lua").write_text("".join(L))
    print(f"{out}: W {W}, {T} frames, KV set {inputs.KVS[ks]}, heroes {hid}")


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "gen":
        gen(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 330,
            int(sys.argv[5]) if len(sys.argv) > 5 else 105)
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        sys.path.insert(0, str(HERE))
        import parity_check
        sys.exit(parity_check.check(Path(sys.argv[2])))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
