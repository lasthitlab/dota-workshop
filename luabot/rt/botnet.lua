-- botnet.lua: the policy network's forward, one 0.1 s step (a filled frame -> every head's logits), in plain Lua 5.1
-- for Dota's VScript VM (a LuaJIT 2.1 interpreter with the JIT off; no jit, ffi, io or os). Doubles throughout.
-- Matrices are the weight file's [in][out] row-major flat arrays (1-based), applied as y = b; y += x[i] * row i (a zero
-- input skips its row: half the inputs after a relu).
--
--   local botnet = dofile("botnet.lua")
--   local net = botnet.load(weights [, {int8 = true}])  -- weights: lua_net/bn2lua.py's chunk
--   local st = botnet.new_state(net [, {crop = C, hist = H}])  -- per game (none: one context from the first step)
--   local out = botnet.step(net, st, frame [, t])      -- t: the step's index (default: the steps so far)
--
-- The layout is dota-bc-bot's (bn2lua.py checks the header and the layout meta): 45 unit columns, 78 globals (its
-- consts G_HP .. G_RUNE), 16 unit slots and 2 rune-spot targets, with the rotary core.
--
-- The temporal core: rotary ("trope", "trms"; "tattn" = [blocks, heads, band] the core's explicit metadata): each
-- step's query and new key rotated by the step's position in its context (GPT-NeoX halves, base trope[1]), RMSNorm
-- (eps 1e-5) for ln1 / ln2 / tln, linears without bias (the file has none), no offset table.
-- Any tensor name this file does not know is refused at load.
--
-- The core's context (new_state): {crop = C, hist = H} as training's crops: the steps are cut into loss windows
-- [w C, (w + 1) C), and a step of window w sees the steps from max(0, w C - H) (each window's context computed afresh
-- from there; H steps before a window starts, a second context runs alongside). The model file gives C (dota-bc-bot:
-- the "crop" meta, its data.LOSS) and H (the layout's history). Without opts one context runs from the first
-- step (the parity checks against a forward over one sequence).
--
-- frame (flat 1-based arrays; booleans as Lua booleans): x [16*NF] (unit k feature i at k*NF+i+1), m [16], g [NG],
-- inv [9*F] or {} (no items), occ [9], ab [12*27], abkv [12] (each an array, maybe empty), abid [12], am [12],
-- mi [16*8], mk [16*8], mf [16*24], hid [2], hrow [2] (arrays), utab (array of rows; utab[1] = unit type 0's row).
-- The abilities: each hero's present encodings max-pooled through abmax.o / abmax.t into our hero's / their seen
-- hero's token; the slot pointer over our available slots. The rune spot targets: target 17 .. 16 + NR,
-- q . k(remb).
-- A tower token's unit-type row: tier 2+ when its base damage is above net.tower_t2 (dota-bc-bot: the file's
-- "tower_t2", its KV set's split).
-- out: type [6], cell [64], target [16 + NR], chg (number or nil), slot [6], cast_unit [6*16] (slot j unit k at
-- j*16+k+1), cast_cell [6*64]; -1e9 = masked. st.carry: the core's output.
-- The out table and its arrays are reused by the next step (copy what you keep).

local M = {}

local MAXU, NTYPE, NCELL, HEADS = 16, 6, 64, 4   -- HEADS: the token mixer's pool heads
local NSLOT_AB, KA, KMOD = 6, 27, 8
local NA = 2 * NSLOT_AB
local NTOK = MAXU + 1
local exp, sqrt, cos, sin, floor, max = math.exp, math.sqrt, math.cos, math.sin, math.floor, math.max
local S_SLOTS = 9                  -- item slots
local LAYOUTS = {[45] = 78}        -- unit columns -> globals (dota-bc-bot)
local X_DMG = 26                   -- the base damage / 100 column (0-based)

local function zeros(n) local t = {} for i = 1, n do t[i] = 0 end return t end

-- a double rounded to float32, round to nearest even (normal range)
local frexp, ldexp = math.frexp, math.ldexp
local function fround(x)
  if x == 0 or x ~= x or x == math.huge or x == -math.huge then return x end
  local m, e = frexp(x)
  local s = m * 16777216
  local r = floor(s)
  local d = s - r
  if d > 0.5 or (d == 0.5 and r % 2 == 1) then r = r + 1 end
  return ldexp(r, e - 24)
end

-- int8 (botnet.load(wt, {int8 = true}): every matrix whose input is a hidden activation, nin >= W): weights per output
-- row symmetric int8 (scale max|w| / 127), the input vector per call int8 (scale absmax / 127), two output rows packed in
-- one double (P = q_o + q_{o+1} * 2^26 per input row): the packed sum is exact while each lane's |sum| < 2^25
-- (load checks sum_i |q_io| * 127 per row), unpacked hi = floor((s + 2^25) / 2^26), lo = s - hi * 2^26, rescaled.
local P26, P25 = 67108864, 33554432
local function lin8(L, x, xo, y, yo)
  local P, b, nin, nout, np, sw, acc, XM = L.p, L.b, L.nin, L.nout, L.np, L.sw, L.acc, L.xm
  local am = 0
  for i = xo + 1, xo + nin do local v = x[i]; if v < 0 then v = -v end; if v > am then am = v end end
  if am == 0 then for o = 1, nout do y[yo + o] = b[o] end return end
  local inv = XM / am
  for k = 1, np do acc[k] = 0 end
  local base = 0
  for i = 1, nin do
    local xi = x[xo + i]
    if xi ~= 0 then
      local q = floor(xi * inv + 0.5)
      if q ~= 0 then for k = 1, np do acc[k] = acc[k] + q * P[base + k] end end
    end
    base = base + np
  end
  local sx = am / XM
  for k = 1, np do
    local s = acc[k]
    local hi = floor((s + P25) / P26)
    local o = 2 * k - 1
    y[yo + o] = b[o] + (s - hi * P26) * sx * sw[o]
    if o < nout then y[yo + o + 1] = b[o + 1] + hi * sx * sw[o + 1] end
  end
end

local function quantize(L, wide, wm)
  wm = wm or 127
  local w, nin, nout = L.w, L.nin, L.nout
  local np = floor((nout + 1) / 2)
  local sw, q, P = {}, {}, {}
  local lane = 0
  for o = 1, nout do
    local m = 0
    for i = 0, nin - 1 do local v = w[i * nout + o]; if v < 0 then v = -v end; if v > m then m = v end end
    sw[o] = m > 0 and m / wm or 1
    local sum = 0
    for i = 0, nin - 1 do
      local v = floor(w[i * nout + o] / sw[o] + 0.5)
      q[i * nout + o] = v
      sum = sum + (v < 0 and -v or v) * 127
    end
    if sum > lane then lane = sum end
  end
  for i = 0, nin - 1 do
    for k = 1, np do
      local o = 2 * k - 1
      P[i * np + k] = q[i * nout + o] + (o < nout and q[i * nout + o + 1] or 0) * P26
    end
  end
  -- the input's integer range: 127 (int8), or wide: the largest the lane bound allows (sum_i |q_io| * xm < 2^25)
  local xm = 127
  if wide then xm = floor((P25 - 1) / (lane / 127)) end
  if xm < 1 then xm = 1 end
  L.p, L.np, L.sw, L.acc, L.lane, L.xm = P, np, sw, {}, lane, xm
  for k = 1, np do L.acc[k] = 0 end
  return lane < P25
end

-- y[yo+1 .. yo+nout] = x[xo+1 .. xo+nin] @ A + b   (A [nin][nout] row-major)
local function lin(L, x, xo, y, yo)
  if L.p then return lin8(L, x, xo, y, yo) end
  local A, b, nin, nout = L.w, L.b, L.nin, L.nout
  for o = 1, nout do y[yo + o] = b[o] end
  local base = -yo
  for i = 1, nin do
    local xi = x[xo + i]
    if xi ~= 0 then
      for o = yo + 1, yo + nout do y[o] = y[o] + xi * A[base + o] end
    end
    base = base + nout
  end
end

-- LayerNorm, gain only, eps 1e-5
local function ln(g, x, xo, y, yo, W)
  local mean, var = 0, 0
  for i = xo + 1, xo + W do mean = mean + x[i] end
  mean = mean / W
  for i = xo + 1, xo + W do local d = x[i] - mean; var = var + d * d end
  var = var / W
  local s = 1 / sqrt(var + 1e-5)
  for i = 1, W do y[yo + i] = g[i] * (x[xo + i] - mean) * s end
end

-- RMSNorm, gain only, eps 1e-5
local function rms(g, x, xo, y, yo, W)
  local ms = 0
  for i = xo + 1, xo + W do local v = x[i]; ms = ms + v * v end
  local s = 1 / sqrt(ms / W + 1e-5)
  for i = 1, W do y[yo + i] = g[i] * x[xo + i] * s end
end

local function relu_range(y, a, b) for i = a, b do if y[i] < 0 then y[i] = 0 end end end
local function silu_range(y, a, b) for i = a, b do local v = y[i]; y[i] = v / (1 + exp(-v)) end end

-- the tensor names this forward knows (N: a block index); anything else is refused
local KNOWN_LIN = {"tok1", "tok2", "glob", "pool", "type", "cell", "q", "k", "chg", "inv1", "inv2", "ab1", "ab1_kv", "ab2",
  "abmax.o", "abmax.t", "qs", "ks", "cs", "qu", "ku", "ccell", "mod.m1", "mod.m2", "hkv", "ukv"}
local KNOWN_PLAIN = {"abemb", "mod.emb", "mod.kemb", "hemb", "remb", "tattn", "tln", "trope", "trms", "self_mask",
  "type_logprior", "no_self_seen", "policy_version", "crop", "tower_t2", "fast10", "mod_bag", "view"}
local GDSQ_LIN = {"cin", "gx", "gc", "ff1", "ff2", "pkv", "po"}
local FAST10_LIN = {"w_pool", "lat.ff1", "lat.ff2", "u_ff1", "u_cin", "u_ff2", "u_gc"}
local FAST10_PLAIN = {"lat.mix_ln", "lat.mix_w", "lat.ff_ln", "lat.out_ln"}
local TATTN_LIN = {"qkv", "o", "ff1", "ff2"}
local function known_name(name)
  for _, n in ipairs(KNOWN_PLAIN) do if name == n then return true end end
  for _, n in ipairs(KNOWN_LIN) do if name == n .. ".w" or name == n .. ".b" then return true end end
  local l, rest = name:match("^layer(%d+)%.(.+)$")
  if l then
    if rest == "ln1" or rest == "pq" then return true end
    for _, n in ipairs(GDSQ_LIN) do if rest == n .. ".w" or rest == n .. ".b" then return true end end
    return false
  end
  l, rest = name:match("^fast10%.hop(%d+)%.(.+)$")
  if l then
    for _, n in ipairs(FAST10_PLAIN) do if rest == n then return true end end
    for _, n in ipairs(FAST10_LIN) do if rest == n .. ".w" or rest == n .. ".b" then return true end end
    return false
  end
  l, rest = name:match("^tattn(%d+)%.(.+)$")
  if l then
    if rest == "ln1" or rest == "ln2" or rest == "rel" then return true end
    for _, n in ipairs(TATTN_LIN) do if rest == n .. ".w" or rest == n .. ".b" then return true end end
  end
  return false
end

function M.load(wt, opts)
  local t, W = wt.t, wt.W
  local q8 = opts and opts.int8
  assert(W and W % HEADS == 0, "botnet: bad width")
  assert(wt.version == 3, "botnet: only version 3 weight files (the temporal attention core)")
  assert(LAYOUTS[wt.NF] == wt.NG and wt.layout, "botnet: not the 45 / 78 whole-game layout (bn2lua.py)")
  local unknown = {}
  for name, _ in pairs(t) do if not known_name(name) then unknown[#unknown + 1] = name end end
  if #unknown > 0 then
    table.sort(unknown)
    error("botnet: tensors this forward does not support: " .. table.concat(unknown, ", "))
  end
  local net_q8 = {}
  local function L(name, nin, nout, required)
    local w, b = t[name .. ".w"], t[name .. ".b"]
    if not w or not b then
      if required ~= false then error("botnet: no tensor " .. name .. ".w / .b") end
      return nil
    end
    nout = nout or #b
    nin = nin or #w / nout
    assert(#b == nout and #w == nin * nout, "botnet: " .. name .. " mis-sized")
    local r = {w = w, b = b, nin = nin, nout = nout, name = name}
    if q8 and nin >= W then
      if not quantize(r, opts.int8_wide, opts.int8_wm) then r.p = nil; net_q8[#net_q8 + 1] = name .. ": lane bound exceeded, kept double" end
      net_q8[#net_q8 + 1] = string.format("%s %dx%d lane %d (%.4f of 2^25) x range %d", name, nin, nout, r.lane, r.lane / P25, r.xm or 0)
    end
    return r
  end
  local function T(name)
    local v = t[name]
    if v == nil then error("botnet: no tensor " .. name) end
    return v
  end
  local net = {W = W, D = W / HEADS, t = t, q8 = net_q8, layout = wt.layout}
  local NFm, NGm = wt.NF, wt.NG
  net.NF, net.NG = NFm, NGm
  local f10 = t["fast10"]
  net.is_fast10 = f10 ~= nil
  if net.is_fast10 then
    net.f10_hops, net.f10_M = f10[1], f10[2]
    net.glob, net.tok1, net.tok2, net.pool = L("glob", NGm, W), L("tok1", NFm, W), nil, L("pool", (net.f10_M + 2) * W, W)
  else
    net.glob, net.tok1, net.tok2, net.pool = L("glob", NGm, W), L("tok1", NFm, W), L("tok2", W, W), L("pool", 2 * W, W)
  end
  net.tower_t2 = T("tower_t2")[1]
  net.crop = T("crop")[1]
  net.view = t["view"] and t["view"][1] or nil  -- the creep view radius the data was built with (absent: 1600)
  net.remb = T("remb")                  -- the rune spot targets' keys
  net.NR = #net.remb / W
  net.type, net.cell, net.q, net.k = L("type", W, NTYPE), L("cell", W, NCELL), L("q", W, W), L("k", W, W)
  net.chg = L("chg", W, 1, false)
  net.inv1, net.inv2 = L("inv1", nil, W, false), L("inv2", W, W, false)
  net.layers = {}
  if net.is_fast10 then
    net.f10 = {}
    local M = net.f10_M
    for l = 0, net.f10_hops - 1 do
      local p = "fast10.hop" .. l .. "."
      local u_ff1 = L(p .. "u_ff1", W, nil)
      local dp = u_ff1.nout
      net.f10[l + 1] = {
        w_pool = L(p .. "w_pool", W, M),
        mix_ln = T(p .. "lat.mix_ln"),
        mix_w = T(p .. "lat.mix_w"),
        ff_ln = T(p .. "lat.ff_ln"),
        ff1 = L(p .. "lat.ff1", W, 4 * W),
        ff2 = L(p .. "lat.ff2", 4 * W, W),
        out_ln = T(p .. "lat.out_ln"),
        u_ff1 = u_ff1,
        u_cin = L(p .. "u_cin", W, dp),
        u_ff2 = L(p .. "u_ff2", dp, W),
        u_gc = L(p .. "u_gc", W, W),
        dp = dp,
      }
    end
  else
    local nl = 0
    while t["layer" .. nl .. ".ln1"] do nl = nl + 1 end
    assert(nl > 0, "botnet: no token mixer layers")
    for l = 0, nl - 1 do
      local p = "layer" .. l .. "."
      net.layers[l + 1] = {ln1 = T(p .. "ln1"), pq = T(p .. "pq"), K = #T(p .. "pq") / W, pkv = L(p .. "pkv", W, 2 * W),
        po = L(p .. "po", nil, W), cin = L(p .. "cin", W, W), gc = L(p .. "gc", W, W), ff1 = L(p .. "ff1", W, 2 * W),
        ff2 = L(p .. "ff2", 2 * W, W), gx = L(p .. "gx", W, W)}
    end
  end
  local c = T("tattn")
  net.TL, net.TH, net.TWIN = c[1], c[2], c[3]
  assert(W % net.TH == 0 and (W / net.TH) % 2 == 0, "botnet: the core's head width")
  -- rotary RMSNorm core (dota-bc-bot)
  net.trope = t.trope and t.trope[1] or nil
  net.trms = t.trms ~= nil
  if not (net.trope ~= nil and net.trms) then
    error("botnet: the 45-column layout requires the rotary core (trope, trms)")
  end
  net.tl = {}
  for l = 0, net.TL - 1 do
    local p = "tattn" .. l .. "."
    local P = {ln1 = T(p .. "ln1"), ln2 = T(p .. "ln2")}
    for _, k in ipairs(TATTN_LIN) do
      local nin, nout = (k == "ff2" and 2 or 1) * W, (k == "qkv" and 3 or k == "ff1" and 2 or 1) * W
      if t[p .. k .. ".b"] then error("botnet: " .. p .. k .. ".b: the rotary core has no biases (re-export the model)") end
      t[p .. k .. ".b"] = zeros(nout)
      P[k] = L(p .. k, nin, nout)
    end
    if t[p .. "rel"] then error("botnet: " .. p .. "rel: the rotary core has no offset tables (re-export the model)") end
    net.tl[l + 1] = P
  end
  net.tln = T("tln")
  local Dh = W / net.TH
  net.rfreq = {}
  for i = 0, Dh / 2 - 1 do net.rfreq[i + 1] = fround(fround(net.trope) ^ (-2 * i / Dh)) end
  -- abilities: rows encoded, max-pooled per hero (abmax); modifiers; static KV rows; the cast heads
  net.abemb = T("abemb")
  net.nab = #net.abemb / W
  if net.is_fast10 then
    net.ab1 = L("ab1", nil, W)
    net.ab1_kv = L("ab1_kv", nil, W, false)
    net.ab2 = nil
  else
    net.ab1, net.ab2 = L("ab1", nil, W), L("ab2", W, W)
    net.ab1_kv = nil
  end
  net.amo, net.amt = L("abmax.o", W, W), L("abmax.t", W, W)
  if t["mod.emb"] then
    net.memb, net.nmod = t["mod.emb"], #t["mod.emb"] / W
    net.m1 = L("mod.m1", 3, W)
    if not net.is_fast10 then net.m2 = L("mod.m2", W, W) end
    -- fast10's bag: mod_bag 1 = relu (GPU / --expand device training), absent or 0 = linear (TPU / bit-set)
    net.mod_relu = net.is_fast10 and t["mod_bag"] ~= nil and t["mod_bag"][1] == 1
    net.kemb = t["mod.kemb"]
    net.nkind = net.kemb and #net.kemb / W or 0
  end
  if t.hemb then
    net.hemb, net.hkv, net.ukv = t.hemb, L("hkv", nil, W), L("ukv", nil, W)
  end
  net.qs, net.ks, net.cs, net.qu, net.ku = L("qs", W, W), L("ks", W, W), L("cs", W, W), L("qu", W, W), L("ku", W, W)
  net.ccell = L("ccell", W, NCELL)
  -- scratch buffers (one step at a time: the VM is single-threaded)
  local nt = NTOK
  net.nt = nt
  local Dh = W / net.TH
  local pool_n = net.is_fast10 and ((net.f10_M + 2) * W) or (2 * W)
  local f10_M = net.is_fast10 and net.f10_M or 1
  local f10_dp = (net.is_fast10 and net.f10[1].dp) or W
  net.buf = {h = zeros(nt * W), x = zeros(nt * W), kv = zeros(nt * 2 * W), tmp = zeros(nt * 2 * W), u = zeros(nt * W),
    g = zeros(nt * W), a = zeros(nt * W), ha = zeros(NA * W), ain = {}, msum = zeros(W), e = zeros(W), my = zeros(W),
    gl = zeros(NGm), o = zeros(4 * W), cs = zeros(W),
    ci = zeros(W), cg = zeros(W), att = zeros(nt), pooled = zeros(pool_n), s = zeros(W), y1 = zeros(W), y2 = zeros(W),
    ty = zeros(W), tx = zeros(W), tqkv = zeros(3 * W), to = zeros(W), tu = zeros(W), tf = zeros(2 * W), tatt = zeros(net.TWIN),
    trc = zeros(Dh / 2), trs = zeros(Dh / 2),
    q = zeros(W), key = zeros(MAXU * W), ku = zeros(MAXU * W), qsv = zeros(W), ksv = zeros(NSLOT_AB * W),
    csv = zeros(NSLOT_AB * W), cond = zeros(NSLOT_AB * W), qu = zeros(NSLOT_AB * W), m = {},
    gpre = zeros(W), mpo = zeros(W), mpt = zeros(W), mo = zeros(W), mt = zeros(W), x0 = zeros(NFm), rk = zeros(W),
    f10_lat = zeros(f10_M * W), f10_xn = zeros(f10_M * W), f10_ff = zeros(4 * W), f10_plog = zeros(MAXU * f10_M),
    f10_ucin = zeros(f10_dp), f10_uhid = zeros(f10_dp), f10_uout = zeros(W), f10_gate = zeros(W), mf3 = zeros(3)}
  net.out = {type = zeros(NTYPE), cell = zeros(NCELL), target = zeros(MAXU + net.NR),
    slot = zeros(NSLOT_AB), cast_unit = zeros(NSLOT_AB * MAXU), cast_cell = zeros(NSLOT_AB * NCELL)}
  return net
end

-- a context of the temporal core: its key / value rings (n: its steps so far)
local function tcache(net)
  local c = {k = {}, v = {}, pres = {}, n = 0}
  for l = 1, net.TL do c.k[l] = zeros(net.TWIN * net.W); c.v[l] = zeros(net.TWIN * net.W) end
  for j = 1, net.TWIN do c.pres[j] = false end
  return c
end
-- a game's state: the contexts by their first step, the core's output (carry), the steps so far (tn)
function M.new_state(net, opts)
  local st = {tn = 0, tctx = 0, carry = zeros(net.W), ctx = {}, starts = {},
              crop = opts and opts.crop or nil, hist = opts and opts.hist or 0}
  assert(st.crop == nil or (st.crop >= 1 and st.hist >= 0), "botnet: new_state crop >= 1, hist >= 0")
  return st
end

-- the temporal core's step on cache c: s [W] the pooled feature, out [W] = tln(y). A query attends to the present
-- steps of the last TWIN (and always to itself).
local function tattn_step(net, c, s, present, out)
  local W, TH, TWIN, B = net.W, net.TH, net.TWIN, net.buf
  local Dh = W / TH
  local half = Dh / 2
  local slot = c.n % TWIN            -- 0-based ring slot
  local n = c.n + 1; if n > TWIN then n = TWIN end
  local pres = c.pres
  local scale = 1 / sqrt(Dh)
  local y, x, qkv, o, u, f1, att = B.ty, B.tx, B.tqkv, B.to, B.tu, B.tf, B.tatt
  local norm = rms
  local rc, rs = B.trc, B.trs
  do  -- the angles at this step's position in the cache (double: the position grows past the window)
    local fr = net.rfreq
    for i = 1, half do local an = c.n * fr[i]; rc[i] = cos(an); rs[i] = sin(an) end
  end
  for i = 1, W do y[i] = s[i] end
  pres[slot + 1] = present
  for l = 1, net.TL do
    local P = net.tl[l]
    norm(P.ln1, y, 0, x, 0, W)
    lin(P.qkv, x, 0, qkv, 0)       -- (rotary core: the biases are zero, checked at load)
    for part = 0, 1 do
      for h = 0, TH - 1 do
        local z0 = part * W + h * Dh
        for i = 1, half do
          local a, b = qkv[z0 + i], qkv[z0 + half + i]
          qkv[z0 + i] = a * rc[i] - b * rs[i]
          qkv[z0 + half + i] = b * rc[i] + a * rs[i]
        end
      end
    end
    local tk, tv = c.k[l], c.v[l]
    local so = slot * W
    for i = 1, W do tk[so + i] = qkv[W + i]; tv[so + i] = qkv[2 * W + i] end
    for h = 0, TH - 1 do
      local qo, ho = h * Dh, h * Dh
      local best = -1e300
      for k = 0, n - 1 do
        local j = (slot - k + TWIN) % TWIN
        if k == 0 or pres[j + 1] then
          local ko = j * W + ho
          local a = 0
          for d = 1, Dh do a = a + qkv[qo + d] * tk[ko + d] end
          a = a * scale
          att[k + 1] = a
          if a > best then best = a end
        end
      end
      local sum = 0
      for k = 0, n - 1 do
        local j = (slot - k + TWIN) % TWIN
        if k == 0 or pres[j + 1] then local e = exp(att[k + 1] - best); att[k + 1] = e; sum = sum + e end
      end
      for d = 1, Dh do o[ho + d] = 0 end
      for k = 0, n - 1 do
        local j = (slot - k + TWIN) % TWIN
        if k == 0 or pres[j + 1] then
          local a, vo = att[k + 1] / sum, j * W + ho
          for d = 1, Dh do o[ho + d] = o[ho + d] + a * tv[vo + d] end
        end
      end
    end
    lin(P.o, o, 0, u, 0)
    for i = 1, W do y[i] = y[i] + u[i] end
    norm(P.ln2, y, 0, x, 0, W)
    lin(P.ff1, x, 0, f1, 0)
    relu_range(f1, 1, 2 * W)
    lin(P.ff2, f1, 0, u, 0)
    for i = 1, W do y[i] = y[i] + u[i] end
  end
  norm(net.tln, y, 0, out, 0, W)
  c.n = c.n + 1
end

-- step t of the core: the contexts that step t's window and the later ones read (first steps max(0, v C - H) <= t,
-- v from t's window w), each stepped on s; carry = window w's. Contexts no window reads any more are dropped.
local function tattn_core(net, st, s, present, t)
  local starts = st.starts
  local n = 0
  if st.crop == nil then
    n = 1; starts[1] = 0
  else
    local C, H = st.crop, st.hist
    local w = floor(t / C)
    for v = w, floor((t + H) / C) do
      local s0 = max(0, v * C - H)
      if n == 0 or s0 ~= starts[n] then n = n + 1; starts[n] = s0 end
    end
  end
  for i = #starts, n + 1, -1 do starts[i] = nil end
  local ctx, keep = st.ctx, {}
  for i = 1, n do
    local s0 = starts[i]
    local c = ctx[s0] or tcache(net)   -- (a new context at its first step; later only when a step was skipped)
    keep[s0] = c
    tattn_step(net, c, s, present, i == 1 and st.carry or net.buf.y2)
  end
  st.ctx = keep
  local c = keep[starts[1]]
  st.tctx = c.n < net.TWIN and c.n or net.TWIN
  st.tn = st.tn + 1
end

-- one token mixer layer on h's present tokens (m[t+1], t 0-based): each step's context = K learnt queries' attention
-- pool over its tokens; h += sigmoid(gx(x) + gc(cs)) * ff2(relu(ff1(x + cin(cs)))), x = ln1(h)
-- Fast10 O(N) interleaved multi-hop spatial encoder: [VPU-sum M-latent pool -> 4W latent MLP -> gated unit FFN] x L
local function fast10_spatial(net, h, m)
  local W, M, B = net.W, net.f10_M, net.buf
  local lat, xn, ff, plog = B.f10_lat, B.f10_xn, B.f10_ff, B.f10_plog
  local ucin, uhid, uout, gate, cs = B.f10_ucin, B.f10_uhid, B.f10_uout, B.f10_gate, B.cs
  -- Broadcast hg (h[1..W]) into all M latents
  for j = 0, M - 1 do
    local jo = j * W
    for i = 1, W do lat[jo + i] = h[i] end
  end
  for l = 1, net.f10_hops do
    local P = net.f10[l]
    local dp = P.dp
    -- 1. VPU-sum M-latent attention pool over present units
    local any = false
    for k = 0, MAXU - 1 do
      if m[k + 2] then
        any = true
        lin(P.w_pool, h, (1 + k) * W, plog, k * M)
      end
    end
    if any then
      for j = 0, M - 1 do
        local mx = -1e30
        for k = 0, MAXU - 1 do
          if m[k + 2] then
            local v = plog[k * M + j + 1]
            if v > mx then mx = v end
          end
        end
        local s = 0
        for k = 0, MAXU - 1 do
          if m[k + 2] then
            local e = exp(plog[k * M + j + 1] - mx)
            plog[k * M + j + 1] = e
            s = s + e
          end
        end
        local invs = 1 / s
        local jo = j * W
        for k = 0, MAXU - 1 do
          if m[k + 2] then
            local w = plog[k * M + j + 1] * invs
            local ho = (1 + k) * W
            for i = 1, W do lat[jo + i] = lat[jo + i] + w * h[ho + i] end
          end
        end
      end
    end
    -- 2. Fast10LatentBlock: RMSNorm -> cross-latent mix -> residual -> RMSNorm -> 4W SiLU FFN -> residual -> RMSNorm
    for j = 0, M - 1 do rms(P.mix_ln, lat, j * W, xn, j * W, W) end
    local mw = P.mix_w
    for j = 0, M - 1 do
      local jo = j * W
      for i = 0, M - 1 do
        local wij = mw[i * M + j + 1]
        local io = i * W
        for d = 1, W do lat[jo + d] = lat[jo + d] + xn[io + d] * wij end
      end
    end
    for j = 0, M - 1 do
      local jo = j * W
      rms(P.ff_ln, lat, jo, xn, jo, W)
      lin(P.ff1, xn, jo, ff, 0)
      silu_range(ff, 1, 4 * W)
      lin(P.ff2, ff, 0, uout, 0)
      for d = 1, W do lat[jo + d] = lat[jo + d] + uout[d] end
      rms(P.out_ln, lat, jo, xn, jo, W)
      for d = 1, W do lat[jo + d] = xn[jo + d] end
    end
    -- 3. Context-gated per-unit bottleneck FFN
    local invM = 1 / M
    for d = 1, W do
      local s = 0
      for j = 0, M - 1 do s = s + lat[j * W + d] end
      cs[d] = s * invM
    end
    lin(P.u_cin, cs, 0, ucin, 0)
    lin(P.u_gc, cs, 0, gate, 0)
    for d = 1, W do gate[d] = 1 / (1 + exp(-gate[d])) end
    for k = 0, MAXU - 1 do
      if m[k + 2] then
        local ho = (1 + k) * W
        lin(P.u_ff1, h, ho, uhid, 0)
        for d = 1, dp do
          local v = uhid[d] + ucin[d]
          uhid[d] = v / (1 + exp(-v))
        end
        lin(P.u_ff2, uhid, 0, uout, 0)
        for d = 1, W do h[ho + d] = h[ho + d] + gate[d] * uout[d] end
      end
    end
  end
  return lat
end

local function gdsq(net, P, h, m, nt)
  local W, D, B = net.W, net.D, net.buf
  local x, kv, o, att, cs, ci, cg, a, f1, u, g = B.x, B.kv, B.o, B.att, B.cs, B.ci, B.cg, B.a, B.tmp, B.u, B.g
  for t = 0, nt - 1 do
    if m[t + 1] then
      ln(P.ln1, h, t * W, x, t * W, W)
      lin(P.pkv, x, t * W, kv, t * 2 * W)
    end
  end
  local pq, K = P.pq, P.K
  local scale = 1 / sqrt(D)
  for q = 0, K - 1 do
    for hh = 0, HEADS - 1 do
      local qo = q * W + hh * D
      local best = -1e300
      for j = 0, nt - 1 do
        if m[j + 1] then
          local ko, s_ = j * 2 * W + hh * D, 0
          for d = 1, D do s_ = s_ + pq[qo + d] * kv[ko + d] end
          s_ = s_ * scale
          att[j + 1] = s_
          if s_ > best then best = s_ end
        end
      end
      local sum = 0
      for j = 0, nt - 1 do if m[j + 1] then local e = exp(att[j + 1] - best); att[j + 1] = e; sum = sum + e end end
      for d = 1, D do o[qo + d] = 0 end
      for j = 0, nt - 1 do
        if m[j + 1] then
          local w_, vo = att[j + 1] / sum, j * 2 * W + W + hh * D
          for d = 1, D do o[qo + d] = o[qo + d] + w_ * kv[vo + d] end
        end
      end
    end
  end
  lin(P.po, o, 0, cs, 0)
  lin(P.cin, cs, 0, ci, 0)
  lin(P.gc, cs, 0, cg, 0)
  for t = 0, nt - 1 do
    if m[t + 1] then
      local to = t * W
      for i = 1, W do a[i] = x[to + i] + ci[i] end
      lin(P.ff1, a, 0, f1, 0)
      relu_range(f1, 1, 2 * W)
      lin(P.ff2, f1, 0, u, 0)
      lin(P.gx, x, to, g, 0)
      for i = 1, W do h[to + i] = h[to + i] + u[i] / (1 + exp(-(g[i] + cg[i]))) end
    end
  end
end

function M.step(net, st, f, t)
  local W, B, out = net.W, net.buf, net.out
  local nt = net.nt
  local h, m, tmp = B.h, B.m, B.tmp
  local P = M.prof  -- optional {clock = fn, embed =, mixer =, core =, heads =}: seconds summed per part
  local c0 = P and P.clock()
  for i = 1, nt * W do h[i] = 0 end
  for t = 1, nt do m[t] = false end
  m[1] = true
  -- the global token
  local g = B.gl
  local NFm = net.NF
  local xdmg = X_DMG + 1
  for i = 1, net.NG do g[i] = f.g[i] end
  lin(net.glob, g, 0, h, 0)
  if net.inv1 and f.inv and #f.inv > 0 then
    local F = net.inv1.nin
    local a1, a2 = B.y1, B.y2
    for k = 0, S_SLOTS - 1 do
      if f.occ[k + 1] then
        lin(net.inv1, f.inv, k * F, a1, 0)
        relu_range(a1, 1, W)
        lin(net.inv2, a1, 0, a2, 0)
        for i = 1, W do h[i] = h[i] + a2[i] end
      end
    end
  end
  relu_range(h, 1, W)
  -- the ability rows' encodings ha [NA x W] (absent 0)
  local ha = B.ha
  for i = 1, NA * W do ha[i] = 0 end
  if net.is_fast10 then
    local emb, nab, ain = net.abemb, net.nab, B.ain
    local ka_kv = net.ab1_kv and net.ab1_kv.nin or 0
    for k = 0, NA - 1 do
      if f.am[k + 1] then
        local ko = k * W
        lin(net.ab1, f.ab, k * KA, ha, ko)
        if net.ab1_kv then
          local kv = f.abkv[k + 1]
          for i = 1, ka_kv do local v = kv and kv[i]; ain[i] = v or 0 end
          lin(net.ab1_kv, ain, 0, tmp, 0)
          for i = 1, W do ha[ko + i] = ha[ko + i] + tmp[i] end
        end
        local id = f.abid[k + 1]
        if not (id >= 0 and id < nab) then id = 0 end
        local eo = id * W
        for i = 1, W do local v = ha[ko + i] + emb[eo + i]; ha[ko + i] = v > 0 and v or 0 end
      end
    end
  else
    local ka, emb, nab, ain = net.ab1.nin, net.abemb, net.nab, B.ain
    for k = 0, NA - 1 do
      if f.am[k + 1] then
        local kv = f.abkv[k + 1]
        for i = 1, ka do
          if i <= KA then ain[i] = f.ab[k * KA + i]
          else local v = kv and kv[i - KA]; ain[i] = v or 0 end
        end
        lin(net.ab1, ain, 0, tmp, 0)
        relu_range(tmp, 1, W)
        lin(net.ab2, tmp, 0, ha, k * W)
        local id = f.abid[k + 1]
        if not (id >= 0 and id < nab) then id = 0 end
        local eo, ko = id * W, k * W
        for i = 1, W do local v = ha[ko + i] + emb[eo + i]; ha[ko + i] = v > 0 and v or 0 end
      end
    end
  end
  -- each hero's present encodings' max (ha >= 0; none: 0) through abmax.o / abmax.t
  local mo, mt = B.mo, B.mt
  do
    local po, pt = B.mpo, B.mpt
    for i = 1, W do po[i] = 0; pt[i] = 0 end
    for k = 0, NA - 1 do
      if f.am[k + 1] then
        local d, ko = k < NSLOT_AB and po or pt, k * W
        for i = 1, W do local v = ha[ko + i]; if v > d[i] then d[i] = v end end
      end
    end
    lin(net.amo, po, 0, mo, 0)
    lin(net.amt, pt, 0, mt, 0)
  end
  -- the unit tokens (present ones only: an absent token's row is never read)
  local x, fm = f.x, f.m
  local mods, kvs = net.memb ~= nil, net.hemb ~= nil
  local msum, e, my = B.msum, B.e, B.my
  local hy = B.y1
  for k = 0, MAXU - 1 do
    if fm[k + 1] then
      m[k + 2] = true
      local ho, xo = (1 + k) * W, k * NFm
      if net.is_fast10 then
        lin(net.tok1, x, xo, h, ho)
        if mods and net.mod_relu then  -- relu bag: tok1(x) + relu(sum_{j: id>0} emb[id_j] + m1(sum_j mf_j))
          local mf3, memb, nmod = B.mf3, net.memb, net.nmod
          mf3[1], mf3[2], mf3[3] = 0, 0, 0
          for i = 1, W do msum[i] = 0 end
          for j = 0, KMOD - 1 do
            local id = f.mi[k * KMOD + j + 1]
            if id > 0 and id < nmod then
              local fo = (k * KMOD + j) * 3
              mf3[1] = mf3[1] + f.mf[fo + 1]
              mf3[2] = mf3[2] + f.mf[fo + 2]
              mf3[3] = mf3[3] + f.mf[fo + 3]
              local eo = id * W
              for i = 1, W do msum[i] = msum[i] + memb[eo + i] end
            end
          end
          lin(net.m1, mf3, 0, e, 0)
          for i = 1, W do local v = msum[i] + e[i]; if v > 0 then h[ho + i] = h[ho + i] + v end end
        elseif mods then  -- TPU-exact fused bag-of-modifiers: tok1(x) + m1(sum_j mf_j) + sum_{unique id>0} emb[id]
          local mf3, memb, nmod = B.mf3, net.memb, net.nmod
          mf3[1], mf3[2], mf3[3] = 0, 0, 0
          local seen_mod = {}
          for j = 0, KMOD - 1 do
            local id = f.mi[k * KMOD + j + 1]
            if id > 0 and id < nmod then
              local fo = (k * KMOD + j) * 3
              mf3[1] = mf3[1] + f.mf[fo + 1]
              mf3[2] = mf3[2] + f.mf[fo + 2]
              mf3[3] = mf3[3] + f.mf[fo + 3]
              if not seen_mod[id] then
                seen_mod[id] = true
                local eo = id * W
                for i = 1, W do h[ho + i] = h[ho + i] + memb[eo + i] end
              end
            end
          end
          lin(net.m1, mf3, 0, e, 0)
          for i = 1, W do h[ho + i] = h[ho + i] + e[i] end
        end
        if kvs then
          local is_our = x[xo + 1] > 0.5
          local is_thr = (not is_our) and (x[xo + 2] > 0.5) and (x[xo + 13] > 0.5)
          local hs = is_our and 0 or (is_thr and 1 or -1)
          local he = net.hemb
          if hs >= 0 then
            local hid = f.hid[hs + 1]
            if hid > 0 and (hid + 1) * W <= #he then
              local row = f.hrow[hs + 1]
              assert(#row == net.hkv.nin, "botnet: hrow width")
              lin(net.hkv, row, 0, hy, 0)
              local eo = hid * W
              for i = 1, W do h[ho + i] = h[ho + i] + hy[i] + he[eo + i] end
            end
          end
          local ut
          if x[xo + 15] > 0.5 then ut = x[xo + xdmg] * 100 > net.tower_t2 and 2 or 1
          elseif x[xo + 3] > 0.5 then ut = 3 elseif x[xo + 4] > 0.5 then ut = 4 elseif x[xo + 5] > 0.5 then ut = 5 else ut = 0 end
          local utab = f.utab
          if ut > 0 and utab and ut < #utab then
            local row = utab[ut + 1]
            assert(#row == net.ukv.nin, "botnet: utab row width")
            lin(net.ukv, row, 0, hy, 0)
            for i = 1, W do h[ho + i] = h[ho + i] + hy[i] end
          end
        end
        if x[xo + 1] > 0.5 then for i = 1, W do h[ho + i] = h[ho + i] + mo[i] end
        elseif x[xo + 2] > 0.5 and x[xo + 13] > 0.5 then for i = 1, W do h[ho + i] = h[ho + i] + mt[i] end end
        relu_range(h, ho + 1, ho + W)
      else
        lin(net.tok1, x, xo, tmp, 0)
        relu_range(tmp, 1, W)
        lin(net.tok2, tmp, 0, h, ho)
        if mods then  -- m2(sum_j relu(emb[id] + m1(features) [+ kemb[kind]]))
          for i = 1, W do msum[i] = 0 end
          local memb, nmod, kemb, nkind = net.memb, net.nmod, net.kemb, net.nkind
          for j = 0, KMOD - 1 do
            local id = f.mi[k * KMOD + j + 1]
            if id > 0 and id < nmod then
              lin(net.m1, f.mf, (k * KMOD + j) * 3, e, 0)
              if kemb then
                local kd = f.mk[k * KMOD + j + 1]
                if not (kd >= 0 and kd < nkind) then kd = 0 end
                local ko = kd * W
                for i = 1, W do e[i] = e[i] + kemb[ko + i] end
              end
              local eo = id * W
              for i = 1, W do local v = e[i] + memb[eo + i]; if v > 0 then msum[i] = msum[i] + v end end
            end
          end
          lin(net.m2, msum, 0, my, 0)
          for i = 1, W do h[ho + i] = h[ho + i] + my[i] end
        end
        if kvs then  -- its hero's KV row and id embedding, its unit type's row
          local hs = x[xo + 1] > 0.5 and 0 or (x[xo + 2] > 0.5 and 1 or -1)
          local he = net.hemb
          if hs >= 0 then
            local hid = f.hid[hs + 1]
            if hid > 0 and (hid + 1) * W <= #he then
              local row = f.hrow[hs + 1]
              assert(#row == net.hkv.nin, "botnet: hrow width")
              lin(net.hkv, row, 0, hy, 0)
              local eo = hid * W
              for i = 1, W do h[ho + i] = h[ho + i] + hy[i] + he[eo + i] end
            end
          end
          local ut  -- 1 tier-1 tower, 2 tier 2+ (base damage above net.tower_t2), 3 melee, 4 ranged, 5 siege creep, 0 other
          if x[xo + 15] > 0.5 then ut = x[xo + xdmg] * 100 > net.tower_t2 and 2 or 1
          elseif x[xo + 3] > 0.5 then ut = 3 elseif x[xo + 4] > 0.5 then ut = 4 elseif x[xo + 5] > 0.5 then ut = 5 else ut = 0 end
          local utab = f.utab
          if ut > 0 and utab and ut < #utab then
            local row = utab[ut + 1]
            assert(#row == net.ukv.nin, "botnet: utab row width")
            lin(net.ukv, row, 0, hy, 0)
            for i = 1, W do h[ho + i] = h[ho + i] + hy[i] end
          end
        end
        -- ours; theirs into their hero's row seen this step (x[1], x[12])
        if x[xo + 1] > 0.5 then for i = 1, W do h[ho + i] = h[ho + i] + mo[i] end end
        if x[xo + 2] > 0.5 and x[xo + 13] > 0.5 then for i = 1, W do h[ho + i] = h[ho + i] + mt[i] end end
        relu_range(h, ho + 1, ho + W)
      end
    end
  end
  local c1 = P and P.clock()
  local f10_lat
  if net.is_fast10 then
    f10_lat = fast10_spatial(net, h, m)
  else
    for l = 1, #net.layers do gdsq(net, net.layers[l], h, m, nt) end
  end
  local c2 = P and P.clock()
  -- (absent rows: never written, still 0)
  -- pool: the global token and the max over the present units (none: 0) [+ M latents for fast10]
  local pooled, s = B.pooled, B.s
  for i = 1, W do pooled[i] = h[i]; pooled[W + i] = -1e9 end
  local any = false
  for k = 1, MAXU do
    if m[k + 1] then
      any = true
      local ho = k * W
      for i = 1, W do local v = h[ho + i]; if v > pooled[W + i] then pooled[W + i] = v end end
    end
  end
  if not any then for i = 1, W do pooled[W + i] = 0 end end
  if net.is_fast10 then
    local mw = net.f10_M * W
    for i = 1, mw do pooled[2 * W + i] = f10_lat[i] end
  end
  lin(net.pool, pooled, 0, s, 0)
  relu_range(s, 1, W)
  tattn_core(net, st, s, any, t or st.tn)
  local carry = st.carry
  local c3 = P and P.clock()
  -- the heads
  lin(net.type, carry, 0, out.type, 0)
  lin(net.cell, carry, 0, out.cell, 0)
  if net.chg then local c1_ = {0}; lin(net.chg, carry, 0, c1_, 0); out.chg = c1_[1] else out.chg = nil end
  local q, key = B.q, B.key
  lin(net.q, carry, 0, q, 0)
  local rW = 1 / sqrt(W)
  for k = 0, MAXU - 1 do
    if m[k + 2] then
      local ko = k * W
      lin(net.k, h, (1 + k) * W, key, ko)
      local a = 0
      for i = 1, W do a = a + q[i] * key[ko + i] end
      out.target[k + 1] = a / sqrt(W)
    else
      out.target[k + 1] = -1e9
    end
  end
  do  -- the rune spot targets after the units, q . k(remb[r])
    local re, rk = net.remb, B.rk
    for r = 0, net.NR - 1 do
      lin(net.k, re, r * W, rk, 0)
      local a = 0
      for i = 1, W do a = a + q[i] * rk[i] end
      out.target[MAXU + r + 1] = a / sqrt(W)
    end
  end
  do  -- the cast heads: a pointer over our ability slots, per slot a unit pointer and a cell
    local ku, qs, ks, cs, cond, qu = B.ku, B.qsv, B.ksv, B.csv, B.cond, B.qu
    for k = 0, MAXU - 1 do if m[k + 2] then lin(net.ku, h, (1 + k) * W, ku, k * W) end end
    lin(net.qs, carry, 0, qs, 0)
    local ab = f.ab
    for j = 0, NSLOT_AB - 1 do
      -- our available slots: present, learnt, castable, not hidden, not PASSIVE
      local r = j * KA + 2 + NSLOT_AB
      local on = f.am[j + 1] and ab[r + 2] > 0.5 and ab[r + 7] > 0.5 and ab[r + 9] < 0.5 and ab[r + 19] < 0.5
      lin(net.cs, ha, j * W, cs, j * W)
      for i = 1, W do cond[j * W + i] = carry[i] + cs[j * W + i] end
      lin(net.qu, cond, j * W, qu, j * W)
      lin(net.ccell, cond, j * W, out.cast_cell, j * NCELL)
      if on then
        lin(net.ks, ha, j * W, ks, j * W)
        local a = 0
        for i = 1, W do a = a + qs[i] * ks[j * W + i] end
        out.slot[j + 1] = a * rW
      else
        out.slot[j + 1] = -1e9
      end
      for k = 0, MAXU - 1 do
        if m[k + 2] then
          local a, qo, ko = 0, j * W, k * W
          for i = 1, W do a = a + qu[qo + i] * ku[ko + i] end
          out.cast_unit[j * MAXU + k + 1] = a * rW
        else
          out.cast_unit[j * MAXU + k + 1] = -1e9
        end
      end
    end
  end
  if P then
    local c4 = P.clock()
    P.embed = (P.embed or 0) + c1 - c0; P.mixer = (P.mixer or 0) + c2 - c1
    P.core = (P.core or 0) + c3 - c2; P.heads = (P.heads or 0) + c4 - c3
  end
  return out
end

M.lin, M.ln, M.rms, M.quantize, M.fround = lin, ln, rms, quantize, fround  -- (for timing, tests)
return M
