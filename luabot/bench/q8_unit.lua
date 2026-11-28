-- q8_unit.lua: the int8 lin against the double lin on random matrices, and the int8 product against an exact integer
-- reference: max errors and the accumulator's use of the 2^25 lane bound. From luabot/: python ../lua_net/run_lua.py bench/q8_unit.lua
local botnet = dofile("rt/botnet.lua")
math.randomseed(1)
for _, d in ipairs({{64, 64}, {128, 64}, {64, 128}, {64, 6}, {64, 1}, {192, 384}}) do
  local nin, nout = d[1], d[2]
  local w, b = {}, {}
  for i = 1, nin * nout do w[i] = (math.random() - 0.5) * 0.3 end
  for o = 1, nout do b[o] = 0 end
  local x = {}
  for i = 1, nin do x[i] = math.random() < 0.5 and 0 or (math.random() - 0.3) * 2 end
  local Ld = {w = w, b = b, nin = nin, nout = nout}
  local Lq = {w = w, b = b, nin = nin, nout = nout}
  botnet.quantize(Lq)
  local y1, y2 = {}, {}
  botnet.lin(Ld, x, 0, y1, 0); botnet.lin(Lq, x, 0, y2, 0)
  -- exact integer reference of the int8 product
  local am = 0 for i = 1, nin do am = math.max(am, math.abs(x[i])) end
  local merr, rel = 0, 0
  for o = 1, nout do
    local s = 0
    for i = 1, nin do
      local q = math.floor(w[(i - 1) * nout + o] / Lq.sw[o] + 0.5)
      local xq = x[i] ~= 0 and math.floor(x[i] * 127 / am + 0.5) or 0
      s = s + q * xq
    end
    local ref = b[o] + s * (am / 127) * Lq.sw[o]
    merr = math.max(merr, math.abs(ref - y2[o]))
    rel = math.max(rel, math.abs(y1[o] - y2[o]))
  end
  print(string.format("%dx%d: |int8 - exact int ref| %.3g, |int8 - double| %.3g, lane %.4f of 2^25", nin, nout, merr, rel, Lq.lane / 33554432))
end
