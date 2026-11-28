-- run_parity.lua: botnet.lua on a frames file with a model file, one line per step on stdout (parity_dotabc.py and
-- parity_fixture.py read them). Globals set by the lines put before this file: BOTNETF (botnet.lua), NETF (the model
-- chunk, bn2lua.py), FRAMESF (frames), MODES (default {"sliding"}), INT8 (the int8 forward). now(): run_lua.py's clock
-- (a stock interpreter: os.clock).
now = now or os.clock
local botnet = dofile(BOTNETF or "luabot/rt/botnet.lua")
local t0 = now()
local wt = dofile(NETF)
local t1 = now()
local net = botnet.load(wt, INT8 and {int8 = true, int8_wide = true, int8_wm = 511} or nil)
local frames = dofile(FRAMESF)
local W = net.W
local NT = 16 + net.NR
print(string.format("LOAD weights %.3f s, %d-column layout, %s core", t1 - t0, net.NF, net.trope and "rotary" or "offset-bias"))
local function put(buf, a, n) for i = 1, n do buf[#buf + 1] = string.format("%.17g", a[i]) end end
for _, mode in ipairs(MODES or {"sliding"}) do
  local st = botnet.new_state(net, mode)
  local tot = 0
  for t = 1, #frames do
    local a = now()
    local o = botnet.step(net, st, frames[t])
    tot = tot + (now() - a)
    local b = {"STEP", mode, tostring(t - 1)}
    put(b, o.type, 6); put(b, o.cell, 64); put(b, o.target, NT); put(b, {o.chg or 0}, 1); put(b, o.slot, 6)
    put(b, o.cast_unit, 96); put(b, o.cast_cell, 384); put(b, st.carry, W); b[#b + 1] = tostring(st.tctx)
    print(table.concat(b, " "))
  end
  print(string.format("TIME %s %d steps %.3f ms/step", mode, #frames, tot / #frames * 1e3))
end
