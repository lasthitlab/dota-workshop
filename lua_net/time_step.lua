-- time_step.lua: botnet.step's milliseconds per step on a model and a frames file (parity_check.py's directory
-- format), one context: by window fill (steps 1-10, 141-150, 291-300, 301-end), and the parts at a full window
-- (embed: globals / items / ability and unit tokens; mixer; core: pool + the temporal attention; heads). Globals set
-- by the lines put before this file (time_step.py): BOTNETF, NETF, FRAMESF, INT8. now(): run_lua.py's clock.
now = now or os.clock
local botnet = dofile(BOTNETF)
local net = botnet.load(dofile(NETF), INT8 and {int8 = true, int8_wide = true, int8_wm = 511} or nil)
local frames = dofile(FRAMESF)
assert(#frames > 300, "time_step.lua: needs more than 300 frames (the core's window fills)")
local st = botnet.new_state(net)  -- (one context from the first frame)
local T = {}
for t = 1, #frames do
  local a = now(); botnet.step(net, st, frames[t]); T[t] = now() - a
end
local function mean(a, b) local s = 0 for t = a, b do s = s + T[t] end return s / (b - a + 1) * 1e3 end
print(string.format("W %d NF %d %s%s: steps 1-10 %.2f ms, 141-150 %.2f ms, 291-300 %.2f ms, 301-%d %.2f ms", net.W, net.NF,
  net.trope and "rotary" or "offset-bias", INT8 and " int8" or "", mean(1, 10), mean(141, 150), mean(291, 300), #frames,
  mean(301, #frames)))
botnet.prof = {clock = now, embed = 0, mixer = 0, core = 0, heads = 0}
local n = 0
for r = 1, 3 do for t = 301, #frames do botnet.step(net, st, frames[t]); n = n + 1 end end
local P = botnet.prof
botnet.prof = nil
print(string.format("  parts at a full window (%d steps, ms/step): embed %.2f, mixer %.2f, core %.2f, heads %.2f; total %.2f",
  n, P.embed / n * 1e3, P.mixer / n * 1e3, P.core / n * 1e3, P.heads / n * 1e3, (P.embed + P.mixer + P.core + P.heads) / n * 1e3))
