-- rng_test.lua: rng.lua's streams, printed line for line as rng_ref.txt holds libc++'s (run by rng_test.py; RT is the
-- folder of rng.lua)
local R = dofile(RT .. "/rng.lua")
local function u64str(h, l)  -- decimal of hi * 2^32 + lo
  local d = {}
  local v = {math.floor(h / 65536), h % 65536, math.floor(l / 65536), l % 65536}
  local s = ""
  while v[1] + v[2] + v[3] + v[4] > 0 do
    local r = 0
    for i = 1, 4 do local c = r * 65536 + v[i]; v[i] = math.floor(c / 10); r = c % 10 end
    s = tostring(r) .. s
  end
  return s == "" and "0" or s
end
local r = R.mt32({10, 2, 0, 7})
local r2 = R.mt32({10, 2, 0, 7})
for i = 1, 5 do print(string.format("raw32 %d", R.next32(r2))) end
local P = {{1, 2, 3}, {0, 0, 1, 0}, {0.5, 0, 0}, {0, 0, 0}, {math.exp(-1.0), math.exp(-3.0), 1, 0.001, 0, 2}}
for t = 0, 2999 do
  local p = P[t % #P + 1]
  if t % 7 == 3 then print(string.format("u %.17g", R.uniform(r)))
  else print(string.format("d %d", R.discrete(r, p, #p))) end
end
local q2 = R.mt64(79)
for i = 1, 5 do print("raw64 " .. u64str(R.next64(q2))) end
local q = R.mt64(79)
for t = 0, 1999 do
  local p = P[t % #P + 1]
  print(string.format("d64 %d", R.discrete(q, p, #p)))
end
