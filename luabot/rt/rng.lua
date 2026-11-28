-- rng.lua: the bot's random streams in Lua 5.1 + the `bit` library (Dota's bot VM has it), bit-exact with LLVM
-- libc++'s std::seed_seq, std::mt19937, std::mt19937_64, std::generate_canonical<double, 53>,
-- std::uniform_real_distribution<double>(0, 1) and std::discrete_distribution<int> (libc++'s: n - 1 normalised partial
-- sums, upper_bound), so a reference implementation in C++ draws the same numbers (test/rng_ref.txt). The game's own random stream (RandomInt, RandomFloat) is never
-- touched. Numbers: a uint32 is a Lua number in [0, 2^32); a uint64 is a pair {hi, lo} of those.
local bit = bit
local band, bor, bxor, rshift, lshift = bit.band, bit.bor, bit.bxor, bit.rshift, bit.lshift
local floor = math.floor
local M = {}

local T32 = 4294967296
local function u32(x) return x % T32 end         -- a bit op's signed result -> [0, 2^32)
-- (a * b) mod 2^32 for a, b in [0, 2^32): split a in 16-bit halves (each product < 2^48, exact)
local function mul32(a, b)
  local ah, al = floor(a / 65536), a % 65536
  return ((ah * b) % 65536 * 65536 + al * b) % T32
end
M.mul32 = mul32

-- std::seed_seq{v...}.generate into n uint32 words (the standard's algorithm)
function M.seed_seq(v, n)
  local b = {}
  for i = 0, n - 1 do b[i] = 0x8b8b8b8b end
  local s = #v
  local t = n >= 623 and 11 or n >= 68 and 7 or n >= 39 and 5 or n >= 7 and 3 or floor((n - 1) / 2)
  local p = floor((n - t) / 2)
  local q = p + t
  local m = math.max(s + 1, n)
  local function T(x) return u32(bxor(x, rshift(x, 27))) end
  for k = 0, m - 1 do
    local r1 = mul32(1664525, T(u32(bxor(bxor(b[k % n], b[(k + p) % n]), b[(k - 1 + n) % n]))))
    local r2
    if k == 0 then r2 = (r1 + s) % T32
    elseif k <= s then r2 = (r1 + k % n + (v[k] % T32)) % T32
    else r2 = (r1 + k % n) % T32 end
    b[(k + p) % n] = (b[(k + p) % n] + r1) % T32
    b[(k + q) % n] = (b[(k + q) % n] + r2) % T32
    b[k % n] = r2
  end
  for k = m, m + n - 1 do
    local r3 = mul32(1566083941, T((b[k % n] + b[(k + p) % n] + b[(k - 1 + n) % n]) % T32))
    local r4 = (r3 - k % n) % T32
    b[(k + p) % n] = u32(bxor(b[(k + p) % n], r3))
    b[(k + q) % n] = u32(bxor(b[(k + q) % n], r4))
    b[k % n] = r4
  end
  return b
end

-- std::mt19937 seeded from a seed_seq of the values v (mersenne_twister_engine::seed(Sseq&))
function M.mt32(v)
  local n = 624
  local w = M.seed_seq(v, n)
  local x = {}
  for i = 0, n - 1 do x[i] = w[i] end
  -- (all-zero check: the state's top bit of x[0] and the rest; impossible in practice but standard)
  local zero = band(x[0], 0x80000000) == 0
  if zero then for i = 1, n - 1 do if x[i] ~= 0 then zero = false break end end end
  if zero then x[0] = 0x80000000 end
  return {x = x, i = n}
end

local function twist32(g)
  local x = g.x
  for i = 0, 623 do
    local y = bor(band(x[i], 0x80000000), band(x[(i + 1) % 624], 0x7fffffff))
    local v = bxor(x[(i + 397) % 624], rshift(y, 1))
    if band(y, 1) ~= 0 then v = bxor(v, 0x9908b0df) end
    x[i] = u32(v)
  end
  g.i = 0
end

function M.next32(g)
  if g.i >= 624 then twist32(g) end
  local y = g.x[g.i]
  g.i = g.i + 1
  y = bxor(y, rshift(y, 11))
  y = bxor(y, band(lshift(y, 7), 0x9d2c5680))
  y = bxor(y, band(lshift(y, 15), 0xefc60000))
  y = bxor(y, rshift(y, 18))
  return u32(y)
end

-- ---- uint64 as {hi, lo} ----
local function mul32full(a, b)  -- a * b (uint32s) as hi, lo uint32 (exact: 16-bit pieces)
  local ah, al = floor(a / 65536), a % 65536
  local bh, bl = floor(b / 65536), b % 65536
  local ll, lh, hl, hh = al * bl, al * bh, ah * bl, ah * bh
  local mid = lh + hl  -- < 2^33
  local lo = ll + (mid % 65536) * 65536
  local carry = floor(lo / T32)
  lo = lo % T32
  local hi = (hh + floor(mid / 65536) + carry) % T32
  return hi, lo
end
local function mul64(ah, al, bh, bl)  -- (a * b) mod 2^64
  local hi, lo = mul32full(al, bl)
  hi = (hi + mul32(ah, bl) + mul32(al, bh)) % T32
  return hi, lo
end
local function shr64(h, l, s)  -- 0 < s < 64
  if s >= 32 then return 0, u32(rshift(h, s - 32)) end
  return u32(rshift(h, s)), u32(bor(rshift(l, s), lshift(h, 32 - s)))
end
local function shl64(h, l, s)
  if s >= 32 then return u32(lshift(l, s - 32)), 0 end
  return u32(bor(lshift(h, s), rshift(l, 32 - s))), u32(lshift(l, s))
end

-- std::mt19937_64(s) for an integer seed s in [0, 2^53)
function M.mt64(seed)
  local n = 312
  local xh, xl = {}, {}
  xh[0], xl[0] = floor(seed / T32) % T32, seed % T32
  local fh, fl = 0x5851F42D, 0x4C957F2D  -- 6364136223846793005
  for i = 1, n - 1 do
    local sh, sl = shr64(xh[i - 1], xl[i - 1], 62)
    local ph, pl = mul64(fh, fl, u32(bxor(xh[i - 1], sh)), u32(bxor(xl[i - 1], sl)))
    pl = pl + i
    if pl >= T32 then pl = pl - T32; ph = (ph + 1) % T32 end
    xh[i], xl[i] = ph, pl
  end
  return {h = xh, l = xl, i = n}
end

local function twist64(g)
  local h, l = g.h, g.l
  local n, m = 312, 156
  for i = 0, n - 1 do
    local j = (i + 1) % n
    -- y = (x[i] & upper 33 bits) | (x[j] & lower 31 bits)
    local yh = h[i]
    local yl = u32(bor(band(l[i], 0x80000000), band(l[j], 0x7fffffff)))
    local sh, sl = shr64(yh, yl, 1)
    local vh, vl = u32(bxor(h[(i + m) % n], sh)), u32(bxor(l[(i + m) % n], sl))
    if band(yl, 1) ~= 0 then vh, vl = u32(bxor(vh, 0xB5026F5A)), u32(bxor(vl, 0xA96619E9)) end
    h[i], l[i] = vh, vl
  end
  g.i = 0
end

-- the next uint64 as hi, lo
function M.next64(g)
  if g.i >= 312 then twist64(g) end
  local yh, yl = g.h[g.i], g.l[g.i]
  g.i = g.i + 1
  local sh, sl = shr64(yh, yl, 29)
  yh, yl = u32(bxor(yh, band(sh, 0x55555555))), u32(bxor(yl, band(sl, 0x55555555)))
  sh, sl = shl64(yh, yl, 17)
  yh, yl = u32(bxor(yh, band(sh, 0x71D67FFF))), u32(bxor(yl, band(sl, 0xEDA60000)))
  sh, sl = shl64(yh, yl, 37)
  yh, yl = u32(bxor(yh, band(sh, 0xFFF7EEE0))), u32(bxor(yl, band(sl, 0x00000000)))
  sh, sl = shr64(yh, yl, 43)
  yh, yl = u32(bxor(yh, sh)), u32(bxor(yl, sl))
  return yh, yl
end

-- libc++ generate_canonical<double, 53>: 32-bit engine two draws (g1 + g2 * 2^32) / 2^64; 64-bit engine one, x / 2^64
-- (hi * 2^32 + lo rounds once, as the uint64 -> double conversion)
function M.canonical(g)
  if g.x then
    local a = M.next32(g)
    local b = M.next32(g)
    return (a + b * T32) / 18446744073709551616
  end
  local hi, lo = M.next64(g)
  return (hi * T32 + lo) / 18446744073709551616
end
M.uniform = M.canonical  -- uniform_real_distribution<double>(0, 1): (1 - 0) * canonical + 0

-- std::discrete_distribution<int>(p[1..n])(g), libc++: p normalised by its sum, the n - 1 partial sums, upper_bound of
-- one uniform draw (n < 2: 0 and no draw; an all-zero p: NaN sums, index n - 1, one draw, as libc++). 0-based result.
local cp = {}
function M.discrete(g, p, n)
  if n < 2 then return 0 end
  local s = 0
  for i = 1, n do s = s + p[i] end
  local acc = 0
  for i = 1, n - 1 do acc = acc + p[i] / s; cp[i] = acc end
  local u = M.canonical(g)
  -- libc++ upper_bound over cp[1 .. n-1]
  local first, len = 1, n - 1
  while len ~= 0 do
    local l2 = floor(len / 2)
    local mid = first + l2
    if u < cp[mid] then len = l2 else first = mid + 1; len = len - l2 - 1 end
  end
  return first - 1
end

return M
