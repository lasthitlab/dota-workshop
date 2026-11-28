-- luabot.lua: the neural-net bot for Dota's bot VM, in plain Lua 5.1 (only the standard bot API is called; the
-- game's random stream is never drawn from). Per 0.1 s step: the observation (rows, tokens, the inventory, ability and
-- modifier inputs), the forward (botnet.lua), the heads' draws (rng.lua, seeded per game), the act gate, the masks,
-- commit_swing, the item head, and the orders.
--
-- Globals read at load: LUABOT_CFG (the options below, set by bots/bot_generic.lua). The model is the pair
-- worker_runtime/<stem>_net.lua + <stem>_tab.lua (lua_net/build_model.py), stem = CFG.luabot_stem.
-- The model's unit-token layout comes from its file (botnet.lua): 49 columns (with the derived last-hitting columns 34
-- hits to kill and 35 landing time) or 47 (without them). Both are whole-game layouts: steps from the horn (step =
-- DotaTime / 0.1, nothing before 0), history 0 (the net's state cleared every RESET_STEPS steps, as training's
-- 300-step windows), the lane or world frame, time of day, the two power rune spots' records, vitals, their hero listed
-- beyond the rows' query, their hero's memory row within THEM_R, the clock / rune globals, the two rune spot targets and
-- their pickup, our "seen by them" bit not an input.
-- Options (CFG keys): bot_net_argmax, gate/type/cell_sample, legal, seed, case, towers, commit_swing, temp, cell_temp,
-- items, prior, attack/change bias, tattn mode, cast, types; luabot_int8 (+ luabot_q8wide, luabot_q8wm, luabot_q8skip),
-- luabot_rune_move; drill_pull_at / drill_pull_attack (the first acting time; both > 0 to play).
local RT = "worker_runtime/"
local CFG = LUABOT_CFG or {}
local STEM = CFG.luabot_stem or "model"

local function load_mod(name, global)
  local m = dofile(RT .. name)
  if m == nil and global then m = rawget(_G, global) end
  assert(m ~= nil, "luabot: " .. name .. " returned nothing")
  return m
end
local botnet = load_mod("botnet")
local RNG = load_mod("rng")
local TAB = load_mod(STEM .. "_tab")
local NETW = load_mod(STEM .. "_net")
-- CONFIG.luabot_int8 1: the int8 forward plays (botnet.lua lin8)
-- (luabot_q8wide 1: int8 weights, the input vector at the widest integer range the 2^25 lane bound allows, not int8)
-- (luabot_q8skip "a/b/..": matrices kept double, by name or name prefix ending in "." e.g. "tattn0.")
local Q8W = (tonumber(CFG.luabot_q8wide) or 0) >= 1
local Q8WM = tonumber(CFG.luabot_q8wm) or 127  -- (the weights' integer range: 127 int8; e.g. 511 10-bit, the input then narrower)
local Q8S = {}
for n in tostring(CFG.luabot_q8skip or ""):gmatch("[^/]+") do Q8S[n] = true end
local NET = botnet.load(NETW, {int8 = (tonumber(CFG.luabot_int8) or 0) >= 1, int8_wide = Q8W, int8_skip = Q8S, int8_wm = Q8WM})

local floor, sqrt, exp, log, cos, sin, atan2, abs, max, min = math.floor, math.sqrt, math.exp, math.log, math.cos, math.sin, math.atan2, math.abs, math.max, math.min
local PI = math.pi
local fmt = string.format

local MAXU, NTYPE, NDIR, NRAD, NCELL = 16, 6, 16, 4, 64
local NF, NG, NR = NET.NF, NET.NG, NET.NR  -- the model's layout: 49 or 47 / 90 / 2 rune spot targets
local LAYOUT = NET.layout                   -- the layout meta {4, world, history, no_time, glob_add, band(, bounty)}
local NTG = MAXU + NR                       -- the target head's choices: the unit slots, then the rune spot targets
-- unit columns (0-based): the 49-column layout has 34 hits to kill and 35 landing time, the 47-column one does not, so
-- the columns after them sit 2 lower: hero level / 30, backdoor protection, the fog row (remembered, since seen), the
-- world place (x y z), the vitals (6)
local LH_COLS = NF == 49
local X_HLVL = LH_COLS and 36 or 34
local X_BDP, X_FOG, X_ABS, X_VIT = X_HLVL + 1, X_HLVL + 2, X_HLVL + 4, X_HLVL + 7
-- globals (0-based): radiant, the clock's 6, their hero alive, per rune spot its record (13: AVAILABLE, MISSING,
-- since / 60 s, type one-hot 10)
local G_RAD, G_TIME, G_ALIVE, G_RUNE, G_RSPOT = 56, 57, 63, 64, 13
local RUNE, RUNE_ENT, NSPOT, RESET_STEPS, THEM_R = 6, -20, 2, 300, 1600
local SPOT_X, SPOT_Y, SPOT_Z = {-1640, 1180}, {1112, -1216}, {41, 57}
local RUNE_LOC = {"RUNE_POWERUP_1", "RUNE_POWERUP_2"}
local function runeEnt(e) return type(e) == "number" and e >= RUNE_ENT and e < RUNE_ENT + NSPOT end
local NSLOT, KA, KMOD = 6, 27, 8
local NA = 2 * NSLOT
local LAST, NGROUND = 7, 32
local ORDER = LAST + NTYPE + 4 + NGROUND
local RAZE, NRAZE = ORDER + 2, 3
local RADII = {[0] = 200, 400, 800, 1200}
local STEP_DT = 0.1
local NOOP, MOVE, ATTACK, HOLD, CAST, STOP = 0, 1, 2, 3, 4, 5
local LAGE_CAP, INC_STEPS, SHOT_STEPS = 3.0, 10, 20
local TOWER = 5
local TOWER_STATS = {{hp = 1800, dmg = 90, spa = 818, apt = 600, pspeed = 750, rng = 700, armor = 120},
                     {hp = 2500, dmg = 172, spa = 818, apt = 600, pspeed = 750, rng = 700, armor = 160}}
local BACKDOOR_R, BACKDOOR_T = 900, 15
local S_SLOTS, MAIN_SLOTS, ND = 9, 6, 5
local RAZE_NAMES = {"nevermore_shadowraze1", "nevermore_shadowraze2", "nevermore_shadowraze3"}
local ME, THEM = -1, -2              -- the heroes' ent; other units: their handle (a table)
local UNSEEN = {}                    -- a projectile's caster we do not see

local function cfgnum(k, d) local v = tonumber(CFG[k]); if v == nil then return d end return v end
local function cfgtext(k) local v = CFG[k]; if v == nil then return "" end return tostring(v) end

-- std::round (half away from zero)
local function round(x)
  if x >= 0 then local r = floor(x); if x - r >= 0.5 then r = r + 1 end return r end
  local y = -x
  local r = floor(y); if y - r >= 0.5 then r = r + 1 end
  return -r
end
-- a double to float32, round to nearest even (normal range: map coordinates)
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
local function trunc(x) if x >= 0 then return floor(x) end return -floor(-x) end  -- string.format("%d", x)
local function f3(x) return tonumber(fmt("%.3f", x)) end                           -- string.format("%.3f", x) read back
local function hypot(a, b) return sqrt(a * a + b * b) end
local function clamp(v, a, b) if v < a then return a elseif v > b then return b end return v end

-- the ground height: the nearest cell of the model's ground grid (build_model.py --ground: origin, step, cells, rows
-- [gy][gx]), clamped at the edges
local GROUND = TAB.ground
local function ground(x, y)
  local o, st, n = GROUND.origin, GROUND.step, GROUND.cells
  local gx = clamp(round((x - o) / st), 0, n - 1)
  local gy = clamp(round((y - o) / st), 0, n - 1)
  return GROUND.rows[gy + 1][gx + 1]
end

-- the move cell of a displacement (the training labels' cell)
local function cellOf(dx, dy)
  local d = round(atan2(dy, dx) / (2 * PI / NDIR)) % NDIR
  local len = max(hypot(dx, dy), 1.0)
  local r = 0
  for k = 1, NRAD - 1 do
    if abs(log(RADII[k] / len)) < abs(log(RADII[r] / len)) then r = k end
  end
  return d * NRAD + r
end

-- ---------------------------------------------------------------- the lane frame (LaneFrame, float Vector arithmetic)
local FR = {}
local function frame_init(bot)
  local team = bot:GetTeam()
  local enemy = team == TEAM_RADIANT and TEAM_DIRE or TEAM_RADIANT
  local own = GetTower(team, TOWER_MID_1):GetLocation()
  local their = GetTower(enemy, TOWER_MID_1):GetLocation()
  local dx, dy = fround(their.x - own.x), fround(their.y - own.y)
  local n = fround(sqrt(fround(fround(dx * dx) + fround(dy * dy))))
  if n > 0 then FR.dx, FR.dy = fround(dx / n), fround(dy / n) else FR.dx, FR.dy = 1, 0 end
  FR.lx, FR.ly = -FR.dy, FR.dx
  FR.ox, FR.oy = own.x, own.y
end
local function along(p) return (p.x - FR.ox) * FR.dx + (p.y - FR.oy) * FR.dy end
local function across(p) return (p.x - FR.ox) * FR.lx + (p.y - FR.oy) * FR.ly end
local function world(from, dx, dy)  -- from + (dx along, dy across), as floats (Vector's constructor)
  return fround(from.x + FR.dx * dx + FR.lx * dy), fround(from.y + FR.dy * dx + FR.ly * dy), from.z
end

-- ---------------------------------------------------------------- state
local S = nil
local W = NET.W
local function init(bot, now, pull_at)
  S = {}
  S.at, S.t0, S.last_step = pull_at, now, -1
  S.argmax = cfgnum("bot_net_argmax", 1) > 0
  local team = bot:GetTeam()
  S.team = team
  S.rng = RNG.mt32({floor(pull_at * 1000), team, cfgnum("bot_net_seed", 0), cfgnum("bot_net_case", 0)})
  S.item_rng = RNG.mt64(cfgnum("bot_net_seed", 0) * 1000003 + team + 77)
  local tm = cfgtext("bot_net_tattn")
  S.tmode = tm == "staggered" and "staggered" or "sliding"
  S.st = botnet.new_state(NET, S.tmode)
  S.items = cfgtext("bot_net_items") ~= "" and TAB.items or nil
  S.inv_body = NET.inv1 ~= nil and S.items ~= nil
  S.self_mask = NET.t.self_mask
  if NET.nss then  -- no_self_seen: our token's 12 by the self mask
    local sm = {}
    for j = 1, NF do sm[j] = (S.self_mask and #S.self_mask == NF) and S.self_mask[j] or 1.0 end
    sm[13] = 0
    S.self_mask = sm
  end
  S.type_prior = NET.t.type_logprior
  S.prior = (S.type_prior and #S.type_prior == NTYPE) and cfgnum("bot_net_prior", 0) or 0
  S.attack_bias = cfgnum("bot_net_attack_bias", 0)
  S.change_bias = cfgnum("bot_net_change_bias", 0)
  S.commit_swing = cfgnum("bot_net_commit_swing", 0) >= 1
  S.commit_release = cfgnum("bot_net_commit_swing", 0) >= 2
  S.legal = cfgnum("bot_net_legal", 0) >= 1
  S.gate_sample = cfgnum("bot_net_gate_sample", 0) >= 1
  S.type_sample = cfgnum("bot_net_type_sample", 0) >= 1
  S.cell_sample = cfgnum("bot_net_cell_sample", 0) >= 1
  S.cell_temp = cfgnum("bot_net_cell_temp", 1)
  S.temp = cfgnum("bot_net_temp", 0.7)
  S.towers = cfgnum("bot_net_towers", 0) >= 1
  S.cast_on = cfgnum("bot_net_cast", 1) >= 1
  S.types = {}
  local tt = cfgtext("bot_net_types")
  for k = 0, NTYPE - 1 do S.types[k] = tt == "" or tt:find(tostring(k), 1, true) ~= nil end
  S.win = nil
  S.last_type, S.last_ent, S.last_cell, S.last_change = -1, -1, -1, -1
  S.last_px, S.last_py = 0, 0
  S.prev, S.pairs, S.launches, S.bdp = {}, {}, {}, {}
  S.prev_swing, S.swing_t, S.swing_lat = false, -1, 0
  S.hrow = {{0, {}}, {0, {}}}
  S.ab_name, S.ab_bits, S.ab_ok = {}, {}, {}
  S.item_busy_until, S.item_busy, S.item_busy_charges = -1, nil, 0
  frame_init(bot)
  -- steps from the horn; the world axes or the lane frame
  S.world, S.hist, S.no_time = LAYOUT[2] > 0.5, LAYOUT[3], LAYOUT[4] > 0.5
  assert(S.hist == 0, "luabot: only history 0 models (the state cleared every RESET_STEPS steps)")
  S.bounty = #LAYOUT > 6 and LAYOUT[7] or 180
  S.rad = team == TEAM_RADIANT
  if S.world then FR.dx, FR.dy, FR.lx, FR.ly, FR.ox, FR.oy = 1, 0, 0, 1, 0, 0 end
  S.t0 = 0
  S.mem_on, S.mem, S.mem_step = false, nil, 0
  S.mem_mi, S.mem_mk, S.mem_mf = {}, {}, {}
  for i = 1, KMOD do S.mem_mi[i] = 0; S.mem_mk[i] = 0 end
  for i = 1, 3 * KMOD do S.mem_mf[i] = 0 end
  S.tod, S.alive = 0, false
end

-- ---------------------------------------------------------------- rows
local function kindOf(u)
  local name = u:GetUnitName()
  if name:find("ranged", 1, true) then return 3 end
  if name:find("_siege", 1, true) then return 4 end
  return 2
end
local function hpOf(u) return round(255.0 * u:GetHealth() / max(1, u:GetMaxHealth())) end
-- a unit's identity across steps. The bot API may hand out a new table for the same unit after it leaves and re-enters
-- our vision (seen: their hero), so heroes go by player ID and the towers
-- by (team, tier); a creep is listed only while seen and keeps its table.
local TKEY = {}
local function ukey(u)
  if u:IsHero() then return "H" .. u:GetPlayerID() end
  if u:IsTower() then local k = TKEY[u]; if k then return k end end
  return u
end
local function projOf(u, r)
  local pr = u:GetIncomingTrackingProjectiles()
  local out = {}
  if pr then
    -- (every numeric key in order, not ipairs: the API's list can have a hole at 1 with entries after it, e.g. #pr 2,
    --  only pr[2], which ipairs would skip)
    local ks = {}
    for k in pairs(pr) do if type(k) == "number" then ks[#ks + 1] = k end end
    table.sort(ks)
    for _, k in ipairs(ks) do
      local p = pr[k]
      if type(p) == "table" and p.is_attack then
        local c = p.caster
        out[#out + 1] = (c and not c:IsNull()) and ukey(c) or UNSEEN
      end
    end
  end
  r.proj = out
end
local function facing(r)
  local u = r.unit
  local a = u:GetFacing() * PI / 180
  local wx, wy = cos(a), sin(a)
  r.fx = round(100 * (wx * FR.dx + wy * FR.dy)) / 100
  r.fy = round(100 * (wx * FR.lx + wy * FR.ly)) / 100
  r.eid = ukey(u)
  r.dmg = round(u:GetAttackDamage())
  r.spa = round(1000 * u:GetSecondsPerAttack())
  r.apt = round(1000 * u:GetAttackPoint())
  r.rng = u:GetAttackRange()
  r.pspeed = r.rng < 300 and 0 or u:GetAttackProjectileSpeed()
  r.armor = r.kind == 2 and 20 or 0
  r.act = u:GetAnimActivity()
  r.lat = u:GetLastAttackTime()
  projOf(u, r)
  return r
end
local function newrow(u, ent, kind, side, loc, z, hp, health, seen)
  return {unit = u, ent = ent, kind = kind, side = side, x = round(along(loc)), y = round(across(loc)), z = z, hp = hp,
          health = health, seen = seen, fx = 0, fy = 0, act = 0, lat = 0, proj = {}, eid = nil,
          dmg = 0, spa = 0, apt = 0, pspeed = 0, rng = 0, armor = 0, tier = 0,
          vit = nil, fog = 0, level = -1, rk = -1, rst = 0, rty = -1, rsn = 0}  -- (vitals, memory, rune records)
end
local function isCreep(r) return r.kind >= 2 and r.kind <= 4 end

local function rows(bot)
  local out = {}
  local team = bot:GetTeam()
  local enemy = team == TEAM_RADIANT and TEAM_DIRE or TEAM_RADIANT
  local loc = bot:GetLocation()
  local me = newrow(bot, ME, 0, 0, loc, round(loc.z), hpOf(bot), 0, false)
  me.raze = {0, 0, 0, 0, 0}
  for k = 1, NRAZE do
    local a = bot:GetAbilityByName(RAZE_NAMES[k])
    if a then
      me.raze[k] = max(0.0, a:GetCooldownTimeRemaining())
      if a:GetLevel() > 0 then me.raze[NRAZE + 2] = 1 end
    end
  end
  me.raze[NRAZE + 1] = bot:GetMana()
  out[1] = facing(me)
  for _, h in ipairs(bot:GetNearbyHeroes(1800, true, BOT_MODE_NONE) or {}) do
    if h and h:IsAlive() and h:CanBeSeen() then  -- (no unseen hero row)
      local l = h:GetLocation()
      out[#out + 1] = facing(newrow(h, THEM, 1, 1, l, round(l.z), hpOf(h), 0, h:CanBeSeen()))
      break
    end
  end
  for _, enemies in ipairs({false, true}) do
    for _, c in ipairs(bot:GetNearbyLaneCreeps(1600, enemies) or {}) do
      -- (no unseen enemy creep: GetNearbyLaneCreeps lists some alive ones with CanBeSeen() false)
      if c and c:IsAlive() and not (enemies and not c:CanBeSeen()) then
        local l = c:GetLocation()
        out[#out + 1] = facing(newrow(c, ukey(c), kindOf(c), enemies and 1 or 0, l, round(l.z), hpOf(c), c:GetHealth(), true))
      end
    end
  end
  if S.towers then
    for _, tm in ipairs({team, enemy}) do
      for tier = 1, 2 do
        local t = GetTower(tm, tier == 1 and TOWER_MID_1 or TOWER_MID_2)
        if t and t:IsAlive() then
          local key = "T" .. tm .. ":" .. tier
          TKEY[t] = key
          local k = TOWER_STATS[tier]
          local at = t:GetLocation()
          local hv = t:CanBeSeen() and t:GetHealth() or -1  -- (an unseen one's not asked)
          local vis = hv >= 0
          local r = newrow(t, key, TOWER, tm == team and 0 or 1, at, round(ground(at.x, at.y)), vis and round(255.0 * hv / k.hp) or 0,
                           vis and hv or 0, vis)
          r.eid, r.tier = key, tier
          r.dmg, r.spa, r.apt, r.pspeed, r.rng, r.armor = k.dmg, k.spa, k.apt, k.pspeed, k.rng, k.armor
          projOf(t, r)
          out[#out + 1] = r
        end
      end
    end
  end
  me.seen = false  -- (whether their team sees us is no input: g[2] and our x[12] 0)
  return out
end

-- ---------------------------------------------------------------- the whole-game rows
-- Values rounded as the training data's (f3 / f5 / f6: "%.3f" / "%.5f" / "%.6f" read back).
local function pc(o, name, ...)  -- a method through pcall, nil on an error
  if o == nil then return nil end
  local fn = o[name]
  if fn == nil then return nil end
  local ok, v = pcall(fn, o, ...)
  if not ok then return nil end
  return v
end
local function pg(name, ...)  -- a global function through pcall
  local fn = _G[name]
  if fn == nil then return nil end
  local ok, v = pcall(fn, ...)
  if not ok then return nil end
  return v
end
local function nz(x) return type(x) == "number" and x or 0 end
local function f5(x) return tonumber(fmt("%.5f", x)) end
local function f6(x) return tonumber(fmt("%.6f", x)) end
local RTYPES = {"RUNE_DOUBLEDAMAGE", "RUNE_HASTE", "RUNE_ILLUSION", "RUNE_INVISIBILITY", "RUNE_REGENERATION", "RUNE_BOUNTY", "RUNE_ARCANE",
  "RUNE_WATER", "RUNE_WISDOM", "RUNE_SHIELD"}
local function rtype(t)
  if type(t) ~= "number" then return -1 end
  for i, n in ipairs(RTYPES) do if _G[n] ~= nil and _G[n] == t then return i - 1 end end
  if _G.RUNE_XP ~= nil and t == _G.RUNE_XP then return 8 end
  return -1
end
local function rstat(st)
  if st ~= nil and st == _G.RUNE_STATUS_AVAILABLE then return 1 end
  if st ~= nil and st == _G.RUNE_STATUS_MISSING then return 2 end
  return 0
end
local function vitOf(h, mh, m, mm, hr, mr)
  return {h, mh, round(m), round(mm), round(100 * hr), round(100 * mr)}
end
local NOENT = {}  -- (a row with no entity: no caster / target matches it)
local function wholeRows(bot, R, step)
  local tod, gt = f6(nz(pg("GetTimeOfDay"))), f3(nz(pg("GameTime")))
  local rr, have_r = {}, {}
  for k, n in ipairs(RUNE_LOC) do
    local loc = _G[n]
    if loc ~= nil then
      local since = f3(nz(pg("GetRuneTimeSinceSeen", loc)))
      rr[k] = {rstat(pg("GetRuneStatus", loc)), rtype(pg("GetRuneType", loc)), since}
      have_r[k] = true
      if gt >= 0 and abs(gt - since) < 0.5 then rr[k][3] = 600 end  -- (a record never stamped: the cap, as human data)
    end
  end
  local ov = {f3(nz(pc(bot, "GetMana"))), f3(nz(pc(bot, "GetMaxMana"))), f5(nz(pc(bot, "GetHealthRegen"))), f5(nz(pc(bot, "GetManaRegen")))}
  local alive_a = -1
  for _, pid in ipairs(pg("GetTeamPlayers", pg("GetOpposingTeam")) or {}) do
    local a = pg("IsHeroAlive", pid)
    if a ~= nil then alive_a = a and 1 or 0 break end
  end
  local hv = nil
  for _, h in ipairs(GetUnitList(UNIT_LIST_ENEMY_HEROES) or {}) do
    local p = pc(h, "GetLocation")
    if p and pc(h, "IsHero") and not pc(h, "IsIllusion") then
      hv = {pc(h, "IsAlive") and 1 or 0, pc(h, "CanBeSeen") and 1 or 0, f3(p.x), f3(p.y), f3(p.z), f3(nz(pc(h, "GetFacing"))),
            f3(nz(pc(h, "GetHealth"))), f3(nz(pc(h, "GetMaxHealth"))), f3(nz(pc(h, "GetMana"))), f3(nz(pc(h, "GetMaxMana"))),
            f5(nz(pc(h, "GetHealthRegen"))), f5(nz(pc(h, "GetManaRegen"))), f3(nz(pc(h, "GetLevel"))), f3(nz(pc(h, "GetAttackDamage"))),
            f5(nz(pc(h, "GetSecondsPerAttack"))), f5(nz(pc(h, "GetAttackPoint"))), f3(nz(pc(h, "GetAttackProjectileSpeed"))),
            f3(nz(pc(h, "GetAttackRange")))}
      break
    end
  end
  S.tod = round(10000 * tod)
  -- their hero alive: the listed hero's, else IsHeroAlive (fogged), else the memory's
  local alive
  if hv then alive = hv[1] > 0.5 elseif alive_a >= 0 then alive = alive_a > 0 else alive = S.mem_on end
  local seen = hv ~= nil and alive and hv[2] > 0.5
  S.alive = alive
  local H = hv or {}
  for i = 1, 18 do H[i] = H[i] or 0 end
  local me = R[1]
  me.vit = vitOf(bot:GetHealth(), bot:GetMaxHealth(), ov[1], ov[2], ov[3], ov[4])
  me.level = bot:GetLevel()
  local ti = nil
  for i = 2, #R do if R[i].kind == 1 then ti = i break end end
  if ti then  -- rows()' (seen, within its query)
    R[ti].vit = vitOf(H[7], H[8], H[9], H[10], H[11], H[12])
    R[ti].level = R[ti].unit:GetLevel()
  elseif seen then  -- seen beyond rows()' query: the Lua's values (rows()' rounding)
    local at = {x = fround(H[3]), y = fround(H[4])}
    local r = {unit = nil, ent = THEM, kind = 1, side = 1, x = round(along(at)), y = round(across(at)), z = round(H[5]),
               hp = round(255.0 * H[7] / max(1.0, H[8])), health = 0, seen = true, fx = 0, fy = 0, act = 0, lat = 0, proj = {},
               eid = NOENT, dmg = 0, spa = 0, apt = 0, pspeed = 0, rng = 0, armor = 0, tier = 0,
               vit = nil, fog = 0, level = -1, rk = -1, rst = 0, rty = -1, rsn = 0}
    local a = H[6] * PI / 180
    local wx, wy = cos(a), sin(a)
    r.fx = round(100 * (wx * FR.dx + wy * FR.dy)) / 100
    r.fy = round(100 * (wx * FR.lx + wy * FR.ly)) / 100
    r.dmg, r.spa, r.apt = round(H[14]), round(1000 * H[15]), round(1000 * H[16])
    r.rng = H[18]; r.pspeed = r.rng < 300 and 0 or H[17]
    r.vit = vitOf(H[7], H[8], H[9], H[10], H[11], H[12])
    r.level = trunc(H[13])
    R[#R + 1] = r
    ti = #R
  end
  if ti and R[ti].seen then  -- the memory: this row (its modifiers after abilFeatures)
    local m = {}
    for k, v in pairs(R[ti]) do m[k] = v end
    S.mem, S.mem_on, S.mem_step = m, true, step
    for i = 1, KMOD do S.mem_mi[i] = 0; S.mem_mk[i] = 0 end
    for i = 1, 3 * KMOD do S.mem_mf[i] = 0 end
  elseif not alive then
    S.mem_on = false
  elseif S.mem_on and not ti then
    local r = {}
    for k, v in pairs(S.mem) do r[k] = v end
    r.unit, r.seen, r.fog = nil, false, step - S.mem_step
    r.act, r.lat, r.proj = 0, 0, {}
    R[#R + 1] = r
  end
  for k = 0, NSPOT - 1 do  -- the spots' rows, in spot order
    local at = {x = SPOT_X[k + 1], y = SPOT_Y[k + 1]}
    local r = newrow(nil, RUNE_ENT + k, RUNE, 0, at, SPOT_Z[k + 1], 0, 0, false)
    r.eid, r.rk = RUNE_ENT + k, k
    if have_r[k + 1] then r.rst, r.rty, r.rsn = rr[k + 1][1], rr[k + 1][2], rr[k + 1][3] end
    R[#R + 1] = r
  end
end
-- rune_pick(k): Action_PickUpRune at spot k (issued when the spot's location constant exists).
-- CONFIG.luabot_rune_move 1 (the Workshop addon): a move to the spot's exact place instead, which the addon's server
-- order filter turns into a pickup of the rune there (bot_runtime.lua runePickup). The stock Action_PickUpRune on a
-- power spot is a silent no-op in a custom game (the engine's power-rune handle is never set there).
local RUNE_MOVE = cfgnum("luabot_rune_move", 0) >= 1
local function rune_pick(bot, k)
  local loc = _G[RUNE_LOC[k + 1]]
  if loc == nil then return false end
  if RUNE_MOVE then bot:Action_MoveToLocation(Vector(SPOT_X[k + 1], SPOT_Y[k + 1], SPOT_Z[k + 1]))
  else bot:Action_PickUpRune(loc) end
  print("LUABOT_RUNE", nz(pg("DotaTime")), S.team, k, rstat(pg("GetRuneStatus", loc)))
  return true
end

-- ---------------------------------------------------------------- the frame (botnet.lua's layout)
local F = {x = {}, m = {}, g = {}, inv = {}, occ = {}, ab = {}, abkv = {}, abid = {}, am = {}, mi = {}, mk = {}, mf = {},
           hid = {0, 0}, hrow = {{}, {}}, utab = nil, unit = {}, ent = {}, gt = 0}
local function frame_clear(f)
  local x, ab, mi, mk, mf = f.x, f.ab, f.mi, f.mk, f.mf
  for i = 1, MAXU * NF do x[i] = 0 end
  for i = 1, NG do f.g[i] = 0 end
  for k = 1, NTG do f.m[k] = false; f.unit[k] = nil; f.ent[k] = 0 end
  for i = 1, NA * KA do ab[i] = 0 end
  for k = 1, NA do f.abkv[k] = nil; f.abid[k] = 0; f.am[k] = false end
  for i = 1, MAXU * KMOD do mi[i] = 0; mk[i] = 0 end
  for i = 1, MAXU * 3 * KMOD do mf[i] = 0 end
  for k = 1, S_SLOTS do f.occ[k] = false end
end

local ATTACK_ACTS = {[1503] = true, [1504] = true, [1505] = true}
local idx, creeps, cdist, eid_row = {}, {}, {}, {}
local function tokens(R, step, at_order, at)
  local f = F
  frame_clear(f)
  local me = R[1]
  local n = 1
  idx[1] = 1
  for i = 2, #R do  -- (seen or remembered, within THEM_R of us)
    if R[i].kind == 1 then
      local dx, dy = R[i].x - me.x, R[i].y - me.y
      if dx * dx + dy * dy <= THEM_R * THEM_R then n = 2; idx[2] = i end
      break
    end
  end
  for i = n + 1, MAXU do idx[i] = nil end
  local nc = 0
  for i = 2, #R do
    if R[i].kind >= 2 and R[i].kind ~= RUNE then nc = nc + 1; creeps[nc] = i; cdist[i] = hypot(R[i].x - me.x, R[i].y - me.y) end
  end
  for i = nc + 1, #creeps do creeps[i] = nil end
  table.sort(creeps, function(a, b) if cdist[a] ~= cdist[b] then return cdist[a] < cdist[b] end return a < b end)  -- stable_sort
  for _, i in ipairs(creeps) do if n < MAXU then n = n + 1; idx[n] = i end end
  for k in pairs(eid_row) do eid_row[k] = nil end
  for i = 1, #R do if R[i].eid ~= nil then eid_row[R[i].eid] = i end end
  do  -- the launches: a (caster, target) pair's attack projectiles rising since the step before
    local now = {}
    for _, r in ipairs(R) do
      for _, c in ipairs(r.proj) do
        local t = now[c]; if not t then t = {}; now[c] = t end
        t[r.eid] = (t[r.eid] or 0) + 1
      end
    end
    local L = S.launches
    for c, t in pairs(now) do
      local pc = S.pairs[c]
      for tgt, cnt in pairs(t) do
        for _ = (pc and pc[tgt] or 0), cnt - 1 do L[#L + 1] = {step, c, tgt} end
      end
    end
    S.pairs = now
    local drop = 0
    while drop < #L and step - L[drop + 1][1] >= SHOT_STEPS do drop = drop + 1 end
    if drop > 0 then
      for i = 1, #L - drop do L[i] = L[i + drop] end
      for i = #L - drop + 1, #L do L[i] = nil end
    end
  end
  local gt = GameTime()
  f.gt = gt
  local g = f.g
  g[1] = 0; g[2] = me.hp / 255.0; g[3] = 0; g[4] = 1.0  -- (no window clock; our "seen by them" bit no input)
  local la_tgt = nil
  if at_order and S.last_type >= 0 then
    g[LAST + S.last_type + 1] = 1.0
    if S.last_type == MOVE and S.last_cell >= 0 then
      local c = cellOf(S.last_px - me.x, S.last_py - me.y)
      local a = floor(c / NRAD) * 2 * PI / NDIR
      g[LAST + NTYPE + 1] = cos(a); g[LAST + NTYPE + 2] = sin(a); g[LAST + NTYPE + 3] = RADII[c % NRAD] / 1200
    end
    if S.last_type == ATTACK then la_tgt = S.last_ent end
    g[LAST + NTYPE + 4] = (step - S.last_change) / 10.0
  end
  do  -- radiant (world frame); the clock's (float32, as the training data's); their hero alive
    g[G_RAD + 1] = (S.world and S.rad) and 1.0 or 0.0
    if not S.no_time then
      local tg, tod = fround(step / 10), fround(S.tod / 10000)
      local day = tod >= 0.25 and tod < 0.75
      local nx = day and 0.75 or (tod < 0.25 and 0.25 or 1.25)
      local B = S.bounty
      g[G_TIME + 1] = fround(tg / 600)
      g[G_TIME + 2] = fround(math.fmod(tg, 30) / 30)
      g[G_TIME + 3] = day and 1.0 or 0.0
      g[G_TIME + 4] = fround(nx - tod) * 2
      g[G_TIME + 5] = fround(fround(120 - math.fmod(tg, 120)) / 120)
      g[G_TIME + 6] = fround(fround(B - math.fmod(tg, B)) / B)
    end
    g[G_ALIVE + 1] = S.alive and 1.0 or 0.0
    for _, r in ipairs(R) do  -- G_RUNE: each spot's record
      if r.kind == RUNE and r.rk >= 0 and r.rk < NR then
        local o = G_RUNE + G_RSPOT * r.rk
        g[o + 1] = r.rst == 1 and 1.0 or 0.0; g[o + 2] = r.rst == 2 and 1.0 or 0.0
        g[o + 3] = min(round(r.rsn * 10) / 600, 1.0)
        if r.rty >= 0 and r.rty < 10 then g[o + 4 + r.rty] = 1 end
      end
    end
    for k = 0, NR - 1 do f.m[MAXU + k + 1] = true; f.ent[MAXU + k + 1] = RUNE_ENT + k end  -- the spot targets (no token)
  end
  for k = 1, NRAZE do g[RAZE + k] = me.raze[k] / 10.0 end
  g[RAZE + NRAZE + 1] = me.raze[NRAZE + 1] / 1000; g[RAZE + NRAZE + 2] = me.raze[NRAZE + 2]
  local gz = at.z
  for k = 0, NDIR - 1 do
    local a = k * 2 * PI / NDIR
    for j = 0, 1 do
      local rr = j == 1 and 400 or 200
      local qx, qy = world(at, rr * cos(a), rr * sin(a))
      g[LAST + NTYPE + 4 + 2 * k + j + 1] = (ground(qx, qy) - gz) / 100
    end
  end
  local u0 = me
  local L = S.launches
  local mask = S.self_mask
  for k = 0, n - 1 do
    local r = R[idx[k + 1]]
    local xo = k * NF
    local x = f.x
    local dx, dy = r.x - me.x, r.y - me.y
    x[xo + (r.kind == TOWER and 14 or r.kind) + 1] = 1
    x[xo + 6] = r.side
    x[xo + 7] = dx / 1000; x[xo + 8] = dy / 1000
    x[xo + 9] = hypot(dx, dy) / 1000
    x[xo + 10] = (r.z - me.z) / 100
    x[xo + 11] = r.hp / 255.0
    x[xo + 12] = r.health / 1000
    x[xo + 13] = (r.seen and k ~= 0) and 1.0 or 0.0  -- (our own never an input)
    if r.seen or k == 0 then
      if ATTACK_ACTS[r.act] then x[xo + 14] = 1 end
      x[xo + 16] = r.lat > 0 and min(round((gt - r.lat) * 30) / 30, LAGE_CAP) / LAGE_CAP or 1.0
      local inc, shot = 0, nil
      for i = 1, #L do
        local l = L[i]
        if l[3] == r.eid and step - l[1] < INC_STEPS then inc = inc + 1 end
        if l[2] == r.eid then shot = l[3] end
      end
      x[xo + 17] = inc / 3.0
      if shot ~= nil and eid_row[shot] then
        local t = R[eid_row[shot]]
        x[xo + 18] = (t.x - r.x) / 1000; x[xo + 19] = (t.y - r.y) / 1000
      end
    end
    local pv = S.prev[r.ent]
    if pv and not (r.fog > 0 or pv[4]) then  -- (none from or of a remembered row)
      x[xo + 20] = (r.x - pv[1]) / 100; x[xo + 21] = (r.y - pv[2]) / 100
      x[xo + 22] = (r.hp - pv[3]) / 255.0
      x[xo + 23] = 1
    end
    x[xo + 24] = k == 0 and 1.0 or 0.0
    x[xo + 26] = r.fx; x[xo + 27] = r.fy
    x[xo + 28] = (la_tgt ~= nil and type(la_tgt) ~= "number" and r.ent == la_tgt) and 1.0 or 0.0
    x[xo + 29] = r.dmg / 100; x[xo + 30] = r.spa / 2000; x[xo + 31] = r.apt / 1000
    x[xo + 32] = r.pspeed / 1000; x[xo + 33] = r.rng / 1000; x[xo + 34] = r.armor / 100
    if r.kind <= 1 and (r.seen or k == 0 or r.fog > 0) then x[xo + X_HLVL + 1] = (r.level >= 0 and r.level or r.unit:GetLevel()) / 30.0 end
    if r.kind == TOWER and r.tier >= 2 then
      local b = S.bdp[r.ent]
      if not b then b = {true, -1e9}; S.bdp[r.ent] = b end
      local near = false
      for _, c in ipairs(R) do
        if isCreep(c) and c.side ~= r.side and hypot(c.x - r.x, c.y - r.y) <= BACKDOOR_R then near = true; break end
      end
      if near then b[1], b[2] = false, gt
      elseif not b[1] and gt - b[2] >= BACKDOOR_T then b[1] = true end
      x[xo + X_BDP + 1] = b[1] and 1.0 or 0.0
    end
    if k > 0 and LH_COLS then  -- (the 49-column layout only: hits to kill, landing time)
      if r.kind >= 2 and u0.dmg > 0 then
        local a = r.armor / 10
        x[xo + 35] = min(r.health / (u0.dmg * (1 - 0.06 * a / (1 + 0.06 * abs(a)))) / 10, 1.0)
      end
      x[xo + 36] = u0.apt / 1000 + (u0.pspeed > 0 and x[xo + 9] * 1000 / u0.pspeed or 0.0)
    end
    do  -- the remembered row, the world place, a hero's vitals
      if r.fog > 0 then x[xo + X_FOG + 1] = 1; x[xo + X_FOG + 2] = min(r.fog / 600.0, 1.0) end
      if S.world then x[xo + X_ABS + 1] = r.x / 4096; x[xo + X_ABS + 2] = r.y / 4096; x[xo + X_ABS + 3] = r.z / 256 end
      if r.kind <= 1 and r.vit then for i = 1, 6 do x[xo + X_VIT + i] = r.vit[i] / 1000 end end
    end
    if k == 0 and mask and #mask == NF then
      for j = 1, NF do x[xo + j] = x[xo + j] * mask[j] end
    end
    f.m[k + 1] = true
    f.unit[k + 1] = r.unit
    f.ent[k + 1] = r.ent
  end
  local prev = {}
  for _, r in ipairs(R) do prev[r.ent] = {r.x, r.y, r.hp, r.fog > 0} end
  S.prev = prev
  return f
end

-- ---------------------------------------------------------------- the inventory input (invFeatures)
local function item_slot(bot, k, mana)  -- id, ability, charges, cd, usable (id 0: unknown / none)
  local a = bot:GetItemInSlot(k)
  if not a then return 0 end
  local h = S.items
  local id = h.id[a:GetName()] or 0
  local ch = a:GetCurrentCharges()
  local cd = max(0.0, a:GetCooldownTimeRemaining())
  local usable = k < MAIN_SLOTS and h.usable[id + 1] > 0 and cd <= 0.11 and mana >= h.cost[id + 1] - 0.5 and (h.need[id + 1] <= 0 or ch > 0)
  return id, a, ch, cd, usable
end
local function effect_on(bot, id)
  local e = S.items.effect[id + 1]
  return e ~= "" and bot:GetModifierByName(e) >= 0
end
local function invFeatures(bot, f)
  local h = S.items
  local SD = h.SD
  local Fw = SD + ND
  local mana = f.g[RAZE + NRAZE + 1] * 1000
  local inv = f.inv
  for i = 1, S_SLOTS * Fw do inv[i] = 0 end
  for k = 0, S_SLOTS - 1 do
    f.occ[k + 1] = false
    local id, a, ch, cd, usable = item_slot(bot, k, mana)
    if id ~= 0 then
      local o = k * Fw
      for i = 1, SD do inv[o + i] = h.stat[id * SD + i] end
      inv[o + SD + 1] = min(ch, 20.0) / 5
      inv[o + SD + 2] = cd / 30
      inv[o + SD + 3] = usable and 1 or 0
      inv[o + SD + 4] = effect_on(bot, id) and 1 or 0
      inv[o + SD + 5] = k >= MAIN_SLOTS and 1 or 0
      f.occ[k + 1] = true
    end
  end
end

-- ---------------------------------------------------------------- ability / modifier / static KV inputs (abilFeatures)
local function call(o, name, ...)
  if o == nil then return nil end
  local fn = o[name]
  if fn == nil then return nil end
  local ok, v = pcall(fn, o, ...)
  if not ok then return nil end
  return v
end
local function b01(x) return x and 1 or 0 end
local function n0(x) return type(x) == "number" and x or 0 end
local KV = TAB.kv  -- the model's companion tables (build_model.py): abilities, modifiers, kinds, KV rows
local at_x, at_y, done = {}, {}, {}
local ms = {}

local function abil_rows(f, who, h)
  for sl = 0, 5 do
    local a = call(h, "GetAbilityInSlot", sl)
    local name = a and call(a, "GetName")
    if name and name ~= "generic_hidden" and not name:find("^special_bonus") then
      local lvl = trunc(n0(call(a, "GetLevel")))
      local ph = b01(call(a, "IsInAbilityPhase"))
      local cd = who == 0 and f3(n0(call(a, "GetCooldownTimeRemaining"))) or -1
      local mc = trunc(n0(call(a, "GetManaCost")))
      local ok = b01(call(a, "IsFullyCastable"))
      local ch = trunc(n0(call(a, "GetCurrentCharges")))
      local hd = b01(call(a, "IsHidden"))
      local ac = b01(call(a, "IsActivated"))
      local _tg = b01(call(a, "GetToggleState"))
      local au = b01(call(a, "GetAutoCastState"))
      local t = who * NSLOT + sl
      local e = KV.ab[name]
      local id = e and e[1] or 0
      local bits = e and e[2] or 0
      local cd10 = cd < 0 and -1 or round(cd * 10)
      local xo = t * KA
      local x = f.ab
      for i = 1, KA do x[xo + i] = 0 end
      x[xo + 1] = 1; x[xo + 2] = who; x[xo + 3 + sl] = 1
      local o = xo + 2 + NSLOT
      x[o + 1] = lvl / 4.0; x[o + 2] = lvl > 0 and 1 or 0; x[o + 3] = ph; x[o + 4] = cd10 >= 0 and 1 or 0
      x[o + 5] = max(cd10, 0.0) / 100
      x[o + 6] = mc / 200.0; x[o + 7] = ok; x[o + 8] = max(ch, 0) / 5.0
      x[o + 9] = hd; x[o + 10] = ac; x[o + 11] = au
      for j = 0, 7 do x[o + 12 + j] = floor(bits / 2 ^ j) % 2 end
      if who == 1 then x[o + 1] = 0; x[o + 2] = 0; x[o + 6] = 0; x[o + 7] = 0; x[o + 8] = 0 end
      f.abid[t + 1] = id; f.am[t + 1] = true
      local lv = clamp(who == 1 and 1 or lvl, 0, KV.abkv_lmax)
      f.abkv[t + 1] = KV.abkv[id * 100 + lv]
      if who == 0 then
        S.ab_name[sl] = name; S.ab_bits[sl] = bits
        S.ab_ok[sl] = ok ~= 0 and lvl > 0 and hd == 0 and floor(bits / 128) % 2 == 0
      end
    end
  end
end

local function mod_rows(f, u)
  local l = call(u, "GetModifierList")
  if type(l) ~= "table" or #l == 0 then return end
  local p = call(u, "GetLocation")
  if p == nil then return end
  local x, y = f3(p.x), f3(p.y)
  local best, bd = -1, 1.0
  for j = 0, MAXU - 1 do
    if not done[j] then
      local d = hypot(at_x[j] - x, at_y[j] - y)
      if d < bd then bd = d; best = j end
    end
  end
  local nm = 0
  for _, name in ipairs(l) do
    local i = call(u, "GetModifierByName", name)
    local r = call(u, "GetModifierRemainingDuration", i)
    local rem = f3(type(r) == "number" and r or -1)
    local st = trunc(n0(call(u, "GetModifierStackCount", i)))
    local id = KV.mod[name]
    if best >= 0 and id then
      nm = nm + 1
      local e = ms[nm]; if not e then e = {}; ms[nm] = e end
      e[1], e[2], e[3] = id, rem < 0 and -1.0 or round(rem * 10), st
    end
  end
  if best < 0 then return end
  done[best] = true
  for i = nm + 1, #ms do ms[i] = nil end
  table.sort(ms, function(a, b)
    if a[1] ~= b[1] then return a[1] < b[1] end
    if a[2] ~= b[2] then return a[2] < b[2] end
    return a[3] < b[3]
  end)
  for j = 0, min(KMOD, nm) - 1 do
    local e = ms[j + 1]
    local q = best * KMOD + j
    f.mi[q + 1] = e[1]
    local kd = KV.mkind[e[1]] or 0
    f.mk[q + 1] = kd
    local aura = KV.aura ~= 0 and kd == KV.aura
    local r = e[2]
    f.mf[3 * q + 1] = aura and 0 or (r >= 0 and min(r, 600.0) / 100 or 0)
    f.mf[3 * q + 2] = aura and 0 or (r < 0 and 1 or 0)
    f.mf[3 * q + 3] = log(1 + max(e[3], 0.0)) / 4
  end
end

local function abilFeatures(bot, f)
  if next(KV.hero) ~= nil then
    for k = 0, 1 do
      local hr = S.hrow[k + 1]
      if hr[1] == 0 and f.m[k + 1] and f.x[k * NF + k + 1] > 0.5 and f.unit[k + 1] then
        local name = f.unit[k + 1]:GetUnitName()
        if name:sub(1, 14) == "npc_dota_hero_" then name = name:sub(15) end
        local e = KV.hero[name]
        if e then S.hrow[k + 1] = {e[1], e[2]}
        else S.hrow[k + 1] = {-1, {}}; print("LUABOT_ERROR", "no KV hero row for " .. name) end
      end
      f.hid[k + 1] = max(S.hrow[k + 1][1], 0); f.hrow[k + 1] = S.hrow[k + 1][2]
    end
    f.utab = KV.unit
  end
  for sl = 0, NSLOT - 1 do S.ab_name[sl] = ""; S.ab_bits[sl] = 0; S.ab_ok[sl] = false end
  for k = 0, MAXU - 1 do
    local u = f.unit[k + 1]
    if f.m[k + 1] and (k == 0 or f.x[k * NF + 13] > 0.5) and u then
      local l = u:GetLocation(); at_x[k], at_y[k], done[k] = l.x, l.y, false
    else
      at_x[k], at_y[k], done[k] = 0, 0, true
    end
  end
  abil_rows(f, 0, bot)
  mod_rows(f, bot)
  local me = bot:GetLocation()
  local seen1 = false  -- (their ability rows only with their hero's seen token row)
  for q = 0, MAXU - 1 do
    seen1 = seen1 or (f.m[q + 1] and f.x[q * NF + 2] > 0.5 and f.x[q * NF + 13] > 0.5)
  end
  if seen1 then for _, h in ipairs(GetUnitList(UNIT_LIST_ENEMY_HEROES) or {}) do abil_rows(f, 1, h) end end
  local radius = 3000
  for _, kr in ipairs({{UNIT_LIST_ENEMY_HEROES, 1800}, {UNIT_LIST_ALLIED_CREEPS, 1600}, {UNIT_LIST_ENEMY_CREEPS, 1600},
                       {UNIT_LIST_ALLIED_BUILDINGS, radius}, {UNIT_LIST_ENEMY_BUILDINGS, radius}}) do
    local rr = math.min(kr[2], radius)
    for _, u in ipairs(GetUnitList(kr[1]) or {}) do
      local p = call(u, "GetLocation")
      if p and (p.x - me.x) ^ 2 + (p.y - me.y) ^ 2 <= rr * rr then mod_rows(f, u) end
    end
  end
end

-- ---------------------------------------------------------------- the item head
local IH = {}
local function ilin(h, n, x, nin, y, nout)
  local A, b = h.t[n .. ".w"], h.t[n .. ".b"]
  for o = 1, nout do y[o] = b[o] end
  for i = 1, nin do
    local xi = x[i]
    local base = (i - 1) * nout
    for o = 1, nout do y[o] = y[o] + xi * A[base + o] end
  end
end
local function item_logits(h, core, ctx, sl)
  local E, SD, Wd = h.E, h.SD, h.W
  local x, u, q, inp, a, phi = IH.x or {}, IH.u or {}, IH.q or {}, IH.inp or {}, IH.a or {}, IH.phi or {}
  IH.x, IH.u, IH.q, IH.inp, IH.a, IH.phi = x, u, q, inp, a, phi
  for i = 1, Wd do x[i] = core[i] end
  for i = 1, 3 do x[Wd + i] = ctx[i] end
  ilin(h, "q1", x, Wd + 3, u, E)
  for i = 1, E do if u[i] < 0 then u[i] = 0 end end
  ilin(h, "q2", u, E, q, E)
  local out = {}
  for k = 0, S_SLOTS - 1 do
    local s = sl[k]
    if not s.usable then out[k + 1] = -1e9
    else
      for i = 1, SD do inp[i] = h.stat[s.id * SD + i] end
      inp[SD + 1] = min(s.charges, 20.0) / 5
      inp[SD + 2] = s.cd / 30
      inp[SD + 3] = 1
      inp[SD + 4] = s.effect and 1 or 0
      inp[SD + 5] = k >= MAIN_SLOTS and 1 or 0
      ilin(h, "phi1", inp, SD + ND, a, E)
      for i = 1, E do if a[i] < 0 then a[i] = 0 end end
      ilin(h, "phi2", a, E, phi, E)
      local d = 0
      for i = 1, E do d = d + q[i] * phi[i] end
      out[k + 1] = d / sqrt(E)
    end
  end
  local nn = {}
  ilin(h, "none", u, E, nn, 1)
  out[S_SLOTS + 1] = nn[1]
  return out
end

local function itemStep(bot, f, typ, step, now)
  local h = S.items
  if S.item_busy_until > 0 then
    local a = S.item_busy
    local finished = now >= S.item_busy_until or not a or n0(call(a, "GetCurrentCharges")) ~= S.item_busy_charges
                     or bot:GetModifierByName("modifier_tango_heal") >= 0
    if not finished then return NOOP end
    S.item_busy_until = -1
  end
  if bot:IsUsingAbility() then return typ end
  local mana, max_mana = f.g[RAZE + NRAZE + 1] * 1000, max(bot:GetMaxMana(), 1.0)
  local sl, abs_ = {}, {}
  local any = false
  for k = 0, S_SLOTS - 1 do
    local a = bot:GetItemInSlot(k)
    local s = {id = 0, charges = 0, cd = 0, effect = false, usable = false}
    sl[k] = s
    if a then
      abs_[k] = a
      s.id = h.id[a:GetName()] or 0
      s.charges = a:GetCurrentCharges()
      s.cd = max(0.0, a:GetCooldownTimeRemaining())
      s.effect = effect_on(bot, s.id)
      s.usable = k < MAIN_SLOTS and h.usable[s.id + 1] > 0 and s.cd <= 0.11 and mana >= h.cost[s.id + 1] - 0.5
                 and (h.need[s.id + 1] <= 0 or s.charges > 0)
      any = any or s.usable
    end
  end
  if not any then return typ end
  local L = item_logits(h, S.st.carry, {f.g[2], f.g[RAZE + NRAZE + 1], mana / max_mana}, sl)
  local top = -1e300
  for i = 1, S_SLOTS + 1 do top = max(top, L[i]) end
  local p = {}
  for i = 1, S_SLOTS + 1 do p[i] = L[i] < -1e8 and 0 or exp(L[i] - top) end
  local c = RNG.discrete(S.item_rng, p, S_SLOTS + 1)
  if c >= S_SLOTS then return typ end
  local a = abs_[c]
  local name = a:GetName()
  if name == "item_tango" or name == "item_tango_single" then
    local trees = bot:GetNearbyTrees(900) or {}
    if #trees == 0 then return typ end
    bot:Action_UseAbilityOnTree(a, trees[1])
    S.item_busy, S.item_busy_charges, S.item_busy_until = a, sl[c].charges, now + 2.5
    typ = NOOP
  else
    bot:Action_UseAbility(a)
  end
  print("LUABOT_ITEM", now, S.team, step, name, sl[c].charges, f.g[2], mana / max_mana)
  return typ
end

-- ---------------------------------------------------------------- the draws
local P = {}
local function pick(v, vo, n, mask, sample, temp)  -- v[vo + 1 .. vo + n]; mask[1..n] or nil; the 0-based choice
  if temp <= 0 then temp = S.temp end
  if S.argmax and not sample then
    local best = -1
    for i = 0, n - 1 do
      if (not mask or mask[i + 1]) and (best < 0 or v[vo + i + 1] > v[vo + best + 1]) then best = i end
    end
    return max(best, 0)
  end
  local top = -1e300
  for i = 1, n do if not mask or mask[i] then top = max(top, v[vo + i]) end end
  for i = 1, n do P[i] = (not mask or mask[i]) and exp((v[vo + i] - top) / temp) or 0 end
  return RNG.discrete(S.rng, P, n)
end

-- ---------------------------------------------------------------- one think
local tmask, types, um, castv = {}, {}, {}, {}
local function think()
  local bot = GetBot()
  if not bot or not bot:IsAlive() then return end
  local pull_at = cfgnum("drill_pull_at", 0)
  if not (pull_at > 0 and cfgnum("drill_pull_attack", 0) > 0) then return end
  local now = DotaTime()
  if S == nil or S.at ~= pull_at then init(bot, now, pull_at) end
  local acting = now >= pull_at
  if now < 0 then return end  -- the whole game from the horn (no inference before it)
  local step = floor((now - S.t0) / STEP_DT + 1e-6)
  if step <= S.last_step then return end
  S.last_step = step
  do  -- history 0: training's isolated 300-step windows, the net's state cleared every RESET_STEPS steps
    local wi = floor(step / RESET_STEPS)
    if wi ~= S.win then
      if S.win ~= nil then S.st = botnet.new_state(NET, S.tmode) end
      S.win = wi
    end
  end
  local R = rows(bot)
  wholeRows(bot, R, step)
  local f = tokens(R, step, acting, bot:GetLocation())
  if S.inv_body then invFeatures(bot, f) else f.inv = {} end
  abilFeatures(bot, f)
  do  -- their hero's modifiers: kept from its seen row (this step's), a remembered row's as last seen
    for k = 1, MAXU - 1 do
      local xo = k * NF
      if f.m[k + 1] and f.x[xo + 2] > 0.5 then
        local q = k * KMOD
        if f.x[xo + 13] > 0.5 then
          if S.mem_on and S.mem_step == step then
            for j = 1, KMOD do S.mem_mi[j] = f.mi[q + j]; S.mem_mk[j] = f.mk[q + j] end
            for j = 1, 3 * KMOD do S.mem_mf[j] = f.mf[3 * q + j] end
          end
        elseif f.x[xo + X_FOG + 1] > 0.5 then
          for j = 1, KMOD do f.mi[q + j] = S.mem_mi[j]; f.mk[q + j] = S.mem_mk[j] end
          for j = 1, 3 * KMOD do f.mf[3 * q + j] = S.mem_mf[j] end
        end
      end
    end
  end
  local o = botnet.step(NET, S.st, f)
  if S.prior ~= 0 then for k = 1, NTYPE do o.type[k] = o.type[k] - S.prior * S.type_prior[k] end end
  o.type[ATTACK + 1] = o.type[ATTACK + 1] + S.attack_bias
  local x = f.x
  local anyt = false
  for k = 0, NTG - 1 do
    if k >= MAXU then  -- a rune spot target (a pickup)
      tmask[k + 1] = f.m[k + 1]
    else
      local xo = k * NF
      local ours, creep = x[xo + 6] < 0.5, x[xo + 3] + x[xo + 4] + x[xo + 5] > 0.5
      -- (bot_net_legal: any of our creeps is a target, not only those under half health: humans also pull aggro by
      -- attacking full-health own creeps)
      tmask[k + 1] = f.m[k + 1] and (not S.legal or not ours or creep)
    end
    anyt = anyt or tmask[k + 1]
  end
  for k = 0, NTYPE - 1 do types[k + 1] = S.types[k] end
  if not anyt then types[ATTACK + 1] = false end
  local can_cast = false
  if o.has_cast and S.cast_on then for sl = 0, NSLOT - 1 do if S.ab_ok[sl] then can_cast = true end end end
  if not can_cast then types[CAST + 1] = false end
  local keep = false
  if o.chg then
    local c = o.chg + S.change_bias
    if S.argmax and not S.gate_sample then keep = c <= 0
    else keep = RNG.uniform(S.rng) >= 1 / (1 + exp(-c)) end
    types[NOOP + 1] = false
    local anyty = false
    for k = 1, NTYPE do anyty = anyty or types[k] end
    if not anyty then keep = true end
  end
  local typ = keep and NOOP or pick(o.type, 0, NTYPE, types, S.type_sample, -1)
  local cell = pick(o.cell, 0, NCELL, nil, S.cell_sample, S.cell_sample and S.cell_temp or -1)
  local target = pick(o.target, 0, NTG, tmask, false, -1)
  if typ == CAST then  -- (one more draw of the stream per cast, all masked: kept so the decisions stay as they were)
    local zero = {false, false, false}
    pick({0, 0, 0}, 0, NRAZE, zero, S.type_sample, -1)
  end
  local swinging = x[14] > 0.5
  if swinging and not S.prev_swing then S.swing_t = now; S.swing_lat = bot:GetLastAttackTime() end
  S.prev_swing = swinging
  if S.commit_swing and swinging and (S.commit_release and bot:GetLastAttackTime() == S.swing_lat or (not S.commit_release and now - S.swing_t < bot:GetAttackPoint()))
     and S.last_type == ATTACK then
    for k = 0, MAXU - 1 do
      if f.m[k + 1] and (S.last_ent == THEM and x[k * NF + 2] > 0.5 or (S.last_ent ~= THEM and f.ent[k + 1] == S.last_ent)) then
        typ = ATTACK; target = k
      end
    end
  end
  if not acting then return end
  if S.items then typ = itemStep(bot, f, typ, step, now) end
  local issued = false
  local loc = bot:GetLocation()
  if typ == MOVE then
    local a, r = floor(cell / NRAD) * 2 * PI / NDIR, RADII[cell % NRAD]
    local px, py, pz = world(loc, r * cos(a), r * sin(a))
    bot:Action_MoveToLocation(Vector(px, py, pz))
    S.last_px = along(loc) + r * cos(a)
    S.last_py = across(loc) + r * sin(a)
    issued = true
  elseif typ == ATTACK and f.m[target + 1] and runeEnt(f.ent[target + 1]) then  -- a rune spot target, its pickup
    issued = rune_pick(bot, f.ent[target + 1] - RUNE_ENT)
  elseif typ == ATTACK then
    local u = f.unit[target + 1]
    if f.m[target + 1] and u and u:CanBeSeen() then
      bot:Action_AttackUnit(u, false)
      issued = true
    end
  elseif typ == HOLD or typ == STOP then
    bot:Action_ClearActions(true)
    issued = true
  elseif typ == CAST and can_cast then
    local okm = {}
    for sl = 0, NSLOT - 1 do okm[sl + 1] = S.ab_ok[sl] end
    local sl = pick(o.slot, 0, NSLOT, okm, S.type_sample, -1)
    local name = S.ab_name[sl]
    local a = name ~= "" and bot:GetAbilityByName(name) or nil
    if a then
      local bits = S.ab_bits[sl]
      local u, c = -1, -1
      if floor(bits / 2) % 2 == 1 then
        for k = 0, MAXU - 1 do
          local un = f.unit[k + 1]
          um[k + 1] = f.m[k + 1] and un ~= nil and (k == 0 or un:CanBeSeen())
        end
        u = pick(o.cast_unit, sl * MAXU, MAXU, um, false, -1)
        if u >= 0 and um[u + 1] then
          bot:Action_UseAbilityOnEntity(a, f.unit[u + 1])
          issued = true
        end
      elseif floor(bits / 4) % 2 == 1 then
        c = pick(o.cast_cell, sl * NCELL, NCELL, nil, false, -1)
        local an, r = floor(c / NRAD) * 2 * PI / NDIR, RADII[c % NRAD]
        local px, py, pz = world(loc, r * cos(an), r * sin(an))
        bot:Action_UseAbilityOnLocation(a, Vector(px, py, pz))
        issued = true
      else
        bot:Action_UseAbility(a)
        issued = true
      end
      print("LUABOT_CAST", now, S.team, step, name, u, c)
    end
  end
  if issued then
    local ent = -1
    if typ == ATTACK then ent = (target < MAXU and x[target * NF + 2] > 0.5) and THEM or f.ent[target + 1] end
    if typ ~= S.last_type or ent ~= S.last_ent then S.last_change = step end
    S.last_type = typ; S.last_cell = typ == MOVE and cell or -1; S.last_ent = ent
  end
end

function Think()
  think()
end
