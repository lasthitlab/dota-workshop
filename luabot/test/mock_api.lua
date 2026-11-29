-- mock_api.lua: a small deterministic stand-in for the bot API, enough for luabot.lua to run a mid-lane minute.
-- Two heroes (and an illusion of theirs, which the bot must not list), two creep waves walking and fighting, four mid
-- towers, a few items, abilities and modifiers. The world reacts to the bot's orders (moves and attacks), so a change
-- in the bot's decisions changes the world after it. MOCK.log collects the orders ("t step order args"). Not a game:
-- positions and damage follow simple rules only.
-- Globals read: MOCK_HERO, MOCK_THEM (our and their hero's key in HEROES, default nevermore), MOCK_SEED.
MOCK = {log = {}, t = -1.0, seed = MOCK_SEED or 1}
local lcg = MOCK.seed
local function rnd() lcg = (lcg * 1103515245 + 12345) % 2147483648; return lcg / 2147483648 end
local floor, sqrt = math.floor, math.sqrt

TEAM_RADIANT, TEAM_DIRE = 2, 3
TOWER_MID_1, TOWER_MID_2 = 1, 4
BOT_MODE_NONE = 0
UNIT_LIST_ENEMY_HEROES, UNIT_LIST_ALLIED_CREEPS, UNIT_LIST_ENEMY_CREEPS = 1, 2, 3
UNIT_LIST_ALLIED_BUILDINGS, UNIT_LIST_ENEMY_BUILDINGS = 4, 5
RUNE_POWERUP_1, RUNE_POWERUP_2 = 0, 1
RUNE_DOUBLEDAMAGE, RUNE_HASTE, RUNE_BOUNTY = 0, 1, 5
RUNE_STATUS_AVAILABLE, RUNE_STATUS_MISSING, RUNE_STATUS_UNKNOWN = 1, 2, 0

function Vector(x, y, z) return {x = x, y = y, z = z or 0} end

local Unit = {}
Unit.__index = Unit
local units = {}
local function unit(o)
  o.hp = o.hp or o.mhp
  o.mana, o.mmana = o.mana or 300, o.mmana or 300
  o.alive, o.facing, o.lat, o.mods, o.items, o.abil = true, o.facing or 0, -10, o.mods or {}, o.items or {}, o.abil or {}
  setmetatable(o, Unit)
  units[#units + 1] = o
  return o
end
function Unit:GetLocation() return Vector(self.x, self.y, self.z or 128) end
function Unit:GetHealth() return self.hp end
function Unit:GetMaxHealth() return self.mhp end
function Unit:GetMana() return self.mana end
function Unit:GetMaxMana() return self.mmana end
function Unit:GetHealthRegen() return 2.25 end
function Unit:GetManaRegen() return 0.9 end
function Unit:IsAlive() return self.alive end
function Unit:IsNull() return false end
function Unit:CanBeSeen() return self.seen ~= false end
function Unit:GetTeam() return self.team end
function Unit:GetUnitName() return self.name end
function Unit:GetPlayerID() return self.pid or -1 end
function Unit:IsHero() return self.hero == true end
function Unit:IsTower() return self.tower == true end
function Unit:IsIllusion() return self.illusion == true end
function Unit:GetLevel() return self.level or 1 end
function Unit:GetFacing() return self.facing end
function Unit:GetAttackDamage() return self.dmg end
function Unit:GetAttackPoint() return self.apt or 0.5 end
function Unit:GetAttackProjectileSpeed() return self.pspeed or 900 end
function Unit:GetAttackRange() return self.range end
function Unit:GetSecondsPerAttack() return self.spa or 1.0 end
function Unit:GetLastAttackTime() return self.lat end
function Unit:GetAnimActivity() return self.act or 1500 end
function Unit:IsUsingAbility() return false end
function Unit:GetIncomingTrackingProjectiles()
  local out = {}
  for _, u in ipairs(units) do
    if u.alive and u.target == self and u.range > 300 and MOCK.t - u.lat < 0.4 then
      out[#out + 1] = {is_attack = true, caster = u, location = u:GetLocation()}
    end
  end
  return out
end
function Unit:GetModifierList() local l = {} for k in pairs(self.mods) do l[#l + 1] = k end table.sort(l) return l end
function Unit:GetModifierByName(n)
  local l = self:GetModifierList()
  for i, k in ipairs(l) do if k == n then return i - 1 end end
  return -1
end
function Unit:GetModifierRemainingDuration(i) local n = self:GetModifierList()[i + 1]; return n and self.mods[n][1] or -1 end
function Unit:GetModifierStackCount(i) local n = self:GetModifierList()[i + 1]; return n and self.mods[n][2] or 0 end
function Unit:GetAbilityInSlot(s) return self.abil[s + 1] end
function Unit:GetAbilityByName(n) for _, a in ipairs(self.abil) do if a.name == n then return a end end return nil end
function Unit:GetItemInSlot(k) return self.items[k + 1] end
local function dist(a, b) return sqrt((a.x - b.x) ^ 2 + (a.y - b.y) ^ 2) end
function Unit:GetNearbyHeroes(r, enemies)
  local out = {}
  for _, u in ipairs(units) do
    if u.hero and u.alive and u ~= self and ((u.team ~= self.team) == enemies) and dist(u, self) <= r then out[#out + 1] = u end
  end
  return out
end
function Unit:GetNearbyLaneCreeps(r, enemies)
  local out = {}
  for _, u in ipairs(units) do
    if u.creep and u.alive and ((u.team ~= self.team) == enemies) and dist(u, self) <= r then out[#out + 1] = u end
  end
  return out
end
function Unit:GetNearbyTrees() return {17, 18} end
local function order(self, what, ...)
  if self ~= MOCK.bot then return end
  local a = {...}
  for i, v in ipairs(a) do
    if getmetatable(v) == Unit then a[i] = v.name .. "@" .. string.format("%.0f,%.0f", v.x, v.y)
    elseif type(v) == "table" and v.x then a[i] = string.format("%.2f,%.2f", v.x, v.y)
    elseif type(v) == "table" then a[i] = v.name or "?" else a[i] = tostring(v) end
  end
  MOCK.log[#MOCK.log + 1] = string.format("%.2f %s %s", MOCK.t, what, table.concat(a, " "))
  MOCK.order = {what, ...}
end
function Unit:Action_MoveToLocation(v) order(self, "move", v) end
function Unit:Action_AttackUnit(u, once) order(self, "attack", u) end
function Unit:Action_ClearActions() order(self, "clear") end
function Unit:Action_UseAbility(a) order(self, "cast", a) end
function Unit:Action_UseAbilityOnEntity(a, u) order(self, "cast_unit", a, u) end
function Unit:Action_UseAbilityOnLocation(a, v) order(self, "cast_loc", a, v) end
function Unit:Action_UseAbilityOnTree(a, t) order(self, "cast_tree", a, t) end
function Unit:Action_PickUpRune(r) order(self, "rune", r) end

local Abil = {}
Abil.__index = Abil
local function abil(name, lvl, mana) return setmetatable({name = name, lvl = lvl, mana = mana or 0, cd = 0, charges = 0}, Abil) end
function Abil:GetName() return self.name end
function Abil:GetLevel() return self.lvl end
function Abil:GetCooldownTimeRemaining() return self.cd end
function Abil:GetManaCost() return self.mana end
function Abil:GetCurrentCharges() return self.charges end
function Abil:IsFullyCastable() return self.lvl > 0 and self.cd <= 0 end
function Abil:IsHidden() return false end
function Abil:IsActivated() return true end
function Abil:IsInAbilityPhase() return false end
function Abil:GetToggleState() return false end
function Abil:GetAutoCastState() return false end

-- the heroes the mock can play: their 6 ability slots ({name, level, mana}), a modifier of their own, attack values
local HEROES = {
  nevermore = {abil = {{"nevermore_shadowraze1", 1, 75}, {"nevermore_shadowraze2", 1, 75}, {"nevermore_shadowraze3", 1, 75},
                       {"nevermore_necromastery", 1}, {"nevermore_dark_lord", 0}, {"nevermore_requiem", 0, 150}},
               mod = "modifier_nevermore_necromastery", range = 500, pspeed = 1200, apt = 0.5},
  queenofpain = {abil = {{"queenofpain_shadow_strike", 1, 110}, {"queenofpain_blink", 0, 60}, {"queenofpain_scream_of_pain", 1, 95},
                         {"queenofpain_sonic_wave", 0, 250}, {"generic_hidden", 0}, {"generic_hidden", 0}},
                 mod = "modifier_queenofpain_shadow_strike", range = 550, pspeed = 1500, apt = 0.56},
}
local function hero(key, o)
  local h = assert(HEROES[key], "mock_api: no hero " .. tostring(key))
  o.name, o.hero, o.range, o.pspeed, o.apt, o.spa = "npc_dota_hero_" .. key, true, h.range, h.pspeed, h.apt, 1.6
  o.abil = {}
  for i, a in ipairs(h.abil) do o.abil[i] = abil(a[1], a[2], a[3]) end
  o.mods = o.mods or {}
  o.mods[h.mod] = {-1, 3}
  return unit(o)
end
local tango = abil("item_tango", 1); tango.charges = 3
local flask = abil("item_flask", 1); flask.charges = 1
MOCK.bot = hero(MOCK_HERO or "nevermore", {team = TEAM_RADIANT, pid = 0, x = -1200, y = -1100, mhp = 600, hp = 560, dmg = 52,
                items = {tango, flask, abil("item_branches", 1)}})
local them = hero(MOCK_THEM or "nevermore", {team = TEAM_DIRE, pid = 5, x = 600, y = 500, mhp = 600, dmg = 50,
                  mods = {modifier_tango_heal = {8, 0}}})
local them_ill = hero(MOCK_THEM or "nevermore", {team = TEAM_DIRE, pid = 5, x = 450, y = 350, mhp = 600, dmg = 50, illusion = true})
local towers = {}
for _, d in ipairs({{TEAM_RADIANT, 1, -1544, -1408}, {TEAM_RADIANT, 2, -4672, -4016}, {TEAM_DIRE, 1, 524, 652},
                    {TEAM_DIRE, 2, 4100, 3500}}) do
  towers[d[1] * 10 + d[2]] = unit{name = "npc_dota_" .. (d[1] == TEAM_RADIANT and "goodguys" or "badguys") .. "_tower" .. d[2] .. "_mid",
    team = d[1], tower = true, x = d[3], y = d[4], mhp = 1800, dmg = 90, range = 700, pspeed = 750, spa = 0.818, apt = 0.6}
end
local function wave()
  for i = 1, 4 do
    for _, side in ipairs({TEAM_RADIANT, TEAM_DIRE}) do
      local s = side == TEAM_RADIANT and -1 or 1
      local ranged = i == 4
      unit{name = "npc_dota_creep_" .. (side == TEAM_RADIANT and "goodguys" or "badguys") .. (ranged and "_ranged" or "_melee"),
           team = side, creep = true, x = s * (300 + 40 * i) + 30 * rnd(), y = s * (300 + 40 * i) + 30 * rnd(),
           mhp = ranged and 300 or 550, dmg = ranged and 23 or 21, range = ranged and 500 or 100, pspeed = 900, spa = 1.0,
           apt = 0.5, seen = not (side == TEAM_DIRE and rnd() < 0.1)}
    end
  end
end
wave()
function GetBot() return MOCK.bot end
function DotaTime() return MOCK.t end
function GameTime() return MOCK.t + 90 end
function GetTimeOfDay() return (MOCK.t / 600 + 0.25) % 1 end
function GetTower(team, which) return towers[team * 10 + (which == TOWER_MID_1 and 1 or 2)] end
function GetOpposingTeam() return TEAM_DIRE end
function GetTeamPlayers(team) return team == TEAM_DIRE and {5} or {0} end
function GetSelectedHeroName(pid) return pid == 5 and them.name or MOCK.bot.name end
function IsHeroAlive(pid) return pid == 5 and them.alive or MOCK.bot.alive end
function GetRuneStatus(r) return MOCK.t > 0 and (floor(MOCK.t / 120) % 2 == 0 and RUNE_STATUS_AVAILABLE or RUNE_STATUS_MISSING) or RUNE_STATUS_UNKNOWN end
function GetRuneType(r) return r == 0 and RUNE_HASTE or RUNE_DOUBLEDAMAGE end
function GetRuneTimeSinceSeen(r) return 3.5 end
function GetUnitList(k)
  local out = {}
  for _, u in ipairs(units) do
    if u.alive then
      local enemy = u.team ~= TEAM_RADIANT
      if (k == UNIT_LIST_ENEMY_HEROES and u.hero and enemy) or (k == UNIT_LIST_ALLIED_CREEPS and u.creep and not enemy)
         or (k == UNIT_LIST_ENEMY_CREEPS and u.creep and enemy) or (k == UNIT_LIST_ALLIED_BUILDINGS and u.tower and not enemy)
         or (k == UNIT_LIST_ENEMY_BUILDINGS and u.tower and enemy) then out[#out + 1] = u end
    end
  end
  return out
end

-- one world tick of dt seconds: orders, walking, attacks, deaths, a new wave every 30 s
function MOCK.tick(dt)
  MOCK.t = MOCK.t + dt
  local b, o = MOCK.bot, MOCK.order
  if o and o[1] == "move" then
    local d = dist(b, o[2]); local s = math.min(1, 31 / math.max(d, 1))
    b.x, b.y = b.x + (o[2].x - b.x) * s, b.y + (o[2].y - b.y) * s
    b.facing = math.deg(math.atan2(o[2].y - b.y, o[2].x - b.x)) % 360
  elseif o and o[1] == "attack" then b.target = o[2] else b.target = nil end
  for _, a in ipairs(b.abil) do a.cd = math.max(0, a.cd - dt) end
  them.x, them.y = them.x + 20 * (rnd() - 0.5), them.y + 20 * (rnd() - 0.5)
  for _, u in ipairs(units) do
    if u.alive and u.creep then
      local foe, fd = nil, 1e9
      for _, v in ipairs(units) do
        if v.alive and v.team ~= u.team and (v.creep or v.tower) then local d = dist(u, v); if d < fd then foe, fd = v, d end end
      end
      if foe and fd > u.range then
        local s = 32 / fd; u.x, u.y = u.x + (foe.x - u.x) * s, u.y + (foe.y - u.y) * s; u.target = nil
      else u.target = foe end
    end
    local t = u.target
    if u.alive and t and t.alive and dist(u, t) <= u.range + 50 and MOCK.t - u.lat >= u.spa then
      u.lat = MOCK.t
      t.hp = t.hp - u.dmg * (0.8 + 0.4 * rnd())
      u.act = 1503
      if t.hp <= 0 then t.alive = false; t.hp = 0; if u == b then MOCK.log[#MOCK.log + 1] = string.format("%.2f kill %s", MOCK.t, t.name) end end
    else u.act = 1500 end
  end
  if MOCK.t > 0 and floor(MOCK.t / 30) ~= floor((MOCK.t - dt) / 30) then wave() end
end
