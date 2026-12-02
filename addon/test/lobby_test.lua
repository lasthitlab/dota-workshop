-- lobby_test.lua: plain Lua 5.1 tests of Lobby.Validate / ResolveSeed / BotConfigsFor and BotStat aggregation.
-- No engine: run by test/run_lua_checks.py (LuaJIT 2.1, JIT off), or any lua5.1/luajit as:  lua -e 'VSCRIPTS="game/scripts/vscripts/"' test/lobby_test.lua  (from addon/).
local DIR = VSCRIPTS or "game/scripts/vscripts/"
dofile(DIR .. "lobby.lua")
dofile(DIR .. "botstat.lua")

local passed, failed = 0, 0
local function check(name, cond, detail)
	if cond then
		passed = passed + 1
	else
		failed = failed + 1
		print("FAIL " .. name .. (detail and (": " .. detail) or ""))
	end
end
local function ok_is(name, key, value, want, state)
	local ok, v = Lobby.Validate(key, value, state)
	check(name, ok == true and v == want, "got " .. tostring(ok) .. ", " .. tostring(v) .. " want " .. tostring(want))
end
local function rejects(name, key, value, want_err, state)
	local ok, err = Lobby.Validate(key, value, state)
	check(name, ok == false and (want_err == nil or err == want_err), "got " .. tostring(ok) .. ", " .. tostring(err))
end
local function near(a, b) return math.abs(a - b) < 1e-9 end

-- enums
ok_is("mode hvb", "mode", "hvb", "hvb")
ok_is("mode bvb", "mode", "bvb", "bvb")
rejects("mode bad", "mode", "ffa", "bad_value")
rejects("mode number", "mode", 1, "bad_value")
ok_is("team dire", "human_team", "dire", "dire")
rejects("team bad", "human_team", "neutral", "bad_value")
ok_is("precision exact", "precision", "exact", "exact")
rejects("precision bad", "precision", "int4", "bad_value")
local models0 = Lobby.MODELS
Lobby.MODELS = { "w64", "mymodel" }
ok_is("model listed", "model", "mymodel", "mymodel")
rejects("model unlisted", "model", "l4h", "bad_value")
rejects("model number", "model", 1, "bad_value")
check("model index", Lobby.ModelIndex("w64") == 0 and Lobby.ModelIndex("mymodel") == 1 and Lobby.ModelIndex("x") == nil)
Lobby.MODELS = models0

-- heroes (9 trained mid heroes)
check("9 heroes", #Lobby.HEROES == 9, tostring(#Lobby.HEROES))
for _, k in ipairs({ "human_hero", "bot1_hero", "bot2_hero" }) do
	ok_is(k .. " sf", k, "npc_dota_hero_nevermore", "npc_dota_hero_nevermore")
	ok_is(k .. " od", k, "npc_dota_hero_obsidian_destroyer", "npc_dota_hero_obsidian_destroyer")
	ok_is(k .. " qop", k, "npc_dota_hero_queenofpain", "npc_dota_hero_queenofpain")
	ok_is(k .. " invoker", k, "npc_dota_hero_invoker", "npc_dota_hero_invoker")
	ok_is(k .. " storm", k, "npc_dota_hero_storm_spirit", "npc_dota_hero_storm_spirit")
	ok_is(k .. " void", k, "npc_dota_hero_void_spirit", "npc_dota_hero_void_spirit")
	ok_is(k .. " zuus", k, "npc_dota_hero_zuus", "npc_dota_hero_zuus")
	rejects(k .. " axe", k, "npc_dota_hero_axe", "bad_hero")
	rejects(k .. " nil", k, nil, "bad_hero")
end

-- temperature: clamp, snap to 0.05, 2 decimals, strings accepted, NaN/inf rejected
ok_is("temp default", "temperature", 0.7, 0.7)
ok_is("temp clamp low", "temperature", 0.1, 0.3)
ok_is("temp clamp high", "temperature", 9, 1.5)
ok_is("temp snap up", "temperature", 0.73, 0.75)
ok_is("temp snap down", "temperature", 0.72, 0.7)
ok_is("temp string", "temperature", "1.05", 1.05)
ok_is("temp max exact", "temperature", 1.5, 1.5)
rejects("temp nan", "temperature", 0 / 0, "bad_number")
rejects("temp inf", "temperature", math.huge, "bad_number")
rejects("temp text", "temperature", "hot", "bad_number")
rejects("temp table", "temperature", {}, "bad_number")
for i = 0, 24 do -- every slider stop maps to itself
	local t = math.floor((0.3 + i * 0.05) * 100 + 0.5) / 100
	local ok, v = Lobby.Validate("temperature", t, nil)
	check("temp stop " .. t, ok and near(v, t), tostring(v))
end

-- seed
ok_is("seed empty = random", "seed", "", -1)
ok_is("seed nil = random", "seed", nil, -1)
ok_is("seed -1 = random", "seed", -1, -1)
ok_is("seed 'random'", "seed", "random", -1)
ok_is("seed 0", "seed", "0", 0)
ok_is("seed 42 str", "seed", "42", 42)
ok_is("seed 42 spaces", "seed", " 42 ", 42)
ok_is("seed 42 num", "seed", 42, 42)
ok_is("seed max", "seed", "2147483647", 2147483647)
rejects("seed too big", "seed", "2147483648", "bad_seed")
rejects("seed negative", "seed", "-5", "bad_seed")
rejects("seed float", "seed", 1.5, "bad_seed")
rejects("seed float str", "seed", "1.5", "bad_seed")
rejects("seed hex", "seed", "0" .. "x10", "bad_seed")  -- (a hex literal)
rejects("seed text", "seed", "abc", "bad_seed")

-- keys / lock
rejects("unknown key", "locked", true, "bad_key")
rejects("unknown key 2", "seed_used", 5, "bad_key")
rejects("non-string key", 3, "x", "bad_key")
rejects("locked state", "mode", "bvb", "locked", { locked = true })
ok_is("unlocked state", "mode", "bvb", "bvb", { locked = false })

-- ResolveSeed
check("resolve fixed", Lobby.ResolveSeed(7, function() return 99 end) == 7)
check("resolve random", Lobby.ResolveSeed(-1, function(a, b) return b end) == Lobby.SEED_MAX)

-- BotConfigsFor
local s = {}
for k, v in pairs(Lobby.DEFAULTS) do s[k] = v end
s.locked, s.seed_used, s.human_team, s.bot1_hero, s.precision = true, 10, "radiant", "npc_dota_hero_lina", "fast"
local c = Lobby.BotConfigsFor(s)
check("hvb one bot", #c == 1)
check("hvb bot on dire", c[1].team == 3 and c[1].team_name == "dire")
check("hvb bot hero", c[1].hero == "npc_dota_hero_lina")
check("hvb int8", c[1].int8 == true and c[1].seed == 10 and c[1].temperature == 0.5)
s.human_team = "dire"
check("hvb human dire -> bot radiant", Lobby.BotConfigsFor(s)[1].team == 2)
s.mode, s.bot2_hero, s.precision = "bvb", "npc_dota_hero_dragon_knight", "exact"
c = Lobby.BotConfigsFor(s)
check("bvb two bots", #c == 2)
check("bvb radiant/dire", c[1].team == 2 and c[2].team == 3)
check("bvb heroes", c[1].hero == "npc_dota_hero_lina" and c[2].hero == "npc_dota_hero_dragon_knight")
check("bvb seeds", c[1].seed == 10 and c[2].seed == 11)
check("bvb exact", c[1].int8 == false and c[2].precision == "exact")
check("default model", c[1].model == Lobby.MODELS[1] and c[1].model_index == 0 and c[2].model_index == 0)
Lobby.MODELS = { "w64", "mymodel" }
s.model = "mymodel"
c = Lobby.BotConfigsFor(s)
check("model choice", c[1].model == "mymodel" and c[1].model_index == 1 and c[2].model_index == 1)
Lobby.MODELS = models0

-- BotStat: aggregation, p95, throttling (fake clock / writer)
local now, writes = 0, {}
BotStat.clock = function() return now end
BotStat.write = function(key, value) writes[#writes + 1] = { key = key, value = value } end
BotStat.bots = {}
BotStat.Report(3, { hero = "npc_dota_hero_nevermore", team = "dire", temperature = 0.7, precision = "fast", step_ms = 10 })
check("first report writes", #writes == 1 and writes[1].key == "3")
for i = 1, 99 do
	now = i * 0.01 -- 1 s total: throttled
	BotStat.Report(3, { step_ms = (i % 100) + 1 })
end
check("throttled within 2 s", #writes == 1, tostring(#writes))
now = 2.5
BotStat.Report(3, { step_ms = 50 })
check("writes after 2 s", #writes == 2, tostring(#writes))
local row = writes[2].value
check("steps counted", row.steps == 101, tostring(row.steps))
check("window", row.window == 101, tostring(row.window))
check("max", row.max_ms == 100, tostring(row.max_ms))
check("p95", row.p95_ms == 95 or row.p95_ms == 96, tostring(row.p95_ms))
check("hero kept", row.hero == "npc_dota_hero_nevermore" and row.team == "dire" and row.precision == "fast")
for i = 1, 600 do BotStat.Report(4, { step_ms = i }) end
local b = BotStat.bots[4]
local mean, p95, max, n = BotStat.Summary(b)
check("ring window capped", n == BotStat.WINDOW, tostring(n))
check("ring keeps the last 256", max == 600 and near(mean, (345 + 600) / 2), mean .. " " .. max)
check("ring p95", p95 == 345 + math.ceil(0.95 * 256) - 1, tostring(p95))
-- size: a row's fields are scalars only
local fields = 0
for _, v in pairs(row) do
	fields = fields + 1
	check("scalar field", type(v) ~= "table")
end
check("row small", fields <= 16, tostring(fields))

print(string.format("lobby_test: %d passed, %d failed", passed, failed))
if failed > 0 then error("lobby_test failed") end
