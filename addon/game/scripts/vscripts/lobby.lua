-- lobby.lua: the custom game setup state machine (server side, the only writer of net table "lobby").
--
-- INTERFACE FOR THE BOT RUNTIME (bot_runtime.lua; the bot itself is luabot/rt, not part of this file)
--   Lobby.Get()          -> a copy of the settings table (fields below). Valid any time; final once settings.locked.
--   Lobby.BotConfigs()   -> after Start: the bots to create, in order, each
--                             { slot = 1|2, team = DOTA_TEAM_GOODGUYS|DOTA_TEAM_BADGUYS, team_name = "radiant"|"dire",
--                               hero = "npc_dota_hero_*", temperature = 0.3..1.5, precision = "fast"|"exact",
--                               int8 = true|false (precision == "fast"), model = a Lobby.MODELS stem,
--                               model_index = its 0-based index, seed = integer >= 0 }
--                           Human vs Bot: one bot on the side opposite the human. Bot vs Bot: slot 1 Radiant, slot 2 Dire.
--                           Bot seeds are seed_used + slot - 1, so one lobby seed fixes both bots' draws.
--   Lobby.OnLocked(fn)   -> fn(settings) once, when the host presses Start (immediately if already locked).
--   BotStat.Report(playerId, fields)  (botstat.lua) per decision step, for the HUD.
--   The bot runs in the bot VM (standard bot API), which cannot call these server functions: bot_runtime.lua passes
--   the settings over as modifier stack counts and measures the step times from the server side.
--
-- Settings (net table lobby/settings; shape mirrored in src/common/net_tables.d.ts EvLobbySettings):
--   mode "hvb"|"bvb", human_team "radiant"|"dire", human_hero, bot1_hero, bot2_hero, temperature (0.3..1.5, step 0.05),
--   precision "fast"|"exact", model (a Lobby.MODELS stem), seed (-1 = random), seed_used (-1 until Start), locked, host_id, rev, last_error.
--
-- Events (src/common/events.d.ts): lobby_set {key, value} and lobby_start {} from Panorama; both host-only.
-- Lobby.Validate(key, value, state) is pure (no engine calls) and unit-tested by test/lobby_test.lua.

Lobby = Lobby or {}

Lobby.HEROES = {
	{ name = "npc_dota_hero_nevermore", trained = true },
	{ name = "npc_dota_hero_lina", trained = true },
	{ name = "npc_dota_hero_queenofpain", trained = true },
	{ name = "npc_dota_hero_invoker", trained = true },
	{ name = "npc_dota_hero_storm_spirit", trained = true },
	{ name = "npc_dota_hero_void_spirit", trained = true },
	{ name = "npc_dota_hero_obsidian_destroyer", trained = true },
	{ name = "npc_dota_hero_dragon_knight", trained = true },
	{ name = "npc_dota_hero_zuus", trained = true },
}
-- The models the bot can run (a choice in the lobby): stems of worker_runtime/<stem>_net.lua + _tab.lua, in order; the
-- first is the default. integ/assemble.sh STEMS writes them into bot_models.lua (outside the game, e.g.
-- test/lobby_test.lua: w64 only). The bot reads the same file and gets the choice as an index (channel cfg).
Lobby.MODELS = { "w64" }
do
	local ok, list = pcall(require, "bot_models")
	if ok and type(list) == "table" and #list > 0 then Lobby.MODELS = list end
end
Lobby.TEMP_MIN = 0.3
Lobby.TEMP_MAX = 1.5
Lobby.TEMP_STEP = 0.05
Lobby.TEMP_DEFAULT = 0.5
Lobby.SEED_MAX = 2147483647
Lobby.PRE_GAME_S = 30 -- the lane spawners build the first wave over the 30 s of pre-game before the horn; with 10 s
-- only 8-9 of 24 creeps were out at the horn, and neither the strategy time nor hero_demo's dota_spawn_creeps (a
-- cheat: no effect with sv_cheats 0) helps. So: 30 s pre-game, no strategy screen (the same total wait; the human buys
-- in the pre-game: universal shop, courier).
Lobby.STRATEGY_S = 0

Lobby.DEFAULTS = {
	mode = "hvb",
	human_team = "radiant",
	human_hero = "npc_dota_hero_nevermore",
	bot1_hero = "npc_dota_hero_nevermore",
	bot2_hero = "npc_dota_hero_nevermore",
	temperature = Lobby.TEMP_DEFAULT,
	precision = "fast",
	model = Lobby.MODELS[1],
	seed = -1,
	seed_used = -1,
	locked = false,
	host_id = -1,
	rev = 0,
	last_error = "",
}

local ENUMS = {
	mode = { hvb = true, bvb = true },
	human_team = { radiant = true, dire = true },
	precision = { fast = true, exact = true },
}
local HERO_KEYS = { human_hero = true, bot1_hero = true, bot2_hero = true }

local function is_hero(name)
	for _, h in ipairs(Lobby.HEROES) do
		if h.name == name then return true end
	end
	return false
end

local function copy(t)
	local c = {}
	for k, v in pairs(t) do c[k] = v end
	return c
end

-- Lobby.ModelIndex(stem) -> its 0-based index in Lobby.MODELS, or nil. Pure.
function Lobby.ModelIndex(stem)
	for i, m in ipairs(Lobby.MODELS) do if m == stem then return i - 1 end end
	return nil
end

-- Lobby.Validate(key, value, state) -> true, normalized_value | false, error_token
-- Pure: depends only on its arguments and the constants above. `state` may be nil (treated as unlocked).
-- Error tokens are short ASCII ids, shown on the host's status line.
function Lobby.Validate(key, value, state)
	if state ~= nil and state.locked then return false, "locked" end
	if type(key) ~= "string" then return false, "bad_key" end

	if ENUMS[key] then
		if type(value) ~= "string" or not ENUMS[key][value] then return false, "bad_value" end
		return true, value
	end

	if HERO_KEYS[key] then
		if type(value) ~= "string" or not is_hero(value) then return false, "bad_hero" end
		return true, value
	end

	if key == "model" then
		if type(value) ~= "string" or Lobby.ModelIndex(value) == nil then return false, "bad_value" end
		return true, value
	end

	if key == "temperature" then
		local t = value
		if type(t) == "string" then t = tonumber(t) end
		if type(t) ~= "number" or t ~= t or t == math.huge or t == -math.huge then return false, "bad_number" end
		if t < Lobby.TEMP_MIN then t = Lobby.TEMP_MIN end
		if t > Lobby.TEMP_MAX then t = Lobby.TEMP_MAX end
		-- Snap to the slider's step from TEMP_MIN, then round to 2 decimals so 0.7 stays 0.7 on the wire.
		local steps = math.floor((t - Lobby.TEMP_MIN) / Lobby.TEMP_STEP + 0.5)
		t = Lobby.TEMP_MIN + steps * Lobby.TEMP_STEP
		t = math.floor(t * 100 + 0.5) / 100
		if t > Lobby.TEMP_MAX then t = Lobby.TEMP_MAX end
		return true, t
	end

	if key == "seed" then
		-- "" / nil / -1 / "random" = random; otherwise a non-negative integer (string or number) <= SEED_MAX.
		if value == nil or value == "" or value == -1 or value == "-1" or value == "random" then return true, -1 end
		local s = value
		if type(s) == "string" then
			if not s:match("^%s*%d+%s*$") then return false, "bad_seed" end
			s = tonumber(s)
		end
		if type(s) ~= "number" or s ~= s or s < 0 or s > Lobby.SEED_MAX or s ~= math.floor(s) then
			return false, "bad_seed"
		end
		return true, s
	end

	return false, "bad_key"
end

-- Lobby.ResolveSeed(seed, rand) -> the seed to use: `seed` if >= 0, else rand(0, SEED_MAX). Pure given `rand`.
function Lobby.ResolveSeed(seed, rand)
	if type(seed) == "number" and seed >= 0 then return seed end
	return rand(0, Lobby.SEED_MAX)
end

-- Lobby.BotConfigsFor(state) -> list of bot configs (see the header). Pure.
function Lobby.BotConfigsFor(state)
	local radiant, dire = 2, 3 -- DOTA_TEAM_GOODGUYS, DOTA_TEAM_BADGUYS (literal so the tests run outside the game)
	local function cfg(slot, team_name, hero)
		return {
			slot = slot,
			team = team_name == "radiant" and radiant or dire,
			team_name = team_name,
			hero = hero,
			temperature = state.temperature,
			precision = state.precision,
			int8 = state.precision == "fast",
			model = state.model,
			model_index = Lobby.ModelIndex(state.model) or 0,
			seed = (state.seed_used >= 0 and state.seed_used or 0) + slot - 1,
		}
	end
	if state.mode == "bvb" then
		return { cfg(1, "radiant", state.bot1_hero), cfg(2, "dire", state.bot2_hero) }
	end
	local bot_side = state.human_team == "radiant" and "dire" or "radiant"
	return { cfg(1, bot_side, state.bot1_hero) }
end

---------------------------------------------------------------------------------------------------------------------
-- Engine-facing part (needs CustomNetTables, PlayerResource, GameRules, CustomGameEventManager).

Lobby.state = Lobby.state or copy(Lobby.DEFAULTS)
Lobby.locked_listeners = Lobby.locked_listeners or {}

function Lobby.Get()
	return copy(Lobby.state)
end

function Lobby.BotConfigs()
	if not Lobby.state.locked then return {} end
	return Lobby.BotConfigsFor(Lobby.state)
end

function Lobby.OnLocked(fn)
	if Lobby.state.locked then
		fn(Lobby.Get())
	else
		table.insert(Lobby.locked_listeners, fn)
	end
end

local function publish()
	Lobby.state.rev = Lobby.state.rev + 1
	CustomNetTables:SetTableValue("lobby", "settings", Lobby.state)
end

local function publish_options()
	local heroes = {}
	for i, h in ipairs(Lobby.HEROES) do heroes[i] = { name = h.name, trained = h.trained } end
	CustomNetTables:SetTableValue("lobby", "options", {
		heroes = heroes,
		temp_min = Lobby.TEMP_MIN,
		temp_max = Lobby.TEMP_MAX,
		temp_step = Lobby.TEMP_STEP,
		temp_default = Lobby.TEMP_DEFAULT,
		seed_max = Lobby.SEED_MAX,
		models = Lobby.MODELS,
	})
end

-- Host check from the engine-supplied PlayerID of the event (clients cannot forge it).
local function is_host(player_id)
	if player_id == nil or player_id < 0 then return false end
	local player = PlayerResource:GetPlayer(player_id)
	if player == nil then return false end
	return GameRules:PlayerHasCustomGameHostPrivileges(player)
end

local function note_host(player_id)
	if Lobby.state.host_id ~= player_id then
		Lobby.state.host_id = player_id
		return true
	end
	return false
end

function Lobby.OnSet(_, event)
	local pid = event.PlayerID
	if not is_host(pid) then
		print("[lhl] lobby_set refused: player " .. tostring(pid) .. " is not the host")
		return
	end
	note_host(pid)
	local ok, v = Lobby.Validate(event.key, event.value, Lobby.state)
	if ok then
		Lobby.state[event.key] = v
		Lobby.state.last_error = ""
	else
		Lobby.state.last_error = tostring(event.key) .. ": " .. v
		print("[lhl] lobby_set rejected " .. tostring(event.key) .. "=" .. tostring(event.value) .. " (" .. v .. ")")
	end
	publish()
end

function Lobby.Lock()
	if Lobby.state.locked then return false end
	Lobby.state.seed_used = Lobby.ResolveSeed(Lobby.state.seed, RandomInt)
	Lobby.state.locked = true
	Lobby.state.last_error = ""
	publish()
	print(string.format("[lhl] lobby locked: mode=%s human=%s/%s bot1=%s bot2=%s temp=%.2f precision=%s model=%s seed=%d",
		Lobby.state.mode, Lobby.state.human_team, Lobby.state.human_hero, Lobby.state.bot1_hero, Lobby.state.bot2_hero,
		Lobby.state.temperature, Lobby.state.precision, Lobby.state.model, Lobby.state.seed_used))
	local listeners = Lobby.locked_listeners
	Lobby.locked_listeners = {}
	for _, fn in ipairs(listeners) do
		local ok, err = pcall(fn, Lobby.Get())
		if not ok then print("[lhl] lobby locked listener error: " .. tostring(err)) end
	end
	return true
end

function Lobby.OnStart(_, event)
	local pid = event.PlayerID
	if not is_host(pid) then
		print("[lhl] lobby_start refused: player " .. tostring(pid) .. " is not the host")
		return
	end
	note_host(pid)
	if not Lobby.Lock() then return end
	-- Documented way to leave an indefinite setup (SetCustomGameSetupTimeout(-1)): "-1 = forever (until
	-- FinishCustomGameSetup is called)". The client-side Game.SetRemainingSetupTime(0) is not used.
	GameRules:FinishCustomGameSetup()
end

-- Find the host among connected players and publish host_id when it changes (called from a setup think).
function Lobby.RefreshHost()
	for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
		if PlayerResource:IsValidPlayerID(pid) and is_host(pid) then
			if note_host(pid) then publish() end
			return
		end
	end
end

-- Setup phase timed out or was skipped some other way: lock with whatever the settings are.
function Lobby.EnsureLocked()
	Lobby.Lock()
end

function Lobby.Init()
	if Lobby.initialized then return end
	Lobby.initialized = true
	publish_options()
	publish()
	CustomGameEventManager:RegisterListener("lobby_set", Lobby.OnSet)
	CustomGameEventManager:RegisterListener("lobby_start", Lobby.OnStart)
end

return Lobby
