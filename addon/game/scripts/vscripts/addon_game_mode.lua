-- addon_game_mode.lua: lasthit_mid, a mid-lane 1v1 against (or between) the neural-net bot.
-- End rules (the bot's training setting, the first 5 minutes of mid 1v1):
--   the first hero kill wins (also a death to creeps / tower: the dead hero's side loses);
--   a tower kill wins for the side that did not lose the tower;
--   at 5:00 the side with more last hits wins (tie: sudden death, the next last hit wins).
-- The UI is Panorama (content/panorama, built from src/panorama); the lobby state machine is lobby.lua.

require("lobby")
require("botstat")
require("bot_runtime")
-- dev only: the DebugSDK's console commands (dev/con.py); never loaded without -lhl_dev_sdk 1
if GlobalSys:CommandLineStr("-lhl_dev_sdk", "0") == "1" then require("dev_debug") end

-- A dev flag: the command line's, unless the DebugSDK's lhl_start set DevArgs (dev loop: a new game with other
-- dev flags without relaunching the client); then ONLY those (a flag left out is its default, not the launch line's,
-- so a launch-line flag does not leak into later lhl_start games). DevArgs only exists when
-- dev_debug.lua is loaded.
function DevArg(key, default)
	if DevArgs ~= nil then
		local v = DevArgs[key]
		if v == nil then return default end
		return v
	end
	return GlobalSys:CommandLineStr(key, default)
end

ADDON_NAME = "lasthit_mid" -- the one place the addon name lives on the server side (folder names must match it)
LH_DEADLINE = 300 -- seconds of game clock (DOTA time, from the horn)

if CLastHitMid == nil then
	CLastHitMid = class({})
end

function Precache(context)
	-- Every selectable hero, so a late pick does not hitch. TODO(in-game): check precache time / memory with 5 heroes.
	for _, h in ipairs(Lobby.HEROES) do
		PrecacheUnitByNameSync(h.name, context)
	end
end

function Activate()
	GameRules.LastHitMid = CLastHitMid()
	GameRules.LastHitMid:InitGameMode()
end

-- end screen "Play again" (end_screen.ts -> end_replay; also callable from the dev console for checks)
function CLastHitMid:OnReplay(event)
	local pid = event.PlayerID
	if pid ~= Lobby.state.host_id or not self.ended then
		print(string.format("[lhl] replay refused: pid=%s host=%s ended=%s", tostring(pid),
			tostring(Lobby.state.host_id), tostring(self.ended)))
		return
	end
	if self.replaying or self.finished then return end
	self.replaying = true
	print("[lhl] replay: relaunching lasthit_mid")
	SendToServerConsole("dota_launch_custom_game lasthit_mid dota")
end

function CLastHitMid:OnLeave(event)
	if event.PlayerID ~= Lobby.state.host_id or not self.ended or self.replaying then return end
	print("[lhl] leave: ending the game")
	self:FinishGame()
end

function CLastHitMid:InitGameMode()
	local mode = GameRules:GetGameModeEntity()

	-- Setup: our GameSetup panel replaces team select; wait for the host's Start (lobby_start -> FinishCustomGameSetup).
	GameRules:SetCustomGameSetupTimeout(-1)
	GameRules:EnableCustomGameSetupAutoLaunch(false)
	GameRules:SetCustomGameSetupAutoLaunchDelay(0)
	GameRules:SetCustomGameTeamMaxPlayers(DOTA_TEAM_GOODGUYS, 1)
	GameRules:SetCustomGameTeamMaxPlayers(DOTA_TEAM_BADGUYS, 1)
	-- TODO(in-game): do bots added after setup (AddBotPlayerWithEntityScript) need a free slot under these maxima?
	-- If the add fails on a full team, raise the bot side's max to 1 + bots before FinishCustomGameSetup.

	-- 1v1 mid: mirror matches allowed; hero pick skipped (heroes come from the lobby).
	GameRules:SetSameHeroSelectionEnabled(true)
	GameRules:SetHeroSelectionTime(10) -- fallback only; SetCustomGameForceHero below skips the pick screen
	-- strategy (item) screen: Lobby.STRATEGY_S, 0 with the 30 s pre-game (lobby.lua). If made > 0
	-- again: it must be set here (set only at the lobby lock it was skipped) and needs the hero picked at selection,
	-- not forced (PickHumanHeroes).
	GameRules:SetStrategyTime(Lobby.STRATEGY_S or 0)
	-- couriers: custom games make none by themselves; free courier mode + CheckForCourierSpawning (PlaceHumans) does
	-- (in the client the human's courier appeared only with both)
	mode:SetFreeCourierModeEnabled(true)
	GameRules:SetHeroSelectPenaltyTime(0)
	GameRules:SetShowcaseTime(0)
	-- Pre-game >= 30 s: the lane spawners build each wave one creep at a time over the 30 s before it leaves, and the
	-- first wave leaves whole at the horn only if they had those 30 s (measured in the client: pre-game 0 -> 0 creeps
	-- at 0:01, 2 at 0:05, 24 (all six lanes' waves) only by 0:30; pre-game 35 -> 24 at -0:01, leaving at 0:00). The
	-- training games had the whole first wave at 0:00. The bots' first step is at the horn either way (luabot drill_pull_at 0.01).
	GameRules:SetPreGameTime(Lobby.PRE_GAME_S or 30)
	GameRules:SetCustomGameEndDelay(5)
	GameRules:SetSafeToLeave(true)
	-- The training games' rules, which the bot net learned under: daytime fixed (vision radii!), backdoor protection,
	-- the shop usable anywhere. Without these a custom game runs at time of day 0.000 = night all game.
	mode:SetDaynightCycleDisabled(true)
	GameRules:SetTimeOfDay(0.251)
	mode:SetTowerBackdoorProtectionEnabled(true)
	GameRules:SetUseUniversalShopMode(true)
	-- Runes as a real match (as in the training games): the custom-game spawner's schedule is not the match's, and its
	-- power runes never fill the
	-- engine's shared rune handle (bot Action_PickUpRune: a silent no-op). Bounty 0:00 then every 3 min, water at the two
	-- power spots 2:00 / 4:00, power from 6:00 every 2 min; wisdom runes added below (the map has no XP spawner).
	mode:SetUseDefaultDOTARuneSpawnLogic(true)
	mode:SetPowerRuneSpawnInterval(120)
	mode:SetBountyRuneSpawnInterval(180)
	mode:SetXPRuneSpawnInterval(420)
	local next_xp = 420
	mode:SetContextThink("LastHitMid:WisdomRunes", function()
		local now = GameRules:GetDOTATime(false, false)
		if now < next_xp then
			return math.min(1, math.max(0.03, next_xp - now))
		end
		for _, shrine in ipairs(Entities:FindAllByClassname("npc_dota_xp_fountain")) do
			-- beside the shrine, toward the map's centre: a rune at its origin is inside its hull, no hero reaches it
			local o = shrine:GetAbsOrigin()
			CreateRune(GetGroundPosition(o + Vector(-o.x, -o.y, 0):Normalized() * 250, nil), DOTA_RUNE_XP or 8)
		end
		print(string.format("[lhl] wisdom runes at dota %.2f", now))
		next_xp = next_xp + 420
		return 1
	end, 1)
	-- one "[lhl] rune" console line per rune entity when first seen (dota time, place, model file): the schedule check
	local seen_runes = {}
	mode:SetContextThink("LastHitMid:RuneLog", function()
		local now = {}
		for _, e in ipairs(Entities:FindAllByClassname("dota_item_rune")) do
			local i = e:entindex()
			now[i] = true
			if not seen_runes[i] then
				seen_runes[i] = true
				local p = e:GetAbsOrigin()
				local ok, m = pcall(function() return e:GetModelName() end)
				print(string.format("[lhl] rune at dota %.2f: ent %d (%.0f, %.0f) %s", GameRules:GetDOTATime(false, false), i,
					p.x, p.y, ok and tostring(m) or "?"))
			end
		end
		for i, _ in pairs(seen_runes) do
			if not now[i] then
				seen_runes[i] = nil
				print(string.format("[lhl] rune gone at dota %.2f: ent %d", GameRules:GetDOTATime(false, false), i))
			end
		end
		return 0.5
	end, 1)
	-- TODO: side-lane creeps still spawn (no documented per-lane switch); the training games had them too, so they
	-- are left on. Check against the trainer's map setup before shipping.

	-- Bot thinking: the default Valve bots must not play. Whether our bot needs SetBotThinkingEnabled(true) depends
	-- on where the runtime runs (bot VM vs server VScript), see SpawnBots. Left at the engine default for now.
	-- mode:SetBotThinkingEnabled(false)

	Lobby.Init()
	Lobby.OnLocked(function(s) self:ApplyLobby(s) end)
	-- end screen "Play again": the host's end_replay relaunches this addon, as the launcher does (SendToServerConsole
	-- of dota_launch_custom_game from server Lua is accepted: a full map reload back to the setup screen). Only the
	-- lobby's host, and only once the game is over.
	CustomGameEventManager:RegisterListener("end_replay", function(_, event) self:OnReplay(event) end)
	CustomGameEventManager:RegisterListener("end_leave", function(_, event) self:OnLeave(event) end)

	ListenToGameEvent("game_rules_state_change", Dynamic_Wrap(CLastHitMid, "OnStateChange"), self)
	ListenToGameEvent("entity_killed", Dynamic_Wrap(CLastHitMid, "OnEntityKilled"), self)
	mode:SetContextThink("LastHitMid:Think", function() return self:Think() end, 0.5)
	mode:SetContextThink("LastHitMid:CsThink", function() return self:CsThink() end, 0.25)
end

-- Runs inside Lobby.Lock(), i.e. before FinishCustomGameSetup: teams and the forced hero must be set before
-- hero selection starts.
function CLastHitMid:ApplyLobby(s)
	local host = s.host_id
	if s.mode == "hvb" then
		if host >= 0 then
			PlayerResource:SetCustomTeamAssignment(host, s.human_team == "radiant" and DOTA_TEAM_GOODGUYS or DOTA_TEAM_BADGUYS)
		end
		-- The human's hero is picked for them when hero selection starts (OnStateChange -> PickHumanHeroes), not by
		-- SetCustomGameForceHero: that skipped the strategy time too, so no item screen.
		self.human_hero = s.human_hero
	else
		-- Bot vs Bot: the host spectates. Team 1 is the engine's spectator team (no DOTA_TEAM_* name in VScript);
		-- DOTA_TEAM_NOTEAM (5) left the client without a view of the game ("Map is missing info_player_start_* entity
		-- for team 5").
		if host >= 0 then
			PlayerResource:SetCustomTeamAssignment(host, 1)
		end
		-- No one picks: skip the selection wait (else ~41 s of HERO_SELECTION for the spectator). The
		-- pre-game stays Lobby.PRE_GAME_S (InitGameMode): the bots do nothing before the horn, but the first lane wave needs it.
		GameRules:SetHeroSelectionTime(0)
		GameRules:SetStrategyTime(0)
	end
end

function CLastHitMid:OnStateChange()
	local state = GameRules:State_Get()
	-- (the first lane wave: whole at the horn only if the spawners are on when the game starts, see BotRuntime)
	print(string.format("[lhl] state %d at dota %.2f: dota_creeps_no_spawning=%s dota_creep_distance_interval=%s lane creeps=%d",
		state, GameRules:GetDOTATime(false, true), Convars:GetStr("dota_creeps_no_spawning"),
		Convars:GetStr("dota_creep_distance_interval"), #Entities:FindAllByClassname("npc_dota_creep_lane")))
	if state >= DOTA_GAMERULES_STATE_HERO_SELECTION then
		Lobby.EnsureLocked() -- setup ended without Start (e.g. tools "skip"): play with the current settings
	end
	if state == DOTA_GAMERULES_STATE_HERO_SELECTION and self.human_hero ~= nil then
		self:PickHumanHeroes()
	end
	if state == DOTA_GAMERULES_STATE_GAME_IN_PROGRESS and DevArg("-lhl_dev_spawnwave", "0") == "1" then
		-- dev check: hero_demo's manual wave (events.lua OnSpawnSingleCreepWaveButtonPressed) at the horn, lane creeps
		-- counted before and after (is it a cheat? a whole wave?)
		local function n() return #Entities:FindAllByClassname("npc_dota_creep_lane") end
		print(string.format("[lhl] spawnwave: cheats=%s creeps before=%d", tostring(Convars:GetBool("sv_cheats")), n()))
		SendToServerConsole("dota_spawn_creeps")
		for _, dt in ipairs({ 0.1, 0.5, 1, 3, 6 }) do
			GameRules:GetGameModeEntity():SetContextThink("LastHitMid:SpawnWave" .. dt, function()
				print(string.format("[lhl] spawnwave: +%.1f s creeps=%d", dt, n()))
			end, dt)
		end
	end
	if state >= DOTA_GAMERULES_STATE_PRE_GAME then
		self:SpawnBots() -- once (bots_spawned); >= because the dedicated-server dev start (forcegamestart) skips PRE_GAME
	end
end

-- The human's hero, picked for them when hero selection starts (see ApplyLobby).
function CLastHitMid:PickHumanHeroes()
	for pid = 0, DOTA_MAX_PLAYERS - 1 do
		if PlayerResource:IsValidPlayerID(pid) and not PlayerResource:IsFakeClient(pid) then
			local team = PlayerResource:GetTeam(pid)
			local pl = PlayerResource:GetPlayer(pid)
			if pl ~= nil and (team == DOTA_TEAM_GOODGUYS or team == DOTA_TEAM_BADGUYS) then
				pl:SetSelectedHero(self.human_hero)
				print(string.format("[lhl] human pid=%d picked %s", pid, self.human_hero))
			end
		end
	end
end

-- Couriers start at their team's fountain. Free courier mode makes one beside its hero, and the heroes start in mid
-- (else the bot's courier stands in the mid lane). Checked for 15 s: they appear a moment after the hero.
function CLastHitMid:HomeCouriers()
	local homed = {}
	local tries = 0
	GameRules:GetGameModeEntity():SetContextThink("LastHitMid:HomeCouriers", function()
		tries = tries + 1
		local fountain = {}
		for _, f in pairs(Entities:FindAllByClassname("ent_dota_fountain")) do fountain[f:GetTeamNumber()] = f:GetAbsOrigin() end
		for _, c in pairs(Entities:FindAllByClassname("npc_dota_courier")) do
			local idx = c:entindex()
			local at = fountain[c:GetTeamNumber()]
			if not homed[idx] and at ~= nil then
				FindClearSpaceForUnit(c, at, true)
				c:Stop()
				homed[idx] = true
				print(string.format("[lhl] courier team=%d player=%d sent to the fountain (%.0f,%.0f)", c:GetTeamNumber(),
					c:GetPlayerOwnerID(), at.x, at.y))
			end
		end
		if tries >= 75 then return nil end
		return 0.2
	end, 0)
end

-- Human heroes start where the bots do (the training spawns, 1200 from the mid midpoint toward their own T1: the
-- training games' spawn locations), not at the fountain (else the human walks from the fountain while the bot stands
-- mid). Retried for a few seconds: the forced hero may appear a moment after PRE_GAME begins.
function CLastHitMid:PlaceHumans()
	local tries = 0
	local placed = {}
	GameRules:GetGameModeEntity():SetContextThink("LastHitMid:PlaceHumans", function()
		tries = tries + 1
		local r_spawn, d_spawn = BotRuntime.MidSpawns()
		for pid = 0, DOTA_MAX_PLAYERS - 1 do
			if PlayerResource:IsValidPlayerID(pid) and not PlayerResource:IsFakeClient(pid) and not placed[pid] then
				local hero = PlayerResource:GetSelectedHeroEntity(pid)
				local team = PlayerResource:GetTeam(pid)
				local spawn = team == DOTA_TEAM_GOODGUYS and r_spawn or (team == DOTA_TEAM_BADGUYS and d_spawn or nil)
				if hero ~= nil and spawn ~= nil then
					FindClearSpaceForUnit(hero, spawn, true)
					hero:SetRespawnPosition(spawn)
					-- the human's courier (custom games don't make one by themselves), as the training games
					-- did per player hero (CheckForCourierSpawning).
					local pl = PlayerResource:GetPlayer(pid)
					if pl ~= nil then pl:CheckForCourierSpawning(hero) end
					placed[pid] = true
					print(string.format("[lhl] human pid=%d team=%d placed at (%.0f,%.0f)", pid, team, spawn.x, spawn.y))
				end
			end
		end
		if tries >= 50 then return nil end
		return 0.1
	end, 0)
end

function CLastHitMid:SpawnBots()
	if self.bots_spawned then return end
	self.bots_spawned = true
	local cfgs = Lobby.BotConfigs()
	self:PlaceHumans()
	self:HomeCouriers()
	if BotRuntime ~= nil and type(BotRuntime.SpawnBots) == "function" then
		local ok, err = pcall(BotRuntime.SpawnBots, cfgs)
		if not ok then print("[lhl] BotRuntime.SpawnBots error: " .. tostring(err)) end
	else
		print("[lhl] no bot runtime loaded (BotRuntime.SpawnBots missing); " .. #cfgs .. " bot(s) not created")
	end
end

local function team_last_hits(team)
	local total = 0
	for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
		if PlayerResource:IsValidPlayerID(pid) and PlayerResource:GetTeam(pid) == team then
			total = total + PlayerResource:GetLastHits(pid)
		end
	end
	return total
end

local function other_team(team)
	return team == DOTA_TEAM_GOODGUYS and DOTA_TEAM_BADGUYS or DOTA_TEAM_GOODGUYS
end

function CLastHitMid:EndGame(winner, reason)
	if self.ended then return end
	self.ended = true
	print(string.format("[lhl] game over: winner team %s (%s) at dota time %.1f; last hits radiant %d dire %d",
		tostring(winner), reason, GameRules:GetDOTATime(false, false), team_last_hits(DOTA_TEAM_GOODGUYS),
		team_last_hits(DOTA_TEAM_BADGUYS)))
	for pid, _ in pairs(BotStat.bots) do
		BotStat.Flush(pid)
		local r = BotStat.Row(pid)
		print(string.format("[lhl] botstat pid=%d %s/%s temp=%.2f %s steps=%d mean=%.2f p95=%.2f max=%.2f ms (window %d)",
			pid, r.team, r.hero, r.temperature, r.precision, r.steps, r.mean_ms, r.p95_ms, r.max_ms, r.window))
	end
	if BotRuntime.RestoreConvars then BotRuntime.RestoreConvars() end
	self.winner = winner
	-- A dedicated server (dev checks) ends at once. A player's game (listen server) first shows the HUD's result panel
	-- with Play again / Leave, the game still running: after SetGameWinner (POST_GAME) the server runs no more of our
	-- Lua, so an end screen's Play again would go nowhere. Both heroes frozen.
	if IsDedicatedServer() then
		self:FinishGame()
		return
	end
	for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
		local hero = PlayerResource:IsValidPlayerID(pid) and PlayerResource:GetSelectedHeroEntity(pid) or nil
		if hero ~= nil and hero:IsAlive() then
			hero:AddNewModifier(hero, nil, "modifier_invulnerable", {})
			hero:AddNewModifier(hero, nil, "modifier_stunned", {})
		end
	end
	CustomNetTables:SetTableValue("cs", "end", { winner = winner, reason = reason })
end

-- Dota's own ending (victory banner, default end screen): Leave on the result panel, or at once on a dedicated server
function CLastHitMid:FinishGame()
	if self.finished then return end
	self.finished = true
	GameRules:SetGameWinner(self.winner)
	if DevArg("-lhl_dev_quit", "0") == "1" then -- (dev: the scripted client check ends itself)
		GameRules:GetGameModeEntity():SetContextThink("LastHitMid:DevQuit", function()
			print("[lhl] dev quit")
			SendToServerConsole("quit")
		end, 3)
	end
end

function CLastHitMid:OnEntityKilled(event)
	if self.ended then return end
	local killed = EntIndexToHScript(event.entindex_killed)
	if killed == nil then return end
	if killed:IsRealHero() and not killed:IsReincarnating() then
		self:EndGame(other_team(killed:GetTeamNumber()), "hero kill")
	elseif killed:IsTower() then
		self:EndGame(other_team(killed:GetTeamNumber()), "tower kill")
	end
end

-- Last hits / denies per side for the HUD bar, from the server (the client-side Players.GetLastHits shows the
-- opponent's wrong). Written only when changed.
function CLastHitMid:CsThink()
	local v = { radiant_lh = 0, radiant_dn = 0, dire_lh = 0, dire_dn = 0 }
	for pid = 0, DOTA_MAX_PLAYERS - 1 do
		if PlayerResource:IsValidPlayerID(pid) then
			local team = PlayerResource:GetTeam(pid)
			local side = team == DOTA_TEAM_GOODGUYS and "radiant" or (team == DOTA_TEAM_BADGUYS and "dire" or nil)
			if side ~= nil then
				v[side .. "_lh"] = v[side .. "_lh"] + PlayerResource:GetLastHits(pid)
				v[side .. "_dn"] = v[side .. "_dn"] + PlayerResource:GetDenies(pid)
			end
		end
	end
	local key = v.radiant_lh .. "/" .. v.radiant_dn .. "/" .. v.dire_lh .. "/" .. v.dire_dn
	if key ~= self.cs_key then
		self.cs_key = key
		CustomNetTables:SetTableValue("cs", "score", v)
	end
	return 0.25
end

function CLastHitMid:Think()
	local state = GameRules:State_Get()
	if state == DOTA_GAMERULES_STATE_CUSTOM_GAME_SETUP then
		Lobby.RefreshHost()
		self:DevAutoStart()
		return 0.5
	end
	if state < DOTA_GAMERULES_STATE_GAME_IN_PROGRESS then
		self:DevAutoStart() -- (a dedicated server without players waits before the setup state)
	end
	if self.ended or state ~= DOTA_GAMERULES_STATE_GAME_IN_PROGRESS then
		return 0.5
	end
	if GameRules:GetDOTATime(false, false) >= LH_DEADLINE then
		local r, d = team_last_hits(DOTA_TEAM_GOODGUYS), team_last_hits(DOTA_TEAM_BADGUYS)
		if r ~= d then
			self:EndGame(r > d and DOTA_TEAM_GOODGUYS or DOTA_TEAM_BADGUYS,
				string.format("last hits at 5:00 %d-%d", r, d))
		end
		-- tie: sudden death, re-checked every think (the next last hit decides)
		return 0.1
	end
	return 0.5
end

-- DEV ONLY: auto-start for runs without a host click (a dedicated server, or the client launched with dev flags,
-- integ/check_run.py). Off unless the command line has -lhl_dev MODE (hvb|bvb). Optional: -lhl_dev_temp T,
-- -lhl_dev_seed N, -lhl_dev_precision fast|exact, -lhl_dev_model STEM, -lhl_dev_heroes BOT1[,BOT2] (unit names), -lhl_dev_human HERO, -lhl_dev_human_team radiant|dire,
-- -lhl_dev_log 1 (the bots' LHL_ACT / LHL_HB decision trace), -lhl_dev_pregame S, -lhl_dev_quit 1 (quit 3 s
-- after the game ends).
-- After ~3 s of setup, the settings go through Lobby.Validate (as the host's lobby_set would), then Lock + Finish.
function CLastHitMid:DevAutoStart()
	if self.dev_done then return end
	local mode = DevArg("-lhl_dev", "")
	if mode == "" then self.dev_done = true return end
	self.dev_ticks = (self.dev_ticks or 0) + 1
	if self.dev_ticks < 6 then return end
	self.dev_done = true
	local function set(key, value)
		if value == nil or value == "" then return end
		local ok, v = Lobby.Validate(key, value, Lobby.state)
		if ok then Lobby.state[key] = v else print("[lhl] dev: " .. key .. "=" .. tostring(value) .. " rejected: " .. v) end
	end
	set("mode", mode)
	set("temperature", DevArg("-lhl_dev_temp", ""))
	set("seed", DevArg("-lhl_dev_seed", ""))
	set("precision", DevArg("-lhl_dev_precision", ""))
	set("model", DevArg("-lhl_dev_model", ""))
	set("human_hero", DevArg("-lhl_dev_human", ""))
	set("human_team", DevArg("-lhl_dev_human_team", ""))
	local heroes = DevArg("-lhl_dev_heroes", "")
	local h1, h2 = heroes:match("^([^,]+),?(.*)$")
	set("bot1_hero", h1)
	set("bot2_hero", h2)
	BotRuntime.DEV_LOG = DevArg("-lhl_dev_log", "0") == "1"
	BotRuntime.BOTSTART = DevArg("-lhl_dev_botstart", "botmode")
	print("[lhl] dev auto-start (-lhl_dev " .. mode .. ") in state " .. tostring(GameRules:State_Get()))
	if Lobby.Lock() then
		local pre = tonumber(DevArg("-lhl_dev_pregame", "")) -- (after Lock: ApplyLobby sets its own)
		if pre ~= nil then GameRules:SetPreGameTime(pre) end
		if IsDedicatedServer() then
			-- a dedicated server without players: the setup / selection states never advance on their own
			-- (dota_dev is a cheat command: sv_cheats only on this dev path, never in a player's lobby)
			SendToServerConsole("sv_cheats 1")
			SendToServerConsole("dota_dev forcegamestart")
			-- cheats off again (as in a player's lobby) unless -lhl_dev_cheats 1
			if DevArg("-lhl_dev_cheats", "0") ~= "1" then SendToServerConsole("sv_cheats 0") end
		else
			GameRules:FinishCustomGameSetup()
		end
	end
end
