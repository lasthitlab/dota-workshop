-- bot_runtime.lua: the server side of the bot runtime (BotRuntime.SpawnBots, called by addon_game_mode.lua once
-- the game reaches PRE_GAME, with Lobby.BotConfigs()).
--
-- Bot creation: GameRules:AddBotPlayerWithEntityScript(hero, name, team, "", true) makes a bot player + hero (no
-- cheats needed); its bot VM runs this addon's scripts/vscripts/bots/bot_generic.lua, which loads the luabot
-- (luabot/rt, copied into scripts/vscripts/worker_runtime/ by integ/assemble.sh).
-- SetBotThinkingEnabled(true) starts the thinks.
--
-- Settings channel server VM -> bot VM: the bot VM has no Convars / net tables / GameRules, and hidden modifiers are
-- not visible to the bot API, so the server puts two VISIBLE but effect-free modifiers (modifiers/
-- modifier_bot_channel.lua: no properties, no states) on the bot team's ancient; the stack counts carry the values
--   modifier_lhl_ch_cfg  = temperature_centi * 32 + log * 16 + int8 * 8 + slot,  modifier_lhl_ch_seed = seed
--   (log = BotRuntime.DEV_LOG: the bots' dev decision trace, LHL_ACT / LHL_HB lines; set by -lhl_dev_log 1)
-- (one bot per team, so the team's ancient is the bot's mailbox). The bot reads them with GetAncient(team).
--
-- Stats back (bot -> server): the bot VM cannot write anything the server reads without a game effect (its chat,
-- pings and item swaps do not reach the server's player_chat / order filter), so the server measures: the bots think
-- inside the server tick after the game mode's think, and their orders pass the order filter: Plat_FloatTime from the
-- think to a bot's first order of the tick ~ its step time (OrderFilter) -> BotStat.Report.
--
-- Also here, because the bot was trained with it (the training games' mid solo scenario): the bot heroes
-- start at the training spawn (1200 units from the mid T1 midpoint toward their own tower), with 600 gold, learn the
-- training skill build and buy the training item build (the luabot does neither; it only moves, attacks and casts).

BotRuntime = BotRuntime or {}
BotRuntime.bots = BotRuntime.bots or {}   -- pid -> { cfg, hero, skill_index, item_index, next_purchase }

local SF_SKILLS = {
	"nevermore_shadowraze1", "nevermore_dark_lord", "nevermore_shadowraze1", "nevermore_dark_lord",
	"nevermore_shadowraze1", "nevermore_dark_lord", "nevermore_shadowraze1", "nevermore_dark_lord",
	"nevermore_requiem", "nevermore_necromastery", "nevermore_requiem", "nevermore_necromastery",
	"nevermore_necromastery", "nevermore_necromastery", "nevermore_requiem",
}
local function build(q, w, e, r)
	return { q, w, q, e, q, r, q, w, w, w, r, e, e, e, r }
end
BotRuntime.SKILL_BUILDS = {
	npc_dota_hero_nevermore = SF_SKILLS,
	npc_dota_hero_lina = build("lina_dragon_slave", "lina_light_strike_array", "lina_fiery_soul", "lina_laguna_blade"),
	npc_dota_hero_dragon_knight = build("dragon_knight_breathe_fire", "dragon_knight_dragon_tail",
		"dragon_knight_wyrms_wrath", "dragon_knight_elder_dragon_form"),
	npc_dota_hero_obsidian_destroyer = build("obsidian_destroyer_arcane_orb", "obsidian_destroyer_astral_imprisonment",
		"obsidian_destroyer_equilibrium", "obsidian_destroyer_sanity_eclipse"),
	npc_dota_hero_queenofpain = build("queenofpain_shadow_strike", "queenofpain_blink", "queenofpain_scream_of_pain",
		"queenofpain_sonic_wave"),
}
BotRuntime.ITEM_BUILD = {
	"item_tango", "item_branches", "item_branches", "item_faerie_fire",
	"item_enchanted_mango", "item_enchanted_mango", "item_bottle",
	"item_magic_stick", "item_circlet", "item_branches",
	"item_recipe_magic_wand", "item_boots", "item_gloves", "item_belt_of_strength",
}
BotRuntime.START_GOLD = 600

LinkLuaModifier("modifier_lhl_ch_cfg", "modifiers/modifier_bot_channel", LUA_MODIFIER_MOTION_NONE)
LinkLuaModifier("modifier_lhl_ch_seed", "modifiers/modifier_bot_channel", LUA_MODIFIER_MOTION_NONE)

-- The channel's stack counts for a bot config. Pure.
function BotRuntime.Encode(cfg)
	return (cfg.model_index or 0) * 65536 + math.floor(cfg.temperature * 100 + 0.5) * 32 + (BotRuntime.DEV_LOG and 16 or 0)
		+ (cfg.int8 and 1 or 0) * 8 + cfg.slot, cfg.seed
end

local function ancient(team)
	local name = team == DOTA_TEAM_GOODGUYS and "npc_dota_goodguys_fort" or "npc_dota_badguys_fort"
	local units = FindUnitsInRadius(team, Vector(0, 0, 0), nil, FIND_UNITS_EVERYWHERE, DOTA_UNIT_TARGET_TEAM_FRIENDLY,
		DOTA_UNIT_TARGET_BUILDING, DOTA_UNIT_TARGET_FLAG_INVULNERABLE + DOTA_UNIT_TARGET_FLAG_MAGIC_IMMUNE_ENEMIES,
		FIND_ANY_ORDER, false)
	for _, u in pairs(units) do if u:GetUnitName() == name then return u end end
	return nil
end

local function put(unit, name, stacks)
	local m = unit:FindModifierByName(name) or unit:AddNewModifier(unit, nil, name, {})
	if m == nil then print("[lhl] channel: AddNewModifier " .. name .. " failed") return false end
	m:SetStackCount(stacks)
	return true
end

local function mid_spawns()
	local rt, dt
	local units = FindUnitsInRadius(DOTA_TEAM_GOODGUYS, Vector(0, 0, 0), nil, FIND_UNITS_EVERYWHERE,
		DOTA_UNIT_TARGET_TEAM_BOTH, DOTA_UNIT_TARGET_BUILDING,
		DOTA_UNIT_TARGET_FLAG_INVULNERABLE + DOTA_UNIT_TARGET_FLAG_MAGIC_IMMUNE_ENEMIES, FIND_ANY_ORDER, false)
	for _, u in pairs(units) do
		if u:GetUnitName() == "npc_dota_goodguys_tower1_mid" then rt = u:GetAbsOrigin() end
		if u:GetUnitName() == "npc_dota_badguys_tower1_mid" then dt = u:GetAbsOrigin() end
	end
	if rt == nil or dt == nil then return nil, nil end
	local mid = (rt + dt) * 0.5
	local off = (rt - dt):Normalized() * 1200
	return mid + off, mid - off
end

BotRuntime.MidSpawns = mid_spawns -- (the human's placement uses the same spawns, addon_game_mode PlaceHumans)

function BotRuntime.SpawnBots(cfgs)
	local r_spawn, d_spawn = mid_spawns()
	for _, cfg in ipairs(cfgs) do
		-- the channel first: the bot's first think may come before this function returns
		local anc = ancient(cfg.team)
		local c, seed = BotRuntime.Encode(cfg)
		if anc == nil or not (put(anc, "modifier_lhl_ch_cfg", c) and put(anc, "modifier_lhl_ch_seed", seed)) then
			print("[lhl] channel: cannot write team " .. cfg.team .. "'s settings (no ancient?)")
		end
		local hero = GameRules:AddBotPlayerWithEntityScript(cfg.hero, "lhl bot " .. tostring(cfg.slot), cfg.team, "", true)
		if hero == nil then
			print("[lhl] AddBotPlayerWithEntityScript failed: " .. cfg.hero .. " team " .. cfg.team)
		else
			local pid = hero:GetPlayerOwnerID()
			hero:SetTeam(cfg.team)
			PlayerResource:SetCustomTeamAssignment(pid, cfg.team)
			local spawn = cfg.team == DOTA_TEAM_GOODGUYS and r_spawn or d_spawn
			if spawn ~= nil then
				hero:SetRespawnPosition(spawn)
				FindClearSpaceForUnit(hero, spawn, true)
			end
			local dg = hero:GetGold() - BotRuntime.START_GOLD
			if dg > 0 then hero:SpendGold(dg, 0) elseif dg < 0 then hero:ModifyGold(-dg, true, 0) end
			BotRuntime.bots[pid] = { cfg = cfg, hero = hero, skill_index = 1, item_index = 1, next_purchase = 0 }
			BotStat.Report(pid, { hero = cfg.hero, team = cfg.team_name, temperature = cfg.temperature,
				precision = cfg.precision, model = cfg.model })
			print(string.format("[lhl] bot spawned: pid=%d slot=%d team=%d hero=%s at (%.0f,%.0f) channel cfg=%d seed=%d",
				pid, cfg.slot, hero:GetTeamNumber(), hero:GetUnitName(), hero:GetAbsOrigin().x, hero:GetAbsOrigin().y,
				c, seed))
		end
	end
	-- The engine prints "Script function 'Think' on bot ... took N ms" for every bot think over
	-- dota_bot_long_frame_limit (2 ms; an archived, non-cheat convar): every luabot step (~8-35 ms) did, ~10 lines/s.
	-- Raised for the game (step times are in the HUD / BotStat), restored at the game's end (archived: it would
	-- otherwise stay in the player's config).
	if BotRuntime.saved_long_frame == nil then
		BotRuntime.saved_long_frame = Convars:GetFloat("dota_bot_long_frame_limit")
		Convars:SetFloat("dota_bot_long_frame_limit", BotRuntime.LONG_FRAME_MS)
	end
	BotRuntime.PrintPlayers("after spawn")
	BotRuntime.PrintConvars("after spawn")
	local mode = GameRules:GetGameModeEntity()
	mode:SetBotThinkingEnabled(true)
	-- how the bot VM gets started (-lhl_dev_botstart): botmode (the default) | cheat (sv_cheats 1 for 1 s)
	-- | none | reload (dota_bot_reload_scripts, no cheats) | tutorial (Tutorial:StartTutorialMode(), as
	-- windy10v10ai/game's bot-pick.ts does after Tutorial.AddBot + SetBotThinkingEnabled)
	-- (BotRuntime.BOTSTART: set by addon_game_mode's DevAutoStart from DevArg, so lhl_start can override it; DevArg
	--  itself is not visible from this file's scope)
	local how = BotRuntime.BOTSTART or GlobalSys:CommandLineStr("-lhl_dev_botstart", "botmode")
	print("[lhl] botstart=" .. how)
	if how == "cheat" then
		BotRuntime.KickBotVM()
	elseif how == "reload" then
		SendToServerConsole("dota_bot_reload_scripts")
	elseif how == "tutorial" then
		Tutorial:StartTutorialMode()
	elseif how == "botmode" then
		-- the convar dota_bot_mode 1 lets the bots think, no cheats needed (observed in the client)
		Convars:SetBool("dota_bot_mode", true)
		print("[lhl] dota_bot_mode now " .. tostring(Convars:GetBool("dota_bot_mode")))
	end
	mode:SetExecuteOrderFilter(function(_, o) return BotRuntime.OrderFilter(o) end, {})
	if BotRuntime.DEV_LOG then
		-- dev: every damage to a hero and every order on a hero, with who issued it (a check that only our bots
		-- drive bot heroes and nothing drives the human's)
		ListenToGameEvent("entity_hurt", function(ev)
			local v = EntIndexToHScript(ev.entindex_killed or -1)
			if v == nil or not v.IsRealHero or not v:IsRealHero() then return end
			local a = ev.entindex_attacker and EntIndexToHScript(ev.entindex_attacker)
			local ab = ev.entindex_inflictor and EntIndexToHScript(ev.entindex_inflictor)
			print(string.format("LHL_HURT %.2f %s hp=%d dmg=%.0f by %s %s", GameRules:GetDOTATime(false, true),
				v:GetUnitName(), v:GetHealth(), ev.damage or -1, a and a.GetUnitName and a:GetUnitName() or "?",
				ab and ab.GetAbilityName and ab:GetAbilityName() or "attack"))
		end, nil)
	end
	mode:SetContextThink("BotRuntime:Think", function() return BotRuntime.Think() end, 0)
end

-- Stats: within a server tick the game mode's think (BotRuntime.Think) runs before the bots' thinks (server think,
-- then team 2's bot, then team 3's, then the next tick), and a bot's orders pass
-- this filter from inside its think (issuer -1, the unit = the bot's hero). The time from the last mark (the tick's
-- think, or the previous bot's order) to a bot's first order in the tick ~ that bot's think up to its order = one
-- decision step (the luabot orders at the end of a step). Approximate: steps that issue no order are not measured.
-- Starting the bots' thinks (observed in the client, a local host / listen server): bots created by
-- AddBotPlayerWithEntityScript with SetBotThinkingEnabled(true) never think while sv_cheats is 0 (SetBotThinkingEnabled
-- again, dota_bot_reload_scripts, dota_bot_disable 0: no effect). sv_cheats 1 starts them at once, and they keep
-- thinking after sv_cheats 0 a second later; Tutorial:StartTutorialMode() starts them (windy10v10ai/game does the
-- same); so does dota_bot_mode 1, with no cheats and no tutorial. Default = botmode; tutorial / cheat kept as dev arms
-- (cheat: the lobby is briefly a cheat lobby).
BotRuntime.CHEAT_KICK = true
BotRuntime.LONG_FRAME_MS = 250
function BotRuntime.RestoreConvars()
	if BotRuntime.saved_long_frame ~= nil then
		Convars:SetFloat("dota_bot_long_frame_limit", BotRuntime.saved_long_frame)
		BotRuntime.saved_long_frame = nil
	end
end

function BotRuntime.KickBotVM()
	if not BotRuntime.CHEAT_KICK or Convars:GetBool("sv_cheats") then return end
	SendToServerConsole("sv_cheats 1")
	print("[lhl] sv_cheats 1 (bot VM start)")
	GameRules:GetGameModeEntity():SetContextThink("BotRuntime:CheatsOff", function()
		SendToServerConsole("sv_cheats 0")
		print("[lhl] sv_cheats 0 again")
		return nil
	end, 1)
end

-- Rune pickups for the bot: in a custom game the stock Action_PickUpRune on a river power spot is mostly a silent
-- no-op (observed: no order reaches this filter). So the luabot moves to the spot's exact
-- place and the filter makes that bot order a pickup of the rune there (the nearest within RUNE_SPOT_R of the spot);
-- no rune there: the order dropped, like a pickup of nothing.
-- (Bot orders reach this filter with issuer -1: the bot is known by the ordered unit's player.)
local RUNE_PICK_SPOTS = {{-1640, 1112}, {1180, -1216}}  -- luabot.lua SPOT_X / SPOT_Y
local RUNE_SPOT_R = 400
local function runePickup(o, pid)
	if o.order_type ~= DOTA_UNIT_ORDER_MOVE_TO_POSITION then return nil end
	local spot = nil
	for _, sp in ipairs(RUNE_PICK_SPOTS) do
		if math.abs(o.position_x - sp[1]) < 1 and math.abs(o.position_y - sp[2]) < 1 then spot = sp end
	end
	if spot == nil then return nil end
	local best, bd = nil, RUNE_SPOT_R ^ 2
	for _, e in ipairs(Entities:FindAllByClassname("dota_item_rune")) do
		local r = e:GetAbsOrigin()
		local d = (r.x - spot[1]) ^ 2 + (r.y - spot[2]) ^ 2
		if d < bd then best, bd = e, d end
	end
	if best == nil then return false end
	o.order_type = DOTA_UNIT_ORDER_PICKUP_RUNE
	o.entindex_target = best:entindex()
	print(string.format("[lhl] rune pickup order: bot pid %d spot (%d, %d) rune ent %d at dota %.2f", pid, spot[1],
		spot[2], best:entindex(), GameRules:GetDOTATime(false, false)))
	if BotRuntime.DEV_LOG then  -- (dev) the hero's distance to that rune for the next 6 s
		local hero, rune, t0 = PlayerResource:GetSelectedHeroEntity(pid), best, GameRules:GetDOTATime(false, false)
		GameRules:GetGameModeEntity():SetContextThink("BotRuntime:RuneTrace" .. DoUniqueString("r"), function()
			local t = GameRules:GetDOTATime(false, false)
			local gone = rune:IsNull()
			local d = -1
			if not gone and hero ~= nil then d = (hero:GetAbsOrigin() - rune:GetAbsOrigin()):Length2D() end
			print(string.format("[lhl] rune trace pid %d +%.1f s: rune %s dist %.0f", pid, t - t0, gone and "gone" or "there", d))
			if gone or t - t0 > 6 then return nil end
			return 0.5
		end, 0.5)
	end
	return true
end

function BotRuntime.OrderFilter(o)
	if BotRuntime.DEV_LOG then
		local u = o.units and o.units["0"] and EntIndexToHScript(o.units["0"])
		if u ~= nil and u.IsRealHero and u:IsRealHero() and not PlayerResource:IsFakeClient(u:GetPlayerOwnerID()) then
			print(string.format("LHL_HUMAN_ORDER %.2f %s type=%d issuer=%s", GameRules:GetDOTATime(false, true),
				u:GetUnitName(), o.order_type or -1, tostring(o.issuer_player_id_const)))
		end
	end
	local now = Plat_FloatTime()
	if not BotRuntime.first_order and o.issuer_player_id_const == -1 then
		BotRuntime.first_order = true
		print(string.format("[lhl] first bot order at dota %.2f", GameRules:GetDOTATime(false, true)))
	end
	local u = o.units and o.units["0"] and EntIndexToHScript(o.units["0"])
	local pid = u and u.GetPlayerOwnerID and u:GetPlayerOwnerID()
	local b = pid and BotRuntime.bots[pid]
	if b ~= nil and b.tick ~= BotRuntime.tick and BotRuntime.mark ~= nil then
		b.tick = BotRuntime.tick
		BotStat.Report(pid, { step_ms = (now - BotRuntime.mark) * 1000 })
		BotRuntime.mark = now
	end
	if b ~= nil then
		local r = runePickup(o, pid)
		if r ~= nil then return r end
	end
	return true
end

-- The training builds (the training games' mid solo scenario): skills as levels allow, one item a second
-- of game time when affordable.
local function manage(b)
	local hero = b.hero
	if hero == nil or hero:IsNull() or not hero:IsAlive() then return end
	local skills = BotRuntime.SKILL_BUILDS[hero:GetUnitName()]
	if skills == nil then  -- a hero without a training build learns nothing (no other hero's build)
		if not b.no_build then
			b.no_build = true
			print("[lhl] BotRuntime: no skill build for " .. hero:GetUnitName() .. ": the bot learns no abilities")
		end
		skills = {}
	end
	while b.skill_index <= #skills and b.skill_index <= hero:GetLevel() do
		local a = hero:FindAbilityByName(skills[b.skill_index])
		if a == nil then b.skill_index = b.skill_index + 1; break end
		if hero:GetLevel() < a:GetHeroLevelRequiredToUpgrade() then break end
		local before = a:GetLevel()
		a:UpgradeAbility(false)
		if a:GetLevel() <= before then
			if hero:GetUnitName() ~= "npc_dota_hero_nevermore" then b.skill_index = b.skill_index + 1 end
			break
		end
		b.skill_index = b.skill_index + 1
	end
	local now = GameRules:GetGameTime()
	if now < b.next_purchase or b.item_index > #BotRuntime.ITEM_BUILD then return end
	b.next_purchase = now + 1
	local name = BotRuntime.ITEM_BUILD[b.item_index]
	local cost = GetItemCost(name)
	if hero:GetGold() < cost then return end
	local item = CreateItem(name, hero, hero)
	if item == nil then return end
	hero:AddItem(item)
	hero:SpendGold(cost, DOTA_ModifyGold_PurchaseItem)
	b.item_index = b.item_index + 1
end

-- Dev status (-lhl_dev_log 1): one line at fixed dota times with what a player would notice of the game rules
-- (lane creeps alive, passive gold / xp earned, time of day), to compare start paths (botstart arms, servers).
BotRuntime.STATUS_T = { -1, 0, 1, 5, 10, 20, 30, 31, 45, 60, 90 }
local function status()
	local t = GameRules:GetDOTATime(false, true)
	local i = BotRuntime.status_i or 1
	local at = BotRuntime.STATUS_T[i]
	if at == nil or t < at then return end
	BotRuntime.status_i = i + 1
	local creeps = #Entities:FindAllByClassname("npc_dota_creep_lane")
	local g = {}
	for pid, _ in pairs(BotRuntime.bots) do
		g[#g + 1] = string.format("pid%d gold=%d earned=%d xp=%d lh=%d", pid, PlayerResource:GetGold(pid),
			PlayerResource:GetTotalEarnedGold(pid), PlayerResource:GetTotalEarnedXP(pid), PlayerResource:GetLastHits(pid))
	end
	print(string.format("[lhl] status dota %.2f (>= %d) state %d creeps=%d tod=%.3f day=%s paused=%s | %s", t, at,
		GameRules:State_Get(), creeps, GameRules:GetTimeOfDay(), tostring(GameRules:IsDaytime()),
		tostring(GameRules:IsGamePaused()), table.concat(g, " | ")))
end

function BotRuntime.Think()
	BotRuntime.tick = (BotRuntime.tick or 0) + 1
	if BotRuntime.DEV_LOG then status() end
	for _, b in pairs(BotRuntime.bots) do manage(b) end
	BotRuntime.mark = Plat_FloatTime() -- (after manage: the bots think next)
	return 0
end

function BotRuntime.PrintConvars(when)
	local b = {}
	for _, n in ipairs({ "sv_cheats", "dota_bot_disable", "bot_script_dedicated_servers", "dota_bot_mode",
		"dota_bot_practice_difficulty", "host_timescale", "dota_bot_long_frame_limit" }) do
		local ok, v = pcall(function() return Convars:GetStr(n) end)
		b[#b + 1] = n .. "=" .. tostring(ok and v or "?")
	end
	print("[lhl] convars (" .. when .. "): " .. table.concat(b, " "))
end

-- One line per valid player id (dedicated server / client differences).
function BotRuntime.PrintPlayers(when)
	local parts = {}
	for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
		if PlayerResource:IsValidPlayerID(pid) then
			local h = PlayerResource:GetSelectedHeroEntity(pid)
			local pl = PlayerResource:GetPlayer(pid)
			parts[#parts + 1] = string.format("pid=%d team=%d bot=%s conn=%s host=%s hero=%s ent=%s", pid,
				PlayerResource:GetTeam(pid), tostring(PlayerResource:IsFakeClient(pid)),
				tostring(PlayerResource:GetConnectionState(pid)),
				tostring(pl ~= nil and GameRules:PlayerHasCustomGameHostPrivileges(pl)),
				h and h:GetUnitName() or "-", h and tostring(h:GetEntityIndex()) or "-")
		end
	end
	print(string.format("[lhl] players (%s, state %d, dota %.2f, frame %d): %s", when, GameRules:State_Get(),
		GameRules:GetDOTATime(false, true), GetFrameCount(), table.concat(parts, " | ")))
end

return BotRuntime
