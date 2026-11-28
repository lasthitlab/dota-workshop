-- bot_generic.lua (bot VM, one Lua state per team): the neural-net bot.
-- Settings in: the server (bot_runtime.lua) puts two effect-free modifiers on this team's ancient before it creates
-- the bot; the bot reads their stack counts (GetAncient(team):GetModifierByName / GetModifierStackCount):
--   modifier_lhl_ch_cfg   = model * 65536 + temperature_centi * 32 + log * 16 + int8 * 8 + slot   (log: the dev
--                             decision log; model: the 0-based index in bot_models.lua = the lobby's Lobby.MODELS)
--   modifier_lhl_ch_seed  = seed (0 .. 2^31-1)
-- The first think that sees them sets LUABOT_CFG (the shipped flags + the lobby's temperature, precision and seed) and
-- loads the luabot (worker_runtime/luabot.lua = luabot/rt, copied by integ/assemble.sh).
-- (Convars and net tables do not exist in the bot VM; hidden modifiers are not visible to the bot API.)

local STEP_DT = 0.1 -- the luabot's decision period (seconds of game time)
local DEV_TIMING = 0 -- (dev) > 0: print this many think timings (RealTime) for the stats-channel check

-- The shipped options (luabot.lua's CFG keys).
local SHIPPED = {
	drill_pull_at = 0.01, drill_pull_attack = 1, bot_net_argmax = 1,
	bot_net_gate_sample = 1, bot_net_type_sample = 1, bot_net_cell_sample = 1, bot_net_legal = 1,
	bot_net_towers = 1, bot_net_commit_swing = 1, bot_net_items = "on", luabot_q8wide = 1, luabot_q8wm = 511,
	-- rune pickup as a move to the spot; the server's order filter makes it a pickup (bot_runtime.lua runePickup)
	luabot_rune_move = 1,
	-- the model (worker_runtime/<stem>_net.lua + _tab.lua, integ/assemble.sh STEMS): the first shipped stem
	luabot_stem = "l4h",
}

-- Per-model options over SHIPPED (applied after the lobby's model choice). l4h (the 49-column release model) plays
-- with the action type greedy (type_sample 0), as it was evaluated.
local STEM_OPTS = {
	l4h = { bot_net_type_sample = 0 },
}

local team = GetBot():GetTeam()
local state = "wait" -- wait -> run | dead (load failed)
local luabot_think = nil
local waits = 0
local timed = 0

local function stack(unit, name)
	local i = unit:GetModifierByName(name)
	if i == nil or i < 0 then return nil end
	return unit:GetModifierStackCount(i)
end

-- -> the settings table, or nil while the server has not written them
local function read_settings()
	local a = GetAncient(team)
	if a == nil then return nil end
	local c, seed = stack(a, "modifier_lhl_ch_cfg"), stack(a, "modifier_lhl_ch_seed")
	if c == nil or seed == nil then return nil end
	return { temp = math.floor(c % 65536 / 32) / 100, log = math.floor(c / 16) % 2, int8 = math.floor(c / 8) % 2,
		slot = c % 8, model = math.floor(c / 65536), seed = seed }
end

-- (dev, cfg.log 1) one LHL_ACT line per order the luabot issues (the bot handle's Action_* wrapped) and an LHL_HB line
-- every 5 s of game time: the decision trace for dev checks (integ/trace_diff.py)
local function fmtv(v) return v and string.format("%.1f,%.1f", v.x, v.y) or "nil" end
local function unit_desc(u)
	if u == nil then return "nil" end
	local ok, n = pcall(function() return u:GetUnitName() end)
	return (ok and n or "?") .. "@" .. fmtv(u:GetLocation())
end
local function install_trace()
	local bot = GetBot()
	local mt = getmetatable(bot)
	local idx = mt and mt.__index
	if type(idx) ~= "table" then print("[lhl-bot] trace: no method table") return end
	local function wrap(name, desc)
		local f = idx[name]
		if type(f) ~= "function" then return end
		idx[name] = function(self, ...)
			print(string.format("LHL_ACT\t%d\t%.3f\t%s\t%s", team, DotaTime(), name, desc(...)))
			return f(self, ...)
		end
	end
	wrap("Action_MoveToLocation", function(v) return fmtv(v) end)
	wrap("Action_AttackUnit", function(u) return unit_desc(u) end)
	wrap("Action_ClearActions", function() return "" end)
	wrap("Action_UseAbility", function(a) return a:GetName() end)
	wrap("Action_UseAbilityOnEntity", function(a, u) return a:GetName() .. " " .. unit_desc(u) end)
	wrap("Action_UseAbilityOnLocation", function(a, v) return a:GetName() .. " " .. fmtv(v) end)
	wrap("Action_UseAbilityOnTree", function(a, t) return a:GetName() .. " tree " .. tostring(t) end)
	wrap("ActionImmediate_SwapItems", function(a, b) return a .. " " .. b end)
end
local next_hb = 0
local function heartbeat()
	local now = DotaTime()
	if now < next_hb then return end
	next_hb = now + 5
	local bot = GetBot()
	print(string.format("LHL_HB\t%d\t%.3f\tloc=%s\thp=%d\tlh=%d\tcreeps=%d/%d\taction=%s", team, now, fmtv(bot:GetLocation()),
		bot:GetHealth(), bot:GetLastHits(), #bot:GetNearbyLaneCreeps(1600, false), #bot:GetNearbyLaneCreeps(1600, true),
		tostring(bot:GetCurrentActionType())))
end
local trace = false

local function load_bot(cfg)
	-- (this file runs in its own script scope: a plain assignment would not reach the globals that dofile'd chunks see)
	local c = {}
	for k, v in pairs(SHIPPED) do c[k] = v end
	c.bot_net_temp = cfg.temp
	c.luabot_int8 = cfg.int8
	c.bot_net_seed = cfg.seed
	c.bot_net_case = 0
	-- the model the assembly ships (integ/assemble.sh STEM writes worker_runtime/luabot_stem.lua; none: SHIPPED's)
	local sok, stem = pcall(dofile, "worker_runtime/luabot_stem")
	if sok and type(stem) == "string" and stem ~= "" and stem ~= c.luabot_stem then
		c.luabot_stem = stem
	end
	-- the lobby's model choice (an index into bot_models.lua, the shipped stems in the lobby's order)
	local mok, models = pcall(dofile, "bot_models")
	if mok and type(models) == "table" and models[cfg.model + 1] ~= nil then
		c.luabot_stem = models[cfg.model + 1]
	elseif cfg.model ~= 0 then
		print(string.format("[lhl-bot] team %d: model index %d not in bot_models (%s): %s", team, cfg.model,
			tostring(models), c.luabot_stem))
	end
	for k, v in pairs(STEM_OPTS[c.luabot_stem] or {}) do c[k] = v end
	rawset(_G, "LUABOT_CFG", c)
	local previous = rawget(_G, "Think")
	rawset(_G, "Think", nil)
	local t0 = RealTime()
	local ok, err = pcall(dofile, "worker_runtime/luabot")
	local fn = rawget(_G, "Think")
	if cfg.log == 1 then trace = true; install_trace() end
	rawset(_G, "Think", previous)
	if not ok or type(fn) ~= "function" then
		print("[lhl-bot] team " .. team .. ": luabot load failed: " .. tostring(err))
		return nil
	end
	print(string.format("[lhl-bot] team %d: luabot loaded in %.2f s: hero=%s slot=%d temp=%.2f int8=%d seed=%d stem=%s type_sample=%d",
		team, RealTime() - t0, GetBot():GetUnitName(), cfg.slot, c.bot_net_temp, c.luabot_int8, c.bot_net_seed, c.luabot_stem,
		c.bot_net_type_sample))
	return fn
end

function Think()
	if state == "dead" then return end
	if state == "wait" then
		local cfg = read_settings()
		if cfg == nil then
			waits = waits + 1
			if waits == 1 then print("[lhl-bot] team " .. team .. ": waiting for settings") end
			return
		end
		print("[lhl-bot] team " .. team .. ": settings received after " .. waits .. " waiting thinks")
		luabot_think = load_bot(cfg)
		state = luabot_think and "run" or "dead"
		if state == "dead" then return end
	end
	local t0 = timed < DEV_TIMING and RealTime() or nil
	local ok, err = pcall(luabot_think)
	if not ok then
		print("[lhl-bot] team " .. team .. ": think error: " .. tostring(err))
		state = "dead"
		return
	end
	if trace then heartbeat() end
	if t0 then
		timed = timed + 1
		print(string.format("[lhl-bot] timing team=%d dota=%.3f t0=%.6f t1=%.6f", team, DotaTime(), t0, RealTime()))
	end
end
