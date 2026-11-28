-- dev_debug.lua: the dev DebugSDK (server VM), adapted from ex3lite/Dota2_Workshop_MCP's mcp_debug.lua (MIT), for the
-- addon dev loop (dev/con.py drives it over VConsole). Loaded by addon_game_mode.lua ONLY when the command line
-- has -lhl_dev_sdk 1 (add it to the launch options): a player's game never registers these commands. Each command also refuses
-- a caller that is a remote client (Convars:GetCommandClient() of a player other than the listen-server host), so
-- even a dev host's lobby cannot be driven by a guest.
-- Commands (ID: a token chosen by the caller, echoed back to match the reply):
--   lhl_eval ID HEX     run Lua (hex-encoded: the console tokenizer eats quotes/semicolons); tries "return <code>"
--                         first. Long code: lhl_evalpart ID HEX ... then lhl_eval ID <last HEX chunk>.
--   lhl_assert ID HEX   a boolean expression -> {"pass":true|false}
--   lhl_dump ID [state|heroes|units|lobby]
--   lhl_ping ID
--   lhl_start ID MODE [-lhl_dev_KEY VALUE ...]   the dev auto-start (hvb|bvb) now, flags overriding the command line
-- Reply: one or more lines "[LHL] ID K/N <json chunk>" (chunks of <= 900 chars; con.py joins them) where the JSON is
-- {"ok":true,"v":...} or {"ok":false,"err":"..."}.

local CHUNK = 900

local function jenc(v, seen, depth)
	seen = seen or {}; depth = depth or 0
	local t = type(v)
	if t == "nil" then return "null" end
	if t == "boolean" then return v and "true" or "false" end
	if t == "number" then
		if v ~= v or v == math.huge or v == -math.huge then return "null" end
		return tostring(v)
	end
	if t == "string" then
		return '"' .. v:gsub('[%z\1-\31\\"]', function(c)
			local m = { ['"'] = '\\"', ['\\'] = '\\\\', ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t' }
			return m[c] or string.format("\\u%04x", c:byte())
		end) .. '"'
	end
	if t == "table" and type(v.entindex) == "function" then -- an entity handle: "name#index"
		local ok, s = pcall(function() return (v.GetUnitName and v:GetUnitName() or v:GetClassname()) .. "#" .. v:entindex() end)
		if ok then return jenc(s) end
	end
	if t == "table" then
		if seen[v] then return '"<cycle>"' end
		if depth > 6 then return '"<deep>"' end
		seen[v] = true
		local n, arr = 0, true
		for k in pairs(v) do n = n + 1; if type(k) ~= "number" then arr = false end end
		local parts = {}
		if arr and n > 0 and n == #v then
			for i = 1, #v do parts[i] = jenc(v[i], seen, depth + 1) end
			seen[v] = nil
			return "[" .. table.concat(parts, ",") .. "]"
		end
		for k, x in pairs(v) do parts[#parts + 1] = jenc(tostring(k), seen) .. ":" .. jenc(x, seen, depth + 1) end
		seen[v] = nil
		return "{" .. table.concat(parts, ",") .. "}"
	end
	return jenc(tostring(v))
end

local function reply(id, obj)
	local s = jenc(obj)
	local n = math.max(1, math.ceil(#s / CHUNK))
	for k = 1, n do print(string.format("[LHL] %s %d/%d %s", tostring(id), k, n, s:sub((k - 1) * CHUNK + 1, k * CHUNK))) end
end

local function unhex(h)
	if h == nil or not h:match("^%x*$") or #h % 2 ~= 0 then return nil end
	return (h:gsub("%x%x", function(c) return string.char(tonumber(c, 16)) end))
end

local parts = {} -- ID -> code so far (lhl_evalpart)

local function hero_info(h, pid)
	return { pid = pid, name = h:GetUnitName(), team = h:GetTeamNumber(), level = h:GetLevel(), alive = h:IsAlive(),
		hp = h:GetHealth(), mana = h:GetMana(), pos = { h:GetAbsOrigin().x, h:GetAbsOrigin().y },
		lh = PlayerResource:GetLastHits(pid), dn = PlayerResource:GetDenies(pid), gold = PlayerResource:GetGold(pid) }
end

local DUMPS = {
	state = function()
		local players = {}
		for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
			if PlayerResource:IsValidPlayerID(pid) then
				local h = PlayerResource:GetSelectedHeroEntity(pid)
				players[#players + 1] = { pid = pid, team = PlayerResource:GetTeam(pid), bot = PlayerResource:IsFakeClient(pid),
					hero = h and h:GetUnitName() or nil }
			end
		end
		return { state = GameRules:State_Get(), game_time = GameRules:GetGameTime(), dota_time = GameRules:GetDOTATime(false, true),
			paused = GameRules:IsGamePaused(), players = players }
	end,
	heroes = function()
		local out = {}
		for pid = 0, DOTA_MAX_TEAM_PLAYERS - 1 do
			local h = PlayerResource:IsValidPlayerID(pid) and PlayerResource:GetSelectedHeroEntity(pid)
			if h then out[#out + 1] = hero_info(h, pid) end
		end
		return out
	end,
	units = function()
		local out = {}
		for _, u in ipairs(FindUnitsInRadius(DOTA_TEAM_NOTEAM, Vector(0, 0, 0), nil, FIND_UNITS_EVERYWHERE, DOTA_UNIT_TARGET_TEAM_BOTH,
			DOTA_UNIT_TARGET_ALL, DOTA_UNIT_TARGET_FLAG_INVULNERABLE + DOTA_UNIT_TARGET_FLAG_OUT_OF_WORLD, FIND_ANY_ORDER, false)) do
			out[#out + 1] = { u:GetUnitName(), u:GetTeamNumber(), u:GetHealth(), math.floor(u:GetAbsOrigin().x), math.floor(u:GetAbsOrigin().y) }
		end
		return out
	end,
	lobby = function() return Lobby and Lobby.state or nil end,
}

local function remote_caller()
	local c = Convars:GetCommandClient()
	if c == nil then return false end -- the server's own console
	-- a player's console: only the listen-server host's own (GetListenServerHost(): the host's player pawn, which is
	-- what GetCommandClient returns for a command typed / sent over VConsole in the host's client); others refused
	return IsDedicatedServer() or GetListenServerHost == nil or c ~= GetListenServerHost()
end

local function run(id, code, as_assert)
	if code == nil then return reply(id, { ok = false, err = "bad hex" }) end
	local fn, err
	if as_assert then fn, err = loadstring("return (" .. code .. ")", "=lhl_assert")
	else
		fn, err = loadstring("return " .. code, "=lhl_eval")
		if not fn then fn, err = loadstring(code, "=lhl_eval") end
	end
	if not fn then return reply(id, { ok = false, err = err }) end
	local res = { pcall(fn) }
	if not res[1] then return reply(id, { ok = false, err = tostring(res[2]) }) end
	if as_assert then return reply(id, { ok = true, pass = res[2] and true or false, v = res[2] }) end
	local vals = {}
	for i = 2, table.maxn(res) do vals[i - 1] = res[i] end
	reply(id, { ok = true, v = (#vals <= 1) and vals[1] or vals })
end

local function guarded(name, fn)
	return function(_, id, ...)
		id = id or "0"
		if remote_caller() then return reply(id, { ok = false, err = name .. ": refused (not the local host)" }) end
		local ok, e = pcall(fn, id, ...)
		if not ok then reply(id, { ok = false, err = tostring(e) }) end
	end
end

local CMDS = {
	lhl_ping = function(id) reply(id, { ok = true, v = { sdk = 1, t = GameRules:GetGameTime(), state = GameRules:State_Get() } }) end,
	lhl_evalpart = function(id, h) local s = unhex(h); if s then parts[id] = (parts[id] or "") .. s end end,
	lhl_eval = function(id, h)
		local s = unhex(h or "")
		local code = s and ((parts[id] or "") .. s) or nil
		parts[id] = nil
		run(id, code, false)
	end,
	lhl_assert = function(id, h) run(id, unhex(h or ""), true) end,
	-- lhl_start ID MODE [-lhl_dev_KEY VALUE ...]: the dev auto-start now (in the setup state), with these flags
	-- instead of the command line's (addon_game_mode.lua DevArg). E.g. lhl_start x bvb -lhl_dev_log 1
	lhl_start = function(id, mode, ...)
		local a = { ... }
		DevArgs = { ["-lhl_dev"] = mode }
		for i = 1, #a - 1, 2 do DevArgs[a[i]] = a[i + 1] end
		local gm = GameRules.LastHitMid
		gm.dev_done, gm.dev_ticks = false, 99
		gm:DevAutoStart()
		reply(id, { ok = true, v = { state = GameRules:State_Get(), locked = Lobby.state.locked, args = DevArgs } })
	end,
	lhl_dump = function(id, section)
		local f = DUMPS[section or "state"]
		if not f then return reply(id, { ok = false, err = "sections: state heroes units lobby" }) end
		reply(id, { ok = true, v = f() })
	end,
}

-- Convars:RegisterCommand twice for one name (script_reload re-runs this file) errors; the closures look up CMDS
-- through the global DevDebug.dispatch, so a reload swaps the bodies (and the guard) without re-registering.
DevDebug = DevDebug or { registered = {} }
DevDebug.CMDS = CMDS
DevDebug.dispatch = function(name, ...) return guarded(name, CMDS[name])(...) end
for name in pairs(CMDS) do
	if not DevDebug.registered[name] then
		DevDebug.registered[name] = true
		Convars:RegisterCommand(name, function(...) return DevDebug.dispatch(name, ...) end, "lhl dev SDK", 0)
	end
end
print("[LHL] sdk loaded (" .. (DevDebug.loads and "reload" or "first load") .. ")")
DevDebug.loads = (DevDebug.loads or 0) + 1
