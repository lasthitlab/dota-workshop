-- botstat.lua: per-bot runtime stats for the HUD (net table "botstat", key = bot player id as a string).
--
-- BotStat.Report(playerId, fields)   called by the bot runtime, typically once per decision step:
--   fields.step_ms      (number, optional) wall time of this decision step; aggregated here (window of the last
--                        WINDOW steps for mean / p95 / max, plus the total step count)
--   fields.steps        (number, optional) overrides the step count (else +1 per report carrying step_ms)
--   fields.hero, fields.team ("radiant"|"dire"), fields.temperature, fields.precision ("fast"|"exact"), fields.model (a stem)
--                        (optional) static descriptors, kept from the last report that carried them
-- Net table writes are throttled to one per bot every MIN_INTERVAL seconds of game time (a write happens inside a
-- Report call; a bot that stops reporting keeps its last row). BotStat.Flush(playerId) forces a write.
-- Each value is ~11 scalar fields (~300 bytes), far below the 16 KB per-key limit.

BotStat = BotStat or {}
BotStat.MIN_INTERVAL = 2.0
BotStat.WINDOW = 256
BotStat.bots = BotStat.bots or {}

-- Clock: game time in the game; tests replace BotStat.clock and BotStat.write.
BotStat.clock = BotStat.clock or function()
	return GameRules:GetGameTime()
end
BotStat.write = BotStat.write or function(key, value)
	CustomNetTables:SetTableValue("botstat", key, value)
end

local function round2(x)
	return math.floor(x * 100 + 0.5) / 100
end

local function bot_for(pid)
	local b = BotStat.bots[pid]
	if b == nil then
		b = { ring = {}, head = 0, n = 0, steps = 0, last_write = nil, dirty = false,
			hero = "", team = "", temperature = 0, precision = "", model = "" }
		BotStat.bots[pid] = b
	end
	return b
end

-- Summary of the ring: mean, p95 (nearest rank), max, count. Pure on the bot record.
function BotStat.Summary(b)
	local n = b.n
	if n == 0 then return 0, 0, 0, 0 end
	local sorted, sum = {}, 0
	for i = 1, n do
		local v = b.ring[i]
		sorted[i] = v
		sum = sum + v
	end
	table.sort(sorted)
	local rank = math.ceil(0.95 * n)
	if rank < 1 then rank = 1 end
	return sum / n, sorted[rank], sorted[n], n
end

function BotStat.Row(pid)
	local b = bot_for(pid)
	local mean, p95, max, n = BotStat.Summary(b)
	return {
		player_id = pid,
		team = b.team,
		hero = b.hero,
		temperature = round2(b.temperature),
		precision = b.precision,
		model = b.model,
		mean_ms = round2(mean),
		p95_ms = round2(p95),
		max_ms = round2(max),
		window = n,
		steps = b.steps,
		t = round2(BotStat.clock()),
	}
end

function BotStat.Flush(pid)
	local b = bot_for(pid)
	BotStat.write(tostring(pid), BotStat.Row(pid))
	b.last_write = BotStat.clock()
	b.dirty = false
end

function BotStat.Report(pid, fields)
	if type(pid) ~= "number" then return end
	local b = bot_for(pid)
	fields = fields or {}
	if type(fields.hero) == "string" then b.hero = fields.hero end
	if fields.team == "radiant" or fields.team == "dire" then b.team = fields.team end
	if type(fields.temperature) == "number" then b.temperature = fields.temperature end
	if fields.precision == "fast" or fields.precision == "exact" then b.precision = fields.precision end
	if type(fields.model) == "string" then b.model = fields.model end
	local ms = fields.step_ms
	if type(ms) == "number" and ms == ms and ms >= 0 then
		b.head = b.head % BotStat.WINDOW + 1
		b.ring[b.head] = ms
		if b.n < BotStat.WINDOW then b.n = b.n + 1 end
		b.steps = b.steps + 1
	end
	if type(fields.steps) == "number" then b.steps = fields.steps end
	b.dirty = true
	local now = BotStat.clock()
	if b.last_write == nil or now - b.last_write >= BotStat.MIN_INTERVAL then
		BotStat.Flush(pid)
	end
end

return BotStat
