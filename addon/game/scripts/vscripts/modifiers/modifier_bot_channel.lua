-- modifier_lhl_ch_cfg / modifier_lhl_ch_seed: the server -> bot VM settings channel (bot_runtime.lua). No
-- properties, no states, no effect: only the stack count carries a value, read by bots/bot_generic.lua with
-- GetModifierByName / GetModifierStackCount on the bot team's ancient. NOT hidden: the bot API does not list hidden
-- modifiers (a hidden one -> GetModifierByName -1).
local function make()
	local m = class({})
	function m:IsHidden() return false end
	function m:IsPurgable() return false end
	function m:IsDebuff() return false end
	function m:RemoveOnDeath() return false end
	function m:GetAttributes() return MODIFIER_ATTRIBUTE_PERMANENT + MODIFIER_ATTRIBUTE_IGNORE_INVULNERABLE end
	return m
end
modifier_lhl_ch_cfg = make()
modifier_lhl_ch_seed = make()
