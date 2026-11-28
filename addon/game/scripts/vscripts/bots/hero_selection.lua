-- hero_selection.lua (bot VM): the bots are created by the server (bot_runtime.lua AddBotPlayerWithEntityScript) with
-- their heroes; this only gives them the mid lane (CDOTA_Bot_Script:GetAssignedLane), as in the training games.
function UpdateLaneAssignments()
	return { [1] = LANE_MID, [2] = LANE_MID, [3] = LANE_MID, [4] = LANE_MID, [5] = LANE_MID }
end
