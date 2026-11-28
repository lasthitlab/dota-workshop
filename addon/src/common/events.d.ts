// Custom game events (client -> server). The server reads the sender from the PlayerID field the engine adds;
// a client cannot spoof it. Handlers: game/scripts/vscripts/lobby.lua.

type EvLobbyKey = "mode" | "human_team" | "human_hero" | "bot1_hero" | "bot2_hero" | "temperature" | "precision" | "model" | "seed";

interface EvLobbySetEvent {
    key: EvLobbyKey;
    /** Strings for enums / hero names / seed text ("" = random), numbers for temperature. */
    value: string | number;
}

interface EvLobbyStartEvent {}

/** the HUD's result panel: the host asks for another game (end_replay: the addon relaunched, OnReplay) or to
 *  end it (end_leave: Dota's own ending, OnLeave). */
interface EvReplayEvent {}

interface CustomGameEventDeclarations {
    lobby_set: EvLobbySetEvent;
    lobby_start: EvLobbyStartEvent;
    end_replay: EvReplayEvent;
    end_leave: EvReplayEvent;
}
