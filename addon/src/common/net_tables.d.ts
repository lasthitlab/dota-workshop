// Net tables shared by the server Lua (game/scripts/vscripts) and Panorama (src/panorama).
// Every table must also be listed in game/scripts/custom_net_tables.txt.
// Wire format reminders (NetworkedData<T> in @moddota/panorama-types models them):
//   - Lua arrays arrive as objects keyed "1", "2", ... (use EvU.luaArray)
//   - Lua booleans arrive as 0/1 (sometimes true/false; use EvU.truthy)
// Each value must stay far below the 16 KB per-key limit; these are a few hundred bytes.

type EvMode = "hvb" | "bvb"; // Human vs Bot, Bot vs Bot
type EvTeam = "radiant" | "dire";
type EvPrecision = "fast" | "exact"; // fast = int8 forward, exact = double

/** lobby/settings: the authoritative lobby state, written only by lobby.lua. */
interface EvLobbySettings {
    mode: EvMode;
    /** Human vs Bot: the human's side; the bot takes the other one. */
    human_team: EvTeam;
    human_hero: string;
    /** Human vs Bot: the bot's hero. Bot vs Bot: the Radiant bot's hero. */
    bot1_hero: string;
    /** Bot vs Bot only: the Dire bot's hero. */
    bot2_hero: string;
    temperature: number;
    precision: EvPrecision;
    /** The bot's model: a stem of EvLobbyOptions.models. */
    model: string;
    /** -1 = random (resolved into seed_used at Start). */
    seed: number;
    /** -1 until Start; then the seed the bots actually use. */
    seed_used: number;
    /** true once the host pressed Start: no further edits. */
    locked: boolean;
    /** Player ID holding host privileges, -1 if not known yet. */
    host_id: number;
    /** Bumped on every write; lets the UI drop stale echoes. */
    rev: number;
    /** Last rejected edit, for the host's status line ("" if none). */
    last_error: string;
}

interface EvHeroOption {
    name: string; // npc_dota_hero_*
    /** 1 = trained/evaluated, 0 = experimental (untrained). */
    trained: boolean;
}

/** lobby/options: static choices and ranges, written once by lobby.lua. */
interface EvLobbyOptions {
    heroes: EvHeroOption[];
    temp_min: number;
    temp_max: number;
    temp_step: number;
    temp_default: number;
    seed_max: number;
    /** The model stems the bot can run (the first is the default); label token lhl_model_<stem>. */
    models: string[];
}

/** botstat/<bot player id>: per-bot runtime stats, written by botstat.lua at most every 2 s per bot. */
interface EvBotStat {
    player_id: number;
    team: EvTeam | "";
    hero: string;
    temperature: number;
    precision: EvPrecision | "";
    model: string;
    /** Mean / p95 ms per decision step over the last `window` steps. */
    mean_ms: number;
    p95_ms: number;
    max_ms: number;
    window: number;
    /** Decision steps taken since the bot started. */
    steps: number;
    /** Game time (s) of this write. */
    t: number;
}

interface CustomNetTableDeclarations {
    lobby: {
        settings: EvLobbySettings;
        options: EvLobbyOptions;
    };
    botstat: {
        [playerId: string]: EvBotStat;
    };
    /** cs/score: last hits / denies per side, from the server's PlayerResource (addon_game_mode.lua CsThink). */
    cs: {
        score: { radiant_lh: number; radiant_dn: number; dire_lh: number; dire_dn: number };
        /** cs/end: the result, set at game over (addon_game_mode.lua EndGame); the HUD shows its result panel. */
        end: { winner: number; reason: string };
    };
}
