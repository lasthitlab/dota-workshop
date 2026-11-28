"use strict";
// Shared helpers, included by every layout before its own script (one global: EvU).
// Files here are plain scripts (no import/export): tsc emits one .js per .ts, each layout <include>s what it needs.
var EvU;
(function (EvU) {
    /** Lua booleans reach Panorama as 0/1 (sometimes true/false, or "0"/"1" after a round trip): accept all. */
    function truthy(v) {
        return v === true || v === 1 || v === "1" || v === "true";
    }
    EvU.truthy = truthy;
    /** Lua arrays arrive as objects keyed "1", "2", ... (or a real array): return a JS array in key order. */
    function luaArray(v) {
        if (v === null || v === undefined)
            return [];
        if (Array.isArray(v))
            return v;
        if (typeof v !== "object")
            return [];
        const obj = v;
        return Object.keys(obj)
            .filter((k) => /^\d+$/.test(k))
            .sort((a, b) => Number(a) - Number(b))
            .map((k) => obj[k]);
    }
    EvU.luaArray = luaArray;
    function num(v, fallback) {
        const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
        return isFinite(n) ? n : fallback;
    }
    EvU.num = num;
    function str(v, fallback) {
        return typeof v === "string" ? v : fallback;
    }
    EvU.str = str;
    /** "npc_dota_hero_nevermore" -> its localized name (the engine's own token). */
    function heroName(hero) {
        return hero === "" ? "-" : $.Localize("#" + hero);
    }
    EvU.heroName = heroName;
    function loc(token) {
        return $.Localize("#" + token);
    }
    EvU.loc = loc;
    function isHost() {
        const info = Game.GetLocalPlayerInfo();
        // GetLocalPlayerInfo can be undefined in the first frames of setup.
        return info !== undefined && info !== null && truthy(info.player_has_host_privileges);
    }
    EvU.isHost = isHost;
    /** JSON-ish dump of a net table for $.Msg (keys sorted, nested objects expanded). */
    function dumpTable(name) {
        // (widened: the union of the tables' row types collapses to never once their key types differ)
        const rows = CustomNetTables.GetAllTableValues(name);
        const out = [];
        for (const row of rows) {
            out.push("  " + String(row.key) + " = " + JSON.stringify(row.value));
        }
        out.sort();
        return name + " (" + rows.length + " keys)\n" + out.join("\n");
    }
    EvU.dumpTable = dumpTable;
})(EvU || (EvU = {}));
