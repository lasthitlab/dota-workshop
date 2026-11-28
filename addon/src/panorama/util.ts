// Shared helpers, included by every layout before its own script (one global: EvU).
// Files here are plain scripts (no import/export): tsc emits one .js per .ts, each layout <include>s what it needs.

namespace EvU {
    /** Lua booleans reach Panorama as 0/1 (sometimes true/false, or "0"/"1" after a round trip): accept all. */
    export function truthy(v: unknown): boolean {
        return v === true || v === 1 || v === "1" || v === "true";
    }

    /** Lua arrays arrive as objects keyed "1", "2", ... (or a real array): return a JS array in key order. */
    export function luaArray<T>(v: unknown): T[] {
        if (v === null || v === undefined) return [];
        if (Array.isArray(v)) return v as T[];
        if (typeof v !== "object") return [];
        const obj = v as { [k: string]: T };
        return Object.keys(obj)
            .filter((k) => /^\d+$/.test(k))
            .sort((a, b) => Number(a) - Number(b))
            .map((k) => obj[k]);
    }

    export function num(v: unknown, fallback: number): number {
        const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
        return isFinite(n) ? n : fallback;
    }

    export function str(v: unknown, fallback: string): string {
        return typeof v === "string" ? v : fallback;
    }

    /** "npc_dota_hero_nevermore" -> its localized name (the engine's own token). */
    export function heroName(hero: string): string {
        return hero === "" ? "-" : $.Localize("#" + hero);
    }

    export function loc(token: string): string {
        return $.Localize("#" + token);
    }

    export function isHost(): boolean {
        const info = Game.GetLocalPlayerInfo();
        // GetLocalPlayerInfo can be undefined in the first frames of setup.
        return info !== undefined && info !== null && truthy(info.player_has_host_privileges);
    }

    /** JSON-ish dump of a net table for $.Msg (keys sorted, nested objects expanded). */
    export function dumpTable(name: keyof CustomNetTableDeclarations): string {
        // (widened: the union of the tables' row types collapses to never once their key types differ)
        const rows = CustomNetTables.GetAllTableValues(name) as { key: string; value: unknown }[];
        const out: string[] = [];
        for (const row of rows) {
            out.push("  " + String(row.key) + " = " + JSON.stringify(row.value));
        }
        out.sort();
        return name + " (" + rows.length + " keys)\n" + out.join("\n");
    }
}
