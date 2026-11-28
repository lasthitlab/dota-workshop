"use strict";
// In-game HUD overlay (custom_ui_manifest type "Hud"): one row per bot from net table botstat/<bot player id>,
// written by botstat.lua at most every 2 s per bot. Rows are created once per key and then only updated.
(function () {
    const root = $.GetContextPanel();
    const P = (id) => {
        const p = root.FindChildTraverse(id);
        if (p === null)
            throw new Error("hud: missing panel #" + id);
        return p;
    };
    const panel = P("BotStatPanel");
    const list = P("BotStatList");
    const toggle = P("BotStatToggle");
    const dump = P("BotStatDump");
    const empty = P("BotStatEmpty");
    const rows = {};
    let collapsed = false;
    toggle.SetPanelEvent("onactivate", () => {
        collapsed = !collapsed;
        panel.SetHasClass("EvCollapsed", collapsed);
    });
    dump.SetPanelEvent("onactivate", () => {
        $.Msg("[lhl] " + EvU.dumpTable("lobby"));
        $.Msg("[lhl] " + EvU.dumpTable("botstat"));
    });
    function label(parent, cls) {
        const l = $.CreatePanel("Label", parent, "");
        l.AddClass(cls);
        return l;
    }
    function rowFor(key) {
        const existing = rows[key];
        if (existing !== undefined)
            return existing;
        const p = $.CreatePanel("Panel", list, "Bot_" + key);
        p.AddClass("EvBotRow");
        const icon = $.CreatePanel("DOTAHeroImage", p, "");
        icon.heroimagestyle = "icon";
        icon.AddClass("EvBotIcon");
        const text = $.CreatePanel("Panel", p, "");
        text.AddClass("EvBotText");
        const row = {
            panel: p,
            icon,
            name: label(text, "EvBotName"),
            sampling: label(text, "EvBotLine"),
            timing: label(text, "EvBotLine"),
            steps: label(text, "EvBotLine"),
        };
        rows[key] = row;
        return row;
    }
    function update(key, v) {
        if (v === null)
            return;
        const r = rowFor(key);
        const hero = EvU.str(v.hero, "");
        if (r.icon.heroname !== hero)
            r.icon.heroname = hero;
        const team = EvU.str(v.team, "");
        r.panel.SetHasClass("EvRadiant", team === "radiant");
        r.panel.SetHasClass("EvDire", team === "dire");
        r.name.text = EvU.heroName(hero) + (team !== "" ? "  (" + EvU.loc("lhl_team_" + team) + ")" : "");
        const prec = EvU.str(v.precision, "");
        const model = EvU.str(v.model, "");
        r.sampling.text =
            (model === "" ? "" : EvU.loc("lhl_model_" + model) + "   ") +
                EvU.loc("lhl_hud_temp") + " " + EvU.num(v.temperature, 0).toFixed(2) +
                "   " + (prec === "" ? "-" : EvU.loc("lhl_precision_" + prec));
        r.timing.text =
            EvU.loc("lhl_hud_ms") + " " + EvU.num(v.mean_ms, 0).toFixed(1) + " / " + EvU.num(v.p95_ms, 0).toFixed(1) +
                "  (" + EvU.loc("lhl_hud_max") + " " + EvU.num(v.max_ms, 0).toFixed(1) + ")";
        r.steps.text = EvU.loc("lhl_hud_steps") + " " + EvU.num(v.steps, 0).toFixed(0);
        empty.visible = false;
    }
    // Side: away from the shop. Default HUD (minimap left) opens the shop on the right, so the panel goes left;
    // flipped HUD (minimap right, shop left; the dev client's setting) keeps it right. Both clear the spectator
    // playback bar (top right) by sitting below it. Re-checked each second: the option can change mid-game.
    function placeSide() {
        panel.SetHasClass("EvLeft", !Game.IsHUDFlipped());
        $.Schedule(1, placeSide);
    }
    placeSide();
    // Last hits / denies per side from net table cs/score (server PlayerResource; the client's Players.GetLastHits
    // is wrong for the opponent).
    const csRadiant = P("CsRadiant");
    const csDire = P("CsDire");
    function csText(side, lh, dn) {
        return EvU.loc("lhl_team_" + side) + "  " + EvU.loc("lhl_hud_lh") + " " + lh + " / " +
            EvU.loc("lhl_hud_dn") + " " + dn;
    }
    function showCs(v) {
        if (v === null || v === undefined)
            return; // (GetTableValue: undefined before the key exists)
        csRadiant.text = csText("radiant", EvU.num(v.radiant_lh, 0), EvU.num(v.radiant_dn, 0));
        csDire.text = csText("dire", EvU.num(v.dire_lh, 0), EvU.num(v.dire_dn, 0));
    }
    showCs({ radiant_lh: 0, radiant_dn: 0, dire_lh: 0, dire_dn: 0 });
    CustomNetTables.SubscribeNetTableListener("cs", (_t, key, value) => {
        if (String(key) === "score")
            showCs(value);
    });
    showCs(CustomNetTables.GetTableValue("cs", "score"));
    CustomNetTables.SubscribeNetTableListener("botstat", (_table, key, value) => {
        update(String(key), value);
    });
    for (const kv of CustomNetTables.GetAllTableValues("botstat")) {
        update(String(kv.key), kv.value);
    }
})();
