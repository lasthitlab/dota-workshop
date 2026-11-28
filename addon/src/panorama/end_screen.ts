// The result panel in the HUD (hud.xml #EndPanel), shown once the server sets net table cs/end at game over
// (addon_game_mode.lua EndGame); the game keeps running behind it, both heroes frozen:
//   Play again (host): end_replay -> the server relaunches the addon (back to the setup screen, a new game);
//   Leave (host): end_leave -> Dota's own ending (victory banner, default end screen).
// (Not a custom EndScreen: after POST_GAME the server runs none of our Lua, so Play again there would do nothing.)

(function () {
    const root = $.GetContextPanel();
    const P = <T extends Panel>(id: string): T => {
        const p = root.FindChildTraverse(id);
        if (p === null) throw new Error("end panel: missing panel #" + id);
        return p as T;
    };
    const panel = P("EndPanel");
    const title = P<LabelPanel>("EndTitle");
    const score = P<LabelPanel>("EndScore");
    const status = P<LabelPanel>("EndStatus");
    const replay = P<Button>("ReplayButton");
    const leave = P<Button>("LeaveButton");
    let shown = false;

    function show(end: NetworkedData<CustomNetTableDeclarations["cs"]["end"]> | null): void {
        if (end === null || end === undefined || shown) return;  // (GetTableValue: undefined before the key exists)
        shown = true;
        const winner = EvU.num(end.winner, -1);
        const mine = Players.GetTeam(Players.GetLocalPlayer()) as number;
        title.SetHasClass("EvWin", false);
        title.SetHasClass("EvLose", false);
        if (mine === DOTATeam_t.DOTA_TEAM_GOODGUYS || mine === DOTATeam_t.DOTA_TEAM_BADGUYS) {
            const won = winner === mine;
            title.text = EvU.loc(won ? "lhl_end_win" : "lhl_end_lose");
            title.SetHasClass(won ? "EvWin" : "EvLose", true);
        } else {
            title.text = EvU.loc("lhl_team_" + (winner === DOTATeam_t.DOTA_TEAM_GOODGUYS ? "radiant" : "dire")) + " " +
                EvU.loc("lhl_end_wins");
        }
        const cs = CustomNetTables.GetTableValue("cs", "score");
        if (cs !== null && cs !== undefined) {
            score.text =
                EvU.loc("lhl_team_radiant") + "  " + EvU.loc("lhl_hud_lh") + " " + EvU.num(cs.radiant_lh, 0) + " / " +
                EvU.loc("lhl_hud_dn") + " " + EvU.num(cs.radiant_dn, 0) + "     " +
                EvU.loc("lhl_team_dire") + "  " + EvU.loc("lhl_hud_lh") + " " + EvU.num(cs.dire_lh, 0) + " / " +
                EvU.loc("lhl_hud_dn") + " " + EvU.num(cs.dire_dn, 0);
        }
        const host = EvU.isHost();
        replay.enabled = host;
        leave.enabled = host;
        status.text = host ? "" : EvU.loc("lhl_end_host_only");
        panel.AddClass("EvShown");
        $.Msg("[lhl] end panel: winner " + winner + " local team " + mine + " host " + host);
    }

    replay.SetPanelEvent("onactivate", () => {
        if (!replay.enabled) return;
        replay.enabled = false;
        leave.enabled = false;
        status.text = EvU.loc("lhl_end_restarting");
        GameEvents.SendCustomGameEventToServer("end_replay", {});
    });
    leave.SetPanelEvent("onactivate", () => {
        if (!leave.enabled) return;
        replay.enabled = false;
        leave.enabled = false;
        panel.RemoveClass("EvShown");
        GameEvents.SendCustomGameEventToServer("end_leave", {});
    });

    CustomNetTables.SubscribeNetTableListener("cs", (_t, key, value) => {
        if (String(key) === "end") show(value as NetworkedData<CustomNetTableDeclarations["cs"]["end"]>);
    });
    show(CustomNetTables.GetTableValue("cs", "end"));
})();
