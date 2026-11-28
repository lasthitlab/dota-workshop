// GameSetup panel (custom_ui_manifest type "GameSetup", replaces team select).
// Renders ONLY from net table lobby/{settings,options}; every edit is a request to the server (lobby_set), which
// validates host privileges and values and writes the authoritative state back. The tree is built once; renders only
// toggle classes / visibility / values (Panorama gotcha: do not rebuild panels on every update).

(function () {
    type ChoiceButton = { value: string; panel: Panel };

    const root = $.GetContextPanel();
    const P = <T extends Panel>(id: string): T => {
        const p = root.FindChildTraverse(id);
        if (p === null) throw new Error("game_setup: missing panel #" + id);
        return p as T;
    };

    const modeGroup = P("ModeGroup");
    const teamGroup = P("TeamGroup");
    const precisionGroup = P("PrecisionGroup");
    const modelGroup = P("ModelGroup");
    const humanHeroGroup = P("HumanHeroGroup");
    const bot1HeroGroup = P("Bot1HeroGroup");
    const bot2HeroGroup = P("Bot2HeroGroup");
    const humanSection = P("HumanSection");
    const bot2Row = P("Bot2Row");
    const bot1Label = P<LabelPanel>("Bot1Label");
    const tempSlider = P("TempSlider") as Panel & SliderPanel; // Slider is a Panel; the typings derive it from PanelBase
    const tempValue = P<LabelPanel>("TempValue");
    const seedEntry = P<TextEntry>("SeedEntry");
    const seedRandom = P<Button>("SeedRandom");
    const seedUsed = P<LabelPanel>("SeedUsed");
    const startButton = P<Button>("StartButton");
    const hostNote = P<LabelPanel>("HostNote");
    const statusLine = P<LabelPanel>("StatusLine");

    const groups: { [key: string]: ChoiceButton[] } = {};
    let heroesBuilt = false;
    let settings: NetworkedData<EvLobbySettings> | null = null;
    let tempSendScheduled: ScheduleID | null = null;

    function canEdit(): boolean {
        return EvU.isHost() && settings !== null && !EvU.truthy(settings.locked);
    }

    function send(key: EvLobbyKey, value: string | number): void {
        if (!canEdit()) return; // the server checks again; this only avoids useless traffic
        GameEvents.SendCustomGameEventToServer("lobby_set", { key, value });
    }

    function addChoice(group: Panel, key: EvLobbyKey, value: string, build: (button: Panel) => void): void {
        const button = $.CreatePanel("Button", group, group.id + "_" + value);
        button.AddClass("EvChoice");
        build(button);
        button.SetPanelEvent("onactivate", () => send(key, value));
        (groups[key] = groups[key] || []).push({ value, panel: button });
    }

    function addTextChoice(group: Panel, key: EvLobbyKey, value: string, token: string): void {
        addChoice(group, key, value, (button) => {
            const label = $.CreatePanel("Label", button, "");
            label.text = EvU.loc(token);
        });
    }

    function addHeroChoices(group: Panel, key: EvLobbyKey, heroes: NetworkedData<EvHeroOption>[]): void {
        for (const h of heroes) {
            const name = EvU.str(h.name, "");
            if (name === "") continue;
            const trained = EvU.truthy(h.trained);
            addChoice(group, key, name, (button) => {
                button.AddClass("EvHeroChoice");
                button.SetHasClass("EvExperimental", !trained);
                const img = $.CreatePanel("DOTAHeroImage", button, "");
                img.heroname = name;
                img.heroimagestyle = "icon";
                img.AddClass("EvHeroIcon");
                const label = $.CreatePanel("Label", button, "");
                label.AddClass("EvHeroName");
                label.text = EvU.heroName(name);
                if (!trained) {
                    const tag = $.CreatePanel("Label", button, "");
                    tag.AddClass("EvExperimentalTag");
                    tag.text = EvU.loc("lhl_experimental");
                }
            });
        }
    }

    function buildStatic(): void {
        addTextChoice(modeGroup, "mode", "hvb", "lhl_mode_hvb");
        addTextChoice(modeGroup, "mode", "bvb", "lhl_mode_bvb");
        addTextChoice(teamGroup, "human_team", "radiant", "lhl_team_radiant");
        addTextChoice(teamGroup, "human_team", "dire", "lhl_team_dire");
        addTextChoice(precisionGroup, "precision", "fast", "lhl_precision_fast");
        addTextChoice(precisionGroup, "precision", "exact", "lhl_precision_exact");

        tempSlider.SetPanelEvent("onvaluechanged", () => {
            // Debounce: a drag fires many events; send the latest value at most every 0.15 s.
            if (tempSendScheduled !== null) return;
            tempSendScheduled = $.Schedule(0.15, () => {
                tempSendScheduled = null;
                send("temperature", Math.round(tempSlider.value * 100) / 100);
            });
        });
        const submitSeed = () => send("seed", seedEntry.text.trim());
        seedEntry.SetPanelEvent("oninputsubmit", submitSeed);
        seedEntry.SetPanelEvent("onblur", submitSeed);
        seedRandom.SetPanelEvent("onactivate", () => send("seed", ""));
        startButton.SetPanelEvent("onactivate", () => {
            if (!canEdit()) return;
            GameEvents.SendCustomGameEventToServer("lobby_start", {});
        });
    }

    function buildOptions(options: NetworkedData<EvLobbyOptions>): void {
        if (heroesBuilt) return;
        const heroes = EvU.luaArray<NetworkedData<EvHeroOption>>(options.heroes);
        if (heroes.length === 0) return;
        heroesBuilt = true;
        for (const m of EvU.luaArray<string>(options.models)) {
            if (typeof m === "string" && m !== "") addTextChoice(modelGroup, "model", m, "lhl_model_" + m);
        }
        addHeroChoices(humanHeroGroup, "human_hero", heroes);
        addHeroChoices(bot1HeroGroup, "bot1_hero", heroes);
        addHeroChoices(bot2HeroGroup, "bot2_hero", heroes);
        tempSlider.min = EvU.num(options.temp_min, 0.3);
        tempSlider.max = EvU.num(options.temp_max, 1.5);
        tempSlider.increment = EvU.num(options.temp_step, 0.05);
        render();
    }

    function renderGroup(key: EvLobbyKey, selected: string, editable: boolean): void {
        for (const c of groups[key] || []) {
            c.panel.SetHasClass("EvSelected", c.value === selected);
            c.panel.enabled = editable;
        }
    }

    function render(): void {
        const host = EvU.isHost();
        root.SetHasClass("EvIsHost", host);
        hostNote.visible = !host;
        if (settings === null) {
            statusLine.text = EvU.loc("lhl_status_waiting");
            startButton.enabled = false;
            return;
        }
        const s = settings;
        const locked = EvU.truthy(s.locked);
        const editable = host && !locked;
        const mode = EvU.str(s.mode, "hvb");
        root.SetHasClass("EvLocked", locked);

        renderGroup("mode", mode, editable);
        renderGroup("human_team", EvU.str(s.human_team, "radiant"), editable);
        renderGroup("human_hero", EvU.str(s.human_hero, ""), editable);
        renderGroup("bot1_hero", EvU.str(s.bot1_hero, ""), editable);
        renderGroup("bot2_hero", EvU.str(s.bot2_hero, ""), editable);
        renderGroup("precision", EvU.str(s.precision, "fast"), editable);
        renderGroup("model", EvU.str(s.model, ""), editable);

        // Same tree for both modes; only visibility and the bot-1 caption change.
        humanSection.visible = mode === "hvb";
        bot2Row.visible = mode === "bvb";
        bot1Label.text = EvU.loc(mode === "hvb" ? "lhl_bot_hero" : "lhl_bot_radiant");

        const temp = EvU.num(s.temperature, 0.7);
        tempSlider.enabled = editable;
        if (!tempSlider.mousedown && tempSendScheduled === null) tempSlider.SetValueNoEvents(temp);
        tempValue.text = temp.toFixed(2);

        const seed = EvU.num(s.seed, -1);
        seedEntry.enabled = editable;
        seedRandom.enabled = editable;
        if (!seedEntry.BHasKeyFocus()) seedEntry.text = seed < 0 ? "" : String(seed);
        const used = EvU.num(s.seed_used, -1);
        seedUsed.text = used >= 0 ? EvU.loc("lhl_seed_used") + " " + used : seed < 0 ? EvU.loc("lhl_seed_is_random") : "";

        startButton.enabled = editable;
        const err = EvU.str(s.last_error, "");
        if (locked) statusLine.text = EvU.loc("lhl_status_starting");
        else if (host && err !== "") statusLine.text = EvU.loc("lhl_status_rejected") + " " + err;
        else statusLine.text = host ? EvU.loc("lhl_status_host") : EvU.loc("lhl_status_guest");
    }

    buildStatic();
    CustomNetTables.SubscribeNetTableListener("lobby", (_table, key, value) => {
        if (key === "settings") {
            settings = value as NetworkedData<EvLobbySettings>;
            render();
        } else if (key === "options") {
            buildOptions(value as NetworkedData<EvLobbyOptions>);
        }
    });
    // Initial state: the listener only fires on changes made after subscribing.
    const options0 = CustomNetTables.GetTableValue("lobby", "options");
    if (options0 !== null) buildOptions(options0);
    settings = CustomNetTables.GetTableValue("lobby", "settings");
    render();
    // Host privileges can arrive after the first frame; re-render once a second until the game leaves setup.
    const poll = () => {
        render();
        if (Game.GameStateIsBefore(DOTA_GameState.DOTA_GAMERULES_STATE_HERO_SELECTION)) $.Schedule(1, poll);
    };
    $.Schedule(1, poll);
})();
