# The bot runtime

How the addon starts the bot, what the bot does per step, and the files a model is made of.

Contents

1. [From the lobby to the bot VM](#1-from-the-lobby-to-the-bot-vm)
2. [One step](#2-one-step)
3. [Options](#3-options)
4. [Model files](#4-model-files)
5. [The forward](#5-the-forward)
6. [Removing the 49-column path](#6-removing-the-49-column-path)

---

## 1. From the lobby to the bot VM

Dota runs two kinds of Lua state: the server VM (the game mode's scripts) and one bot VM per team (the standard bot
API: `GetBot()`, `Action_*`, no net tables, no convars, no game rules). The bot needs the lobby's settings, which live
in the server VM:

1. The host locks the lobby (`lobby.lua`); at PRE_GAME `bot_runtime.lua` `SpawnBots` puts two visible, effect-free
   modifiers on the bot team's ancient: `modifier_lhl_ch_cfg` with stack count
   `model_index * 65536 + temperature_centi * 32 + log * 16 + int8 * 8 + slot` and `modifier_lhl_ch_seed` with the
   seed. (The bot API does not list hidden modifiers.)
2. It creates the bot with `GameRules:AddBotPlayerWithEntityScript` and starts the bot thinks
   (`dota_bot_mode 1` by default; the other start paths are dev options, `-lhl_dev_botstart`).
3. The bot VM runs `bots/bot_generic.lua`. Its first think that finds the two modifiers decodes them, builds
   `LUABOT_CFG` (the shipped options, the lobby's temperature, precision and seed, the chosen model's stem from
   `bot_models.lua`, the model's own options from `STEM_OPTS`) and loads `worker_runtime/luabot.lua`, which loads
   `botnet.lua`, `rng.lua` and the model's `<stem>_net.lua` / `<stem>_tab.lua`.

Back to the server: the bot VM cannot write anything the server reads, so the server measures step times itself
(the time from its own think to a bot's first order in the tick, `BotRuntime.OrderFilter`) for the HUD.

The order filter also turns the bot's move onto a river power-rune spot into a pickup of the rune there, since the
stock `Action_PickUpRune` there is a no-op in a custom game (luabot option `luabot_rune_move`).

## 2. One step

`luabot.lua` `think()`, once per 0.1 s of game time from the horn (DotaTime 0):

1. **State window.** The models are trained on 300-step windows with no history, so the network state is cleared
   every 300 steps (`RESET_STEPS`).
2. **Rows** (`rows`, `wholeRows`): our hero, their hero (seen, or remembered within 1600 units: the fog row), lane
   creeps (enemy ones only when seen), the four mid towers, the two river rune spots; per row its kind, side, place
   in the lane frame (or world axes, by the layout meta), health, attack stats, facing, activity, incoming attack
   projectiles, vitals, level.
3. **Tokens** (`tokens`): up to 16 unit slots of NF columns plus NG globals (90 for the 49-column layout, 78 for
   the 47-column one: time, ground ring, standing order, mana, rune spot records, ...). The 49-column layout also fills columns 34 / 35 (hits to kill a creep, our hit's landing time);
   the 47-column layout has none, and its later columns sit 2 lower (table in the README, section 6).
4. **Inventory, abilities, modifiers** (`invFeatures`, `abilFeatures`): the item slots, our 6 ability slots (their
   hero's when seen), up to 8 modifiers per unit by the model's modifier subset, the static KV rows of heroes, units
   and abilities at the KV set's values. Their hero's modifiers are kept from its last seen row while it is fogged.
5. **Forward** (`botnet.step`): type, cell, target, act gate, cast slot and cast heads.
6. **Draws**: the act gate (keep the previous order or act), the action type, the move cell, the target, the cast
   slot and its unit or cell; masks: legal targets, castable slots, the shipped types. All draws come from
   `rng.lua`'s streams seeded by the lobby seed and team; the game's own random stream is never touched.
7. **commit_swing**: an attack swing in progress keeps its target.
8. **Item head** (`itemStep`): may replace the order with an item use (tango on a tree, salve, ...).
9. **Order**: `Action_MoveToLocation`, `Action_AttackUnit`, `Action_ClearActions`, `Action_UseAbility*`.

## 3. Options

`LUABOT_CFG` keys read by luabot.lua (bot_generic.lua sets the shipped values):

| key | shipped | meaning |
|---|---|---|
| `luabot_stem` | first of `STEMS` | the model files' stem |
| `drill_pull_at`, `drill_pull_attack` | 0.01, 1 | the first acting time; both > 0 to play |
| `bot_net_temp` | lobby (0.7) | the temperature of the sampled heads (type, cast slot) |
| `bot_net_seed`, `bot_net_case` | lobby, 0 | the draw streams' seed |
| `bot_net_argmax` | 1 | heads greedy unless their `*_sample` option is on |
| `bot_net_gate_sample`, `bot_net_type_sample`, `bot_net_cell_sample` | 1, 1 (l4h: 0), 1 | sample the act gate / type / cell |
| `bot_net_cell_temp` | 1 | the cell's temperature when sampled |
| `bot_net_legal` | 1 | own creeps targetable only as creeps (no own hero / tower) |
| `bot_net_towers` | 1 | tower rows |
| `bot_net_commit_swing` | 1 | 1: keep the target during the attack point; 2: until the attack is released |
| `bot_net_items` | on | the item head |
| `bot_net_cast` | 1 | the cast action |
| `bot_net_types` | all | the allowed action types, e.g. "0125" |
| `bot_net_prior`, `bot_net_attack_bias`, `bot_net_change_bias` | 0 | logit adjustments |
| `bot_net_tattn` | sliding | the core's cache: sliding or staggered |
| `luabot_int8` | lobby | the int8 forward (`luabot_q8wide`, `luabot_q8wm`, `luabot_q8skip` tune it) |
| `luabot_rune_move` | 1 | rune pickups as moves (section 1) |

## 4. Model files

A weight file (`bn2lua.py` reads all four encodings) has the header `MAGIC VERSION W NF NG MAXU NTYPE NCELL` and
then one tensor per line (text) or per block (binary). Required: version 3 (the temporal attention core), 16 units,
6 types, 64 cells, NF 49 with NG 90 and the layout meta tensor `layout` = `[4, world, history, no_time, glob_add,
band(, bounty period)]`, or NF 47 with NG 78 and `layout` = `[5, world, history, band, bounty period]`; with `remb` (the rune-spot target embeddings) and `abmax.*` present and `gadd`
present exactly when `glob_add` is 1. `history` must be 0.

Beside it, `<stem>_inputs.txt` (header `inputs 1`) lists the abilities with their behaviour bits, the KV rows of
abilities per level, heroes and unit types, and the kept modifiers with their kinds; `<stem>_items.txt` (header
`bot_net_items 1 ...`) holds the item head. `build_model.py` turns both into `<stem>_tab.lua` together with the
ground grid.

`<stem>_net.lua` is `return {W =, version =, NF =, NG =, layout = {...}, t = {[name] = {...}}}` with the parameters
rounded to float32 and the core's offset tables cut to the band. LuaJIT limits the constants per function, so each
tensor is its own function, in chunks of 32768 values.

## 5. The forward

`botnet.lua` computes in doubles, with the weights as float32 values. The forward follows dota-bc-bot's
`dotabc.model.forward`:

- **Tokens**: `tok1` / `tok2` on the unit columns, `glob` on the globals, the inventory through `inv1` / `inv2` into
  the global token, abilities (`ab1` / `ab2` + `abemb`) max-pooled per hero through `abmax.o` / `abmax.t` into the
  hero tokens, modifiers (`mod.*`) into their unit's token, KV rows (`hkv`, `ukv`).
- **Mixer**: `layerN` blocks (gated, with a latent-query pool), then the pool of the global and unit tokens (`pool`).
- **Temporal core**: `tattnN` blocks over the last `band` steps in a ring of `band` keys (`sliding`: every step sees
  the full window). Rotary core: RMSNorm, the query and the new key rotated by the step's position (GPT-NeoX halves,
  frequencies `trope^(-2i/D)` in float32), no biases. Offset-bias core: LayerNorm, biases, `rel[head][offset]` added
  to the scores.
- **Heads**: `type`, `cell`, the target (`q` . `k` over unit tokens and `remb`), `chg` (the act gate), the cast slot
  (`qs` / `ks`), cast unit and cell (`qu` / `ku`, `cs`, `ccell`), the item head (in luabot.lua, from `<stem>_tab.lua`).

The int8 forward (`lin8`) quantizes each matrix per output column and the input per step; `luabot/bench/q8_unit.lua`
checks it against an exact integer reference.

## 6. Removing the 49-column path

Once a 47-column model replaces `l4h` as the shipped model:

| file | what goes |
|---|---|
| `lua_net/bn2lua.py` | `49` in `LAYOUTS` |
| `luabot/rt/botnet.lua` | `[49]` in `LAYOUTS`; the offset-bias core: `rel` (load, size check, the score term), the LayerNorm branch of `norm` in `tattn_step` and the core biases (the rotary core requires them to be zero, so they can be dropped from the file format check too); `ln` if nothing else uses it |
| `luabot/rt/luabot.lua` | `LH_COLS` and the `if k > 0 and LH_COLS` block (hits to kill, landing time) in `tokens`; `X_HLVL` etc. become constants 34 .. 41 |
| `addon/.../bots/bot_generic.lua` | `STEM_OPTS.l4h`, the default stem |
| `luabot/test/fixtures/nf49`, `test_botnet.py` | the 49-column fixture |
| README sections 3, 6, 7 | the shipped model, the layout table, the timing row |
