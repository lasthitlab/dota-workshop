# dota-workshop

The Steam Workshop custom game `lasthit_mid`: a Dota 2 mid-lane 1v1 against (or between) a neural-net bot. The bot
is a policy network trained by [dota-bc-bot](https://github.com/lasthitlab/dota-bc-bot), run in plain Lua inside the
game's own bot VM: no server, no native code, nothing outside the addon.

This repository holds the addon (server scripts, Panorama UI), the bot runtime (observation, forward, sampling,
orders), the converter from dota-bc-bot's weight files to the Lua files the bot loads, and the tests that pin the Lua
forward to dota-bc-bot's JAX forward.

Contents

1. [Layout](#1-layout)
2. [Setup](#2-setup)
3. [Building a model](#3-building-a-model)
4. [Building and installing the addon](#4-building-and-installing-the-addon)
5. [Tests](#5-tests)
6. [Model layouts](#6-model-layouts)
7. [Speed](#7-speed)
8. [License](#8-license)

## 1. Layout

```
addon/                    the custom game (Workshop addon folder lasthit_mid)
  game/scripts/vscripts/  server Lua: addon_game_mode.lua (rules, end conditions), lobby.lua (setup state machine),
                          bot_runtime.lua (creates the bots, settings channel, rune pickups, skill/item builds),
                          botstat.lua (step times for the HUD), dev_debug.lua (dev console SDK, off by default)
    bots/                 bot VM Lua: bot_generic.lua (reads the lobby's settings, loads the luabot)
  content/panorama/       Panorama layouts, styles and scripts (scripts/*.js compiled from src/panorama/*.ts)
  src/                    TypeScript sources of the Panorama scripts
  test/                   lobby_test.lua, run_lua_checks.py, check_ui.py
luabot/
  rt/                     the bot runtime, copied into the addon as scripts/vscripts/worker_runtime/:
                          luabot.lua (one think: observation, forward, heads, masks, items, orders),
                          botnet.lua (the network's forward), rng.lua (libc++-exact random streams)
  test/                   golden fixtures, mock bot API, smoke and RNG tests
  bench/                  q8_unit.lua (int8 matmul error)
lua_net/                  bn2lua.py (weights -> Lua), build_model.py (weights + side tables -> the bot's two files),
                          run_lua.py (LuaJIT 2.1 with the JIT off), parity tools, timing
integ/                    assemble.sh (addon + runtime + models -> game folder), install.sh, check_run.py,
                          trace_diff.py
dev/                      con.py (a running client's console over VConsole2)
docs/                     runtime.md (the bot's step, the settings channel, model files in detail)
```

## 2. Setup

Python 3.10+ with numpy and [lupa](https://github.com/scoder/lupa) (its bundled LuaJIT 2.1 runs every Lua script
here, with the JIT off as in the game):

```bash
uv venv -p 3.12 && uv pip install numpy lupa       # or: python -m venv .venv && .venv/bin/pip install numpy lupa
```

Generating a new parity reference against JAX (section 5) also needs dota-bc-bot installed (its own environment).
The addon's TypeScript build needs Node and `npm install` in `addon/`; the compiled `.js` files are committed, so
this is only needed after editing `addon/src/`.

## 3. Building a model

The bot loads a model as two Lua chunks (the bot VM can load Lua and nothing else):

- `<stem>_net.lua`: the network, from the weight file;
- `<stem>_tab.lua`: the side tables: abilities, modifiers and KV rows (from `<model>_inputs.txt`), the item head
  (`<model>_items.txt`) and the map's ground-height grid.

```bash
python lua_net/build_model.py PATH/model.txt --map PATH/dota-parse/maps/ID --stem mymodel   # -> luabot/rt/mymodel_*.lua
```

- `model.txt` is dota-bc-bot's export (`scripts/train.py --out model.txt` writes `model.txt`, `model_inputs.txt` and
  `model_items.txt` side by side). The binary encodings (`bot_netf`, `bot_neth`) are read as well.
- `model_game.json` beside it holds the game values of the model's KV set (tower stats, the backdoor rule, the
  clock, the KV attack values of heroes and creeps); dota-bc-bot's export writes it, `python -m dotabc.export game
  BUILD OUT.json` writes it for an older model (`--game` names another file).
- `--map` is the map the training data was built on, one of [dota-parse](https://github.com/lasthitlab/dota-parse)'s
  `maps/<id>/`: its ground-height grid (`ground.json.gz`, `{"origin", "step", "cells", "rows"}`, see its
  `docs/inputs.md`) and the power rune spawners in its fog file. `--ground GROUND.json` replaces the grid (a model
  trained on another one). Map data is game-derived and not part of this repository.
- The generated files are gitignored. Weights never go into git.

**The shipped model** (`l4h`, the Workshop default) is not in this repository. Its three files (`l4h_u50.txt`,
`l4h_u50_inputs.txt`, `l4h_u50_items.txt`) are a release asset of this repository; build it with `--stem l4h`,
`--game` a `python -m dotabc.export game 6997` file and `--ground` its training grid (origin -4096, step 64, 129
cells). It uses the 49-column layout (section 6).

## 4. Building and installing the addon

```bash
STEMS="l4h mymodel" integ/assemble.sh OUT_DIR       # addon/game + luabot/rt + the models -> OUT_DIR
STEMS="l4h" integ/install.sh "PATH/dota 2 beta"     # into a Dota 2 install with the Workshop Tools
```

`STEMS` lists the models the lobby offers, the first being the default; each needs its two built files in
`luabot/rt/`. `install.sh` copies `addon/content` to `content/dota_addons/lasthit_mid` and the assembled game folder
to `game/dota_addons/lasthit_mid`. Open the addon once in the Workshop Tools so they compile the Panorama files, then
play from the Dota 2 console with `dota_launch_custom_game lasthit_mid dota`. The Workshop upload is done from the
Workshop Tools as usual.

Dev flags (`addon_game_mode.lua` DevAutoStart): `-lhl_dev bvb|hvb` starts without the setup screen; with
`-lhl_dev_log 1` the bots print a decision trace (`LHL_ACT` / `LHL_HB` lines) that `integ/check_run.py` checks and
`integ/trace_diff.py` compares between two runs. `-lhl_dev_sdk 1` loads the console SDK that `dev/con.py` drives.

## 5. Tests

All run without the game:

```bash
python luabot/test/test_botnet.py        # the forward on the two golden fixtures (both layouts) + load refusals
python luabot/test/rng_test.py           # rng.lua against libc++'s streams (5010 draws)
python addon/test/run_lua_checks.py      # every addon .lua compiles; lobby_test.lua
python -I addon/test/check_ui.py         # Panorama XML, file references, localization keys
python luabot/test/smoke.py l4h          # the whole runtime on a built model, 60 s in a mock bot API
```

**Parity against dota-bc-bot** (the 45-column forward). With dota-bc-bot's Python, write a reference: 330 random but
valid frames (the core's 256-step ring wraps) and the JAX forward's heads and core state, with the core's bf16
matmuls run in float32:

```bash
python lua_net/parity_dotabc.py gen PATH/model.txt OUT     # dota-bc-bot's environment
python lua_net/parity_dotabc.py check OUT                  # this repository's environment
```

`check` runs botnet.lua in LuaJIT with the JIT off and prints max |JAX - Lua| per head and for the core state;
masked entries must agree exactly; it fails above 1e-3. On a 4-update W64 model trained on dota-bc-bot's test
fixture, every head agrees to below 2.0e-7 and the core state to 1.1e-6 (|core| up to 2.6): float32 against double.

`luabot/test/fixtures/` holds two small models (width 16) with 16 frames each and a reference forward's float32
outputs: `nf49` (offset-bias LayerNorm core) and `nf45` (rotary RMSNorm core). `test_botnet.py` checks botnet.lua
against them at 1e-5 (the observed differences are below 2.5e-6).

## 6. Model layouts

botnet.lua and luabot.lua run two unit-token layouts, chosen by the weight file's own header (`NF`):

| | 49-column | 45-column |
|---|---|---|
| columns 23 / 24 | our-hero flag / 0 | facing |
| base damage .. armor | 28 - 33 | 26 - 31 |
| columns 34 / 35 | hits to kill / our hit's landing time (derived) | the fog row (remembered, since seen) |
| hero level, backdoor protection | 36, 37 | 32, 33 |
| fog row, world place, vitals | 38, 40, 43 | 34, 36, 39 |
| temporal core | offset-bias (LayerNorm, biases, a learnt bias per head and offset) | rotary (RoPE, RMSNorm, no biases) |
| models | the shipped `l4h` | dota-bc-bot's exports |

The 49-column layout has 90 globals, the 45-column one 78 (dota-bc-bot's `G_*` indices; no constant 1, window clock, seen
bit or raze columns). Everything else (16 unit slots, 2 rune-spot targets, the core's context as training's crops,
the ability / modifier / item inputs, the heads) is shared. Anything else is refused at load: another `NF`, `NG`,
file version, layout meta, an unknown tensor name, a 45-column file without its `crop` / `tower_t2` meta or with core
biases or offset tables (the format before the core's explicit metadata: export it again), or a core that is not
the layout's.

**The 49-column path is temporary.** It exists only to keep `l4h` playable. Once a dota-bc-bot model replaces `l4h`
as the shipped model, remove it: the `49` entries in `LAYOUTS` (bn2lua.py, botnet.lua), `LH_COLS` and the hits-to-kill
/ landing-time block and the 23 / 24 columns in luabot.lua (the column indices become constants), the offset-bias core in botnet.lua
(`rel`, LayerNorm in the core, the core biases), `luabot/test/fixtures/nf49`, `STEM_OPTS.l4h` in bot_generic.lua and
this section's table. docs/runtime.md lists the code by function.

## 7. Speed

LuaJIT 2.1 with the JIT off (lupa), one desktop core, W64, per 0.1 s step once the core's window is full:

| model | ms / step | of which: embed, mixer, core, heads |
|---|---|---|
| 45-column (rotary core, dota-bc-bot W64) | 13.4 - 14.2 | 1.6, 5.4, 4.9 - 5.3, 1.6 |
| 49-column (offset-bias core, `l4h`) | 13.4 - 13.9 | 1.3, 5.5, 5.1 - 5.3, 1.6 |

`python lua_net/time_step.py DIR [--int8]` measures a parity directory. The game's VM is a different build of the
same interpreter, so absolute times there differ; the int8 forward (`luabot_int8`, the lobby's "fast" precision)
cuts the matrix work.

## 8. License

The code is MIT licensed ([LICENSE](LICENSE)). [THIRD_PARTY.md](THIRD_PARTY.md) lists the dependencies and the
trademark notice. Dota and Dota 2 are trademarks of Valve Corporation; this project is not affiliated with Valve.
