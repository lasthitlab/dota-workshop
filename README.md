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
6. [Model layout](#6-model-layout)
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
python lua_net/build_model.py PATH/model.txt --map PATH/dota-tables/dotatables/maps/ID --stem mymodel   # -> luabot/rt/mymodel_*.lua
```

- `model.txt` is dota-bc-bot's export (`scripts/train.py --out model.txt` writes `model.txt`, `model_inputs.txt` and
  `model_items.txt` side by side). The binary encodings (`bot_netf`, `bot_neth`) are read as well.
- `model_game.json` beside it holds the game values of the model's KV set (tower stats, the backdoor rule, the
  clock, the KV attack values of heroes and creeps); dota-bc-bot's export writes it, `python -m dotabc.export game
  BUILD OUT.json` writes it for an older model (`--game` names another file).
- `--map` is the map the training data was built on, one of [dota-tables](https://github.com/lasthitlab/dota-tables)'s
  `dotatables/maps/<id>/`: its ground-height grid (`ground.json.gz`, `{"origin", "step", "cells", "rows"}`) and the
  power rune spawners in its fog file. `--ground GROUND.json` replaces the grid (a model trained on another one). Map
  data is game-derived and not part of this repository.
- The generated files are gitignored. Weights never go into git.

**The shipped model** (`w64`, the Workshop default) is the W64 policy of the technical report: dota-bc-bot's fast10
entity encoder (2 hops, 4 latents) and a 6-block ReLU core, 511,855 parameters, trained for 80k updates (70k WSD + 10k
cooldown, batch 64) on the first 129 [MidDuel](https://huggingface.co/datasets/lasthitlab/MidDuel) packs; test NLL
3.5892. Its weight files are not in git but attached to each
[release](https://github.com/lasthitlab/dota-workshop/releases) of this repository:

- `w64-model.zip`: dota-bc-bot's export (`model.txt`, `model_inputs.txt`, `model_items.txt`, `model_game.json`); build
  it with `--stem w64` and `--map` dota-tables's `dotatables/maps/7fc24ff13fcbe684` (the 7.42 / 7.42a map);
- `w64-lua.zip`: the two files that build writes (`w64_net.lua`, `w64_tab.lua`), ready for `luabot/rt/`.

## 4. Building and installing the addon

```bash
STEMS="w64 mymodel" integ/assemble.sh OUT_DIR       # addon/game + luabot/rt + the models -> OUT_DIR
STEMS="w64" integ/install.sh "PATH/dota 2 beta"     # into a Dota 2 install with the Workshop Tools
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
python luabot/test/test_botnet.py        # the forward on the golden fixture + load refusals
python luabot/test/rng_test.py           # rng.lua against libc++'s streams (5010 draws)
python addon/test/run_lua_checks.py      # every addon .lua compiles; lobby_test.lua
python -I addon/test/check_ui.py         # Panorama XML, file references, localization keys
python luabot/test/smoke.py w64          # the whole runtime on a built model, 60 s in a mock bot API
```

**Parity against dota-bc-bot** (the 45-column forward). With dota-bc-bot's Python, write a reference: 330 random but
valid frames (the core's 256-step ring wraps) and the JAX forward's heads and core state, with the core's bf16
matmuls run in float32:

```bash
(cd dota-bc-bot && uv run python ../dota-workshop/lua_net/parity_dotabc.py gen PATH/model.txt OUT)
python lua_net/parity_dotabc.py check OUT                  # this repository's environment
```

`check` runs botnet.lua in LuaJIT with the JIT off and prints max |JAX - Lua| per head and for the core state;
masked entries must agree exactly; it fails above 1e-3. On the released W64, every head agrees to below 1.2e-5 and
the core state to 1.4e-5 (|core| up to 16.5) over 330 frames: float32 against double.

`luabot/test/fixtures/nf45` holds a small random fast10 model (width 16, 2 hops of 4 latents, a rotary RMSNorm core
of 2 blocks, band 6) with 16 frames and dota-bc-bot's JAX outputs for them (`parity_dotabc.py gen`). `test_botnet.py`
checks botnet.lua against it at 1e-5 (the observed differences are below 6.2e-6).

## 6. Model layout

botnet.lua and luabot.lua run dota-bc-bot's layout, read from the weight file's own header: 16 unit slots of 45
columns, 78 globals (dota-bc-bot's `G_*` indices), 2 rune-spot targets, the ability / modifier / item inputs and a
rotary core (RoPE, RMSNorm, no biases) whose context follows training's crops. Anything else is refused at load:
another `NF` or `NG`, file version, layout meta, an unknown tensor name, a file without its `crop` / `tower_t2` meta,
or one with core biases or offset tables (the format before the core's explicit metadata: export it again).

The entity encoder is dota-bc-bot's fast10 (the `fast10` meta: hops and latents, tensors `fast10.hop*`; `mod_bag` sets
its modifier bag's activation). A file without the `fast10` meta (the earlier token-stack encoder) is refused. The bot sees lane creeps within 3200 of its hero, dota-parse's
`stepdata.VIEW`.

## 7. Speed

LuaJIT 2.1 with the JIT off (lupa), one desktop core, W64, per 0.1 s step once the core's window is full:

| model | weights | ms / step | of which: embed, encoder, core, heads |
|---|---|---|---|
| shipped `w64` (fast10) | exact (double) | 10.2 - 10.4 | 0.76, 3.89, 4.25, 1.41 |
| shipped `w64` (fast10) | +-511 levels | 7.7 - 7.9 | 0.76, 2.34, 3.81, 0.90 |

`python lua_net/time_step.py DIR [--int8]` measures a parity directory. The game's VM is a different build of the
same interpreter, so absolute times there differ; the quantized forward (`luabot_int8`, the lobby's "fast" precision:
weights on +-511 levels per output column) cuts the matrix work.

## 8. License

The code is MIT licensed ([LICENSE](LICENSE)). [THIRD_PARTY.md](THIRD_PARTY.md) lists the dependencies and the
trademark notice. Dota and Dota 2 are trademarks of Valve Corporation; this project is not affiliated with Valve.
