#!/usr/bin/env bash
# assemble.sh DEST: the addon's game/ folder as the game loads it = addon/game + the Lua bot runtime (luabot/rt, the
# single source of the bot: copied, never forked) in scripts/vscripts/worker_runtime/ (luabot.lua dofile()s
# "worker_runtime/<module>"). Panorama is not included: the Workshop Tools compile addon/content/panorama.
#
# STEMS (env, default "l4h"): the models the lobby offers, in order, the first the default. Each needs
# luabot/rt/<stem>_net.lua and <stem>_tab.lua (lua_net/build_model.py). worker_runtime/luabot_stem.lua names the first
# and scripts/vscripts/bot_models.lua lists them all, for the lobby (lobby.lua) and the bot (bots/bot_generic.lua).
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${1:?usage: assemble.sh DEST}
STEMS=${STEMS:-l4h}
RT="$ROOT/luabot/rt"
for s in $STEMS; do
  for f in "$RT/${s}_net.lua" "$RT/${s}_tab.lua"; do
    [ -f "$f" ] || { echo "assemble.sh: no $f (build it: python lua_net/build_model.py MODEL.txt --ground GROUND.json --stem $s)" >&2; exit 1; }
  done
done
mkdir -p "$DEST"
rsync -a --delete --exclude panorama/ "$ROOT/addon/game/" "$DEST/"
W="$DEST/scripts/vscripts/worker_runtime"
mkdir -p "$W"
for m in luabot botnet rng; do cp "$RT/$m.lua" "$W/$m.lua"; done
list=""
first=""
for s in $STEMS; do
  cp "$RT/${s}_net.lua" "$RT/${s}_tab.lua" "$W/"
  list="$list\"$s\", "
  [ -n "$first" ] || first=$s
done
printf 'return "%s"\n' "$first" > "$W/luabot_stem.lua"
printf 'return { %s}\n' "$list" > "$DEST/scripts/vscripts/bot_models.lua"
echo "assembled $DEST: models $STEMS"
