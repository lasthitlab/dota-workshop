#!/usr/bin/env bash
# install.sh DOTA_DIR [NAME]: the addon into a Dota 2 install with the Workshop Tools DLC, as the tools expect it:
#   DOTA_DIR/content/dota_addons/NAME  <- addon/content (Panorama sources; the tools compile them into game/)
#   DOTA_DIR/game/dota_addons/NAME     <- integ/assemble.sh's game folder (scripts incl. the bot, resource, addoninfo)
# DOTA_DIR is the folder that holds game/ and content/ (e.g. .../steamapps/common/dota 2 beta). NAME defaults to
# lasthit_mid (ADDON_NAME in addon_game_mode.lua). Then open the addon in the Workshop Tools once to compile the
# Panorama files, and play: Dota 2 console -> dota_launch_custom_game NAME dota. STEMS as for assemble.sh.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DOTA=${1:?usage: install.sh DOTA_DIR [NAME]}; NAME=${2:-lasthit_mid}
[ -d "$DOTA/game/dota" ] || { echo "install.sh: $DOTA/game/dota not found (not a Dota 2 install folder)" >&2; exit 1; }
G="$DOTA/game/dota_addons/$NAME"; C="$DOTA/content/dota_addons/$NAME"
mkdir -p "$G" "$C"
"$ROOT/integ/assemble.sh" "$G"  # (keeps $G/panorama: the tools' compiled Panorama lives there)
rsync -a --delete "$ROOT/addon/content/" "$C/"
mkdir -p "$G/panorama"
rsync -a "$ROOT/addon/game/panorama/" "$G/panorama/"
echo "installed $NAME: $G, $C"
