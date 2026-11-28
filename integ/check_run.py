"""check_run.py MODE CONSOLE_LOG: assertions on one lasthit_mid game's console log (Dota 2 with -condebug writes
game/dota/console.log). MODE bvb | hvb (hvb: one bot, on the side opposite the human). Prints PASS/FAIL per check and
a summary; exit 1 on any FAIL.

Checks: the lobby locked line (mode, seed); one "bot spawned" line per bot with the team/hero/pid; each bot VM received
the settings and loaded the luabot with the lobby's temperature / int8 / seed (+ slot); the bot issued orders (LHL_ACT
lines, needs -lhl_dev_log 1); the game-over line; botstat rows with steps > 0.

A scripted run: launch the client with e.g. -condebug -lhl_dev bvb -lhl_dev_log 1 -lhl_dev_quit 1
+dota_launch_custom_game lasthit_mid dota (addon_game_mode.lua DevAutoStart lists the dev flags)."""
import re
import sys


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("bvb", "hvb"):
        sys.exit(__doc__)
    mode, path = sys.argv[1], sys.argv[2]
    text = open(path, encoding="utf-8", errors="replace").read()
    print("log", path)
    fails = 0

    def check(ok: bool, what: str, detail: str = "") -> None:
        nonlocal fails
        fails += not ok
        print(("PASS " if ok else "FAIL ") + what + (f": {detail}" if detail else ""))

    lock = re.search(r"\[lhl\] lobby locked: mode=(\w+) human=(\w+)/(\S+) bot1=(\S+) bot2=(\S+) temp=([\d.]+) "
                     r"precision=(\w+) (?:model=\S+ )?seed=(\d+)", text)
    check(lock is not None, "lobby locked", lock.group(0) if lock else "")
    if lock is None:
        return 1
    lmode, human_team, _, bot1, bot2, temp, precision, seed = lock.groups()
    check(lmode == mode, "lobby mode", lmode)
    seed = int(seed)
    if mode == "bvb":
        want = [(1, 2, bot1), (2, 3, bot2)]
    else:
        want = [(1, 3 if human_team == "radiant" else 2, bot1)]
    spawned = {int(m.group(2)): m for m in re.finditer(
        r"\[lhl\] bot spawned: pid=(-?\d+) slot=(\d+) team=(\d+) hero=(\S+) at \(([-\d]+),([-\d]+)\) channel cfg=(\d+) "
        r"seed=(\d+)", text)}
    pids = {}
    for slot, team, hero in want:
        m = spawned.get(slot)
        ok = m is not None and int(m.group(3)) == team and m.group(4) == hero and int(m.group(8)) == seed + slot - 1
        check(ok, f"bot {slot} spawned team {team} {hero} seed {seed + slot - 1}", m.group(0) if m else "missing")
        if m:
            pids[slot] = int(m.group(1))
        loaded = re.search(rf"\[lhl-bot\] team {team}: luabot loaded in [\d.]+ s: hero=(\S+) slot=(\d+) temp=([\d.]+) "
                           rf"int8=(\d) seed=(\d+)", text)
        ok = loaded is not None and loaded.group(1) == hero and int(loaded.group(2)) == slot and \
            abs(float(loaded.group(3)) - float(temp)) < 1e-6 and int(loaded.group(4)) == (precision == "fast") and \
            int(loaded.group(5)) == seed + slot - 1
        check(ok, f"bot VM team {team} got the lobby settings", loaded.group(0) if loaded else "missing")
        acts = len(re.findall(rf"^(?:.*\[VScript\] )?LHL_ACT\t{team}\t", text, re.M))
        check(acts > 0, f"bot team {team} issued orders", f"{acts} LHL_ACT lines")
    errors = re.findall(r"^.*(?:think error|load failed|BotRuntime.SpawnBots error|AddBotPlayerWithEntityScript failed"
                        r"|cannot write team).*$", text, re.M)
    check(not errors, "no runtime errors", "; ".join(errors[:3]))
    over = re.search(r"\[lhl\] game over: .*", text)
    check(over is not None, "game over", over.group(0) if over else "missing (timeout?)")
    for slot, pid in pids.items():
        row = re.search(rf"\[lhl\] botstat pid={pid} .*steps=(\d+) mean=([\d.]+).*", text)
        check(row is not None and int(row.group(1)) > 0, f"botstat pid {pid}", row.group(0) if row else "missing")
    print(f"{'OK' if fails == 0 else 'FAILED'}: {fails} failed check(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
