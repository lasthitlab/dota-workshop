#!/usr/bin/env python3
"""check_ui.py: static checks of the Panorama side (no game needed). Run: python3 -I test/check_ui.py (from anywhere).
- every content/panorama/**/*.xml is well-formed;
- every file://{resources}/... reference (manifest layoutfiles, <include src>) exists under content/panorama
  (scripts/custom_game/*.js are tsc output: run `npm run build` first);
- every #lhl_* token in the XML and every lhl_* token in src/panorama/*.ts (incl. the dynamic
  lhl_team_* / lhl_precision_* / lhl_model_* families) is in both panorama/localization/addon_{english,schinese}.txt,
  and the two files have the same keys.
"""
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ADDON = pathlib.Path(__file__).resolve().parent.parent
PANO = ADDON / "content" / "panorama"
LOC = ADDON / "game" / "panorama" / "localization"
errors = []


def tokens_of(path):
    text = path.read_text(encoding="utf-8-sig")
    return set(re.findall(r'^\s*"(\w+)"\s+"', text, re.M)) - {"addon"}


xml_files = sorted(PANO.rglob("*.xml"))
refs = []
for f in xml_files:
    try:
        root = ET.parse(f).getroot()
    except ET.ParseError as e:
        errors.append(f"{f.relative_to(ADDON)}: not well-formed: {e}")
        continue
    print(f"xml ok      {f.relative_to(ADDON)}")
    for el in root.iter():
        for attr in ("layoutfile", "src"):
            v = el.get(attr)
            if v and v.startswith("file://{resources}/"):
                refs.append((f, v))

for f, v in refs:
    target = PANO / v[len("file://{resources}/"):]
    if target.is_file():
        print(f"ref ok      {f.name} -> {target.relative_to(ADDON)}")
    else:
        errors.append(f"{f.relative_to(ADDON)}: missing {v} (expected {target.relative_to(ADDON)})")

used = set()
for f in xml_files:
    used |= set(re.findall(r'"#(lhl_\w+)"', f.read_text(encoding="utf-8")))
for f in sorted((ADDON / "src" / "panorama").glob("*.ts")):
    src = f.read_text(encoding="utf-8")
    used |= {t for t in re.findall(r'"(lhl_\w+)"', src) if not t.endswith("_")}
    for prefix in re.findall(r'"(lhl_\w+_)"\s*\+', src):
        family = {"lhl_team_": ["radiant", "dire"], "lhl_precision_": ["fast", "exact"],
                  "lhl_model_": ["l4h"]}.get(prefix)
        if family is None:
            errors.append(f"{f.name}: dynamic token family {prefix}* has no known members in check_ui.py")
        else:
            used |= {prefix + m for m in family}

langs = {lang: tokens_of(LOC / f"addon_{lang}.txt") for lang in ("english", "schinese")}
for lang, toks in langs.items():
    missing = sorted(used - toks)
    if missing:
        errors.append(f"addon_{lang}.txt missing tokens: {missing}")
    unused = sorted(toks - used)
    if unused:
        print(f"note        addon_{lang}.txt tokens not referenced: {unused}")
if langs["english"] != langs["schinese"]:
    errors.append(f"english/schinese key sets differ: {sorted(langs['english'] ^ langs['schinese'])}")
print(f"tokens      {len(used)} referenced, english {len(langs['english'])}, schinese {len(langs['schinese'])}")

for e in errors:
    print("FAIL " + e)
print("check_ui: " + ("OK" if not errors else f"{len(errors)} error(s)"))
sys.exit(1 if errors else 0)
