# Third-party software and trademarks

Nothing third-party is vendored in this repository except as noted below. The dependencies are installed separately,
under their own licences.

## Python (tools and tests)

| package | licence | used for |
|---|---|---|
| [numpy](https://numpy.org) | BSD 3-Clause | the converters and parity checks |
| [lupa](https://github.com/scoder/lupa) | MIT; bundles [LuaJIT](https://luajit.org) 2.1 (MIT) | running the Lua code with the JIT off, as the game's VM does |
| [dota-bc-bot](https://github.com/lasthitlab/dota-bc-bot) (dotabc) | MIT | optional: the JAX reference forward of `lua_net/parity_dotabc.py gen` |

## The addon

| what | licence | how |
|---|---|---|
| [TypeScript](https://www.typescriptlang.org) | Apache 2.0 | dev dependency (`addon/package.json`), compiles `addon/src/panorama` |
| [@moddota/panorama-types](https://github.com/ModDota/TypeScriptDeclarations) | MIT | dev dependency, Panorama API types |
| `addon/game/scripts/vscripts/dev_debug.lua` | MIT | modelled on `mcp_debug.lua` of [ex3lite/Dota2_Workshop_MCP](https://github.com/ex3lite/Dota2_Workshop_MCP) (named in the file) |

The bot's random streams (`luabot/rt/rng.lua`) reimplement the algorithms of the C++ standard library's
`std::mt19937`, `std::mt19937_64`, `std::seed_seq`, `std::generate_canonical` and libc++'s
`std::discrete_distribution`; no code is copied. `luabot/test/rng_ref.txt` is the output of those library classes.

## Game

The addon runs inside Dota 2 and uses its scripting API. No game files, art or text are included; the ground-height
grid a model build needs is supplied by the user (README, section 3).

## Trademarks

Dota and Dota 2 are trademarks and/or registered trademarks of Valve Corporation. This project is not affiliated with,
endorsed by or sponsored by Valve Corporation. All other trademarks belong to their respective holders.
