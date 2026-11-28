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
| `addon/game/scripts/vscripts/dev_debug.lua` | MIT | adapted from `src/data/debug-sdk/mcp_debug.lua` of [ex3lite/Dota2_Workshop_MCP](https://github.com/ex3lite/Dota2_Workshop_MCP); its JSON encoder and player lookup are taken over nearly verbatim. Notice below. |

The bot's random streams (`luabot/rt/rng.lua`) reimplement the algorithms of the C++ standard library's
`std::mt19937`, `std::mt19937_64`, `std::seed_seq`, `std::generate_canonical` and libc++'s
`std::discrete_distribution`; no code is copied. `luabot/test/rng_ref.txt` is the output of those library classes.

### Notice for dev_debug.lua (ex3lite/Dota2_Workshop_MCP)

```
MIT License

Copyright (c) 2026 ex3lite

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Game

The addon runs inside Dota 2 and uses its scripting API. No game files, art or text are included; the ground-height
grid a model build needs is supplied by the user (README, section 3).

## Trademarks

Dota and Dota 2 are trademarks and/or registered trademarks of Valve Corporation. This project is not affiliated with,
endorsed by or sponsored by Valve Corporation. All other trademarks belong to their respective holders.
