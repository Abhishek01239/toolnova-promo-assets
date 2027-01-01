# One Block Shorts Studio
Type a concept, press Generate, get a finished 1080×1920 Short with gameplay, voice, captions and sound.

This is a **Minecraft-inspired** engine, not Minecraft. Textures, player and sounds are original and made by code. Not affiliated with Mojang or Microsoft.

## Start
```bash
bash scripts/setup.sh    # once, on Ubuntu/Debian or Windows with WSL
bash scripts/start.sh    # then open http://127.0.0.1:8000
```
Without the dashboard: `python3 backend/pipeline.py "One Block but everything explodes in 5 seconds"` (add `--draft` for a fast preview).

No GPU is needed. A full Short takes about 5 minutes on 2 CPU cores.

## Two ways to make a Short
**1. Written story (best, used by the daily task).** 8 to 16 beats, each with a spoken line and one action, in any order.
```bash
python3 backend/story/schema.py                      # list the actions and blocks
python3 backend/story/schema.py stories/my.json      # check a story before rendering
python3 backend/pipeline.py "my title" --story stories/my.json
```
The first beat must be a danger (lightning, tnt, fire, collapse, lava, iron_rain); the engine shows it already happening on frame 0. `escape` is a run over a crumbling plank bridge to a second island (see `stories/four_planks.json`). The checker refuses weak openings, banned words, reused titles and stories with the same order of events as the last 30. See `stories/` for examples.

**2. Dashboard.** Type a concept. It uses one ready-made plot, "escape the island", with fire, a collapsing island or TNT.

## How a Short is made
Each step reads and writes `output/<id>/job.json`. The steps are ordinary code, not AI models, so there are no API costs.

| Step | File |
|---|---|
| Creative director, scriptwriter | `backend/agents/writers.py` |
| Voice (your file → ElevenLabs key → free local) and word timing | `backend/audio/voice.py` |
| Islands, trees, hut, plants (FastNoiseLite) | `backend/world_generation/islands.py` |
| Timed gameplay events | `backend/gameplay/` |
| Player animation and blending | `backend/character/actor.py` |
| Shots and blocked-view repair | `backend/camera/director.py` |
| Shaders, shadows, textures, fire | `backend/graphics/blocks.py` |
| HUD, countdown, captions | `backend/subtitles/interface.py` |
| Sound | `backend/audio/sound.py` |
| Timeline, final MP4 | `backend/video_editor/timeline.py` |
| Quality checks | `backend/quality_control/checks.py` |

Tests: `python3 -m pytest tests`

## Not included
- Godot: the existing Python/OpenGL engine is used, because it renders without a GPU.
- Real Minecraft Java footage: needs your own licensed game.
- The ElevenLabs API route is written but has not been tested with a real key.

Font: Monocraft (SIL Open Font License, `backend/assets/`). Voice: Kokoro (Apache-2.0).


**Rules for new Shorts** (`python3 backend/story/schema.py story.json` enforces them): the danger never pauses in the first three beats, beat 2 or 3 costs the player something visible, at most two kinds of danger. Rhythm model: `stories/one_threat.json`.

## Silent first-person films (no voice)
One unbroken take through the player's eyes, two hands, one title line, music and sound made for the picture, 60 fps.
`python3 backend/silent/film.py --actions` lists the beats, `--check story.json` checks a story, `story.json out.png --stills 0,1.5,3` shows pictures, `story.json out.mp4` renders (finished pieces are kept, so a stopped render continues).
Rule from the channel owner: as in the real game, nothing may ever stick into anything else. `python3 backend/silent/overlap.py story.json` finds overlaps between creature, hands, held and thrown things, blocks and house; the render refuses to start while there is one.
Example: `stories/silent/munch_moon.json`. Code: `backend/silent/film.py` (story, camera, hands, world), `backend/silent/sound.py` (sounds and music), Munch: `backend/footage/actors.py`.
In voice stories Munch is available as the actions monster, chomp, roar, feed, monster_falls (`stories/munch.json`).

Roblox-style silent films: `stories/silent/trophy.json` (`"film":"obby"`), code `backend/silent/obby.py`, plastic avatars and trees `backend/plastic/`. Third person, one take, own characters, no game assets or logos.

**New silent films: read `SILENT_GUIDE.md`.** Setup for silent films only: `NO_DASHBOARD=1 NO_VOICE=1 bash scripts/setup.sh`.
