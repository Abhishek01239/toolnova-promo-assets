# How to make a new silent Short (no voice)
The channel makes only Minecraft-style and Roblox-style films like these three. Watch them as code before writing anything:
| Film | Story | Code |
|---|---|---|
| Munch (Minecraft style, first person) | `stories/silent/munch_moon.json` | `backend/silent/film.py` |
| The trophy runs away (Roblox style) | `stories/silent/trophy.json` | `backend/silent/obby.py` |
| Musical tower (Roblox style) | `stories/silent/song_tower.json` | `backend/silent/song.py` |

`stick.py` is not wanted on the channel. Use its `clash` idea if it helps, never its look.

## Rule 0: it must LOOK LIKE THE GAME
The owner refused "One Hop = One Cupcake" (a round penguin chef, cupcakes, conveyor belts): "this one doesn't look like Roblox, the video must either look like Roblox or Minecraft". It was well made and still wrong: it looked like a mobile-game cartoon.
Test: take the title off, show a stranger any frame for one second. He must say "Roblox" or "Minecraft" at once. Check it on the first frame and on 6 others. If one fails, the film is not scheduled.

**Roblox style = all of these**
- The hero is a PLAYER: the blocky plastic human avatar from `backend/plastic` (square arms and legs, cylinder head, printed face, own clothes and hair), at least a quarter of the picture high in most frames. Never an animal, food or a cartoon mascot as hero; those may only be extras.
- The place is a Roblox GAME: studded baseplate or floating parts under a blue sky, simple flat-coloured plastic bricks with sharp edges, and things every player knows: obby jumps, glowing red kill bricks, checkpoints, trusses and ladders, spinning bars, disappearing platforms, conveyors, a tycoon with buttons and droppers, a disaster map, a tower, a lava floor, hide and seek.
- The camera is the game's: behind and a little above the player, moving with him.
- The story is something that happens to a player while playing. No soft round shapes, no toy or food world.

**Minecraft style = all of these**
- Everything is built of one-metre cubes with 16-pixel textures: grass, dirt, stone, wood, ore, sand, water. Creatures are made of boxes with pixel textures.
- First person with the block hand (and hotbar and hearts when it fits), or third person behind a blocky player, or a blocky farm animal.
- The story uses what players do: digging, placing, building, crafting, TNT, water and lava, caves, chests, night, farm animals, traps.

"Totally different every time" means a new story, hero, place, music and ending INSIDE these two looks, never a new look.

## Owner's rules
1. No voice, no spoken or captioned words. Only the title lines on top (1-2 lines, 24 characters each).
2. Nothing may ever stick into anything else, as in the real game. Also check what the program does not know about: a limb in a wall, a foot under the floor, a held thing in a face.
3. Every visible action has its own sound at the exact moment, and the music fits the action (landings and hits on the beat; silence before a joke lands).
4. One unbroken take, 60 fps, 18-32 seconds, understood with the sound off. The last frame leads into the first by something that happens in the story (a door, a fall, a fly past, something that fills the picture), never by fading two pictures into each other: a fade shows two heroes at once. Things that hang or stand in a group keep a clear gap in the picture too, so that nothing even looks stuck together.
5. Own characters and art. No game logos, no Creeper, Steve or other known characters, no noob/bacon avatars, no copied video.
6. Every Short is totally different from all earlier ones: new hero, story, tune and ending every time; new place, colours and kind of story compared with the last six.
7. Music: own, or a tune by a composer who died before 1926, played by our own synths.

## A Minecraft-style film
Same engine, new story. `python3 backend/silent/film.py --actions` lists ready actions (only `munch_moon.json` uses them all: a new film needs NEW actions, not the same ones in another order). Subclass `Film` in a new file `backend/silent/<name>.py`:
- an action is a method `a_<name>(s,t,d,q,i)` (start second, length, its beat from the story, index). It only writes keyframes: `s.reach(hand,t,point)`, `s.grow(t,size)`, `s.spin(t,yaw)`, `s.hopto(t,d,to)`, `s.crumbs(...)`, and sounds `s.S(t,"name",dB)`.
- its length and description go into `DUR` and `ACTIONS` (module `silent.film`).
Munch does not come back: every film has a new hero.

## A Roblox-style film
Subclass `Obby` in `backend/silent/<name>.py` (song.py is the best example, 175 lines) and override what differs: `story` (the man's path with `Mover.go`, sounds, `s.dur`), `solid` and `scenery` (fixed meshes), `moving(t)` (moving meshes), `view(t)`/`frame(t)` (camera), `groups(t)` (see below), `music()` (stereo array, `SR` samples a second), `SOUNDS` (own sounds by name).

## The file's contract
- Story JSON: `{"film":"<name>","title":"...","title_lines":["...","..."]}`. The module ends with `FILM = <class>`.
- The class has `dur`, `sfx`, `ends`, `setup(w,h,samples)`, `frame(t)` -> uint8 picture, and `groups(t)` -> `{"man_wall": (boxes A, boxes B), ...}` with EVERY pair that could touch: man/thing with floor, blocks, traps, moving parts, and each other. A film without it is refused.

## Work in this order
1. `film.py story.json out.png --stills 0,1,2,...` and LOOK at the picture; fix; repeat. Most time goes here. Look at 24-32 moments over the whole film, then at the fast parts 0.1 s apart.
2. `python3 backend/silent/overlap.py story.json .0333` must print "no overlaps".
3. `python3 backend/silent/film.py story.json out.mp4 > run.log 2>&1` in the background (3-25 minutes on 2 cores; finished pieces in `out.mp4.parts` are kept, delete a piece to redo it).
4. Look at a contact sheet of the finished film, and compare the last frame with the first.
5. Loudness -13 to -16 LUFS. If a melody is played, measure a few notes with an FFT.
