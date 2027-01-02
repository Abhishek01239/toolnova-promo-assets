# How to make a new silent Short (no voice)
The channel makes only Minecraft-style and Roblox-style films like these three. Watch them as code before writing anything:
| Film | Story | Code |
|---|---|---|
| Munch (Minecraft style, first person) | `stories/silent/munch_moon.json` | `backend/silent/film.py` |
| The trophy runs away (Roblox style; the best example for a story with characters) | `stories/silent/trophy.json` | `backend/silent/obby.py` |
| Musical tower (Roblox style; only for the code, this kind of story is no longer wanted) | `stories/silent/song_tower.json` | `backend/silent/song.py` |

`stick.py` is not wanted on the channel. Use its `clash` idea if it helps, never its look.

## Rule 0: it must LOOK LIKE THE GAME and be a STORY, not gameplay
Two owner decisions, both after well-made films that were still wrong:
- "One Hop = One Cupcake" (round penguin chef, conveyor belts): "doesn't look like Roblox, the video must either look like Roblox or Minecraft".
- "1 Bar, 2, 4, 8 Bars" (a player jumping over spinning bars): "I mean something like monster in Roblox too and not gameplay, not only monster but other things too".
So the world and the people look like the game, and what happens is a small funny or spooky MOVIE in that world.

**Look test.** Take the title off, show a stranger any frame for one second: he must say "Roblox" or "Minecraft" at once. Check the first frame and 6 others.
- Roblox style: the people are blocky plastic players from `backend/plastic` (square arms and legs, cylinder head, printed face, own clothes and hair), at least one of them in nearly every frame and a quarter of the picture high. The place is built of plastic bricks with studs in flat bright colours: a brick house with its rooms, a town street, school, shop, camp site, farm, beach, hospital, airport. Creatures and things are built of the same plastic parts (boxes, wedges, cylinders, balls). Not a toy, food or mobile-game look.
- Minecraft style: everything of one-metre cubes with 16-pixel textures, creatures of boxes with pixel textures, first person with the block hand or blocky characters.

**Story test.** Say the film in one sentence: "Somebody meets or does something strange, it gets worse and worse, and then a twist." Munch is the model: you feed a tiny monster, he grows, he eats the house.
NOT allowed from now on, in both styles: obbies, towers, parkour, jump or dodge rounds, lava floors, races, levels, checkpoints, scores, win and respawn, jumping to the music, machines that only repeat. If "the player tries not to fall or get hit" describes it, throw it away.

**What it can be about: monsters, but not only monsters.** Use a different kind each time, never the kind of the last five films, and a monster or creature in at most 1 of 3:
a small monster that moves in / a ghost that is afraid of people / a pet that copies itself / a shark in the bathtub / something knocking from inside the fridge / a robot butler that tidies up too much / a UFO that steals the furniture one by one / a magic door or a button nobody should press / a vending machine that sells strange things / a teacher, baby or boss who grows or shrinks / a snowman in summer / a giant who uses the town as a toy / a shadow that does not obey / a thief who steals something absurd / a sleepwalker / weather inside the house / a delivery that is alive. These are examples; invent your own, and never use one twice.

**The feelings have to show without words:** big faces (the avatar's printed face changes: happy, scared, shocked, thinking), clear body movement, a look at the thing before it happens, a short silence before the joke. Somebody the viewer cares about wants something simple.

## The idea, step by step
1. Alternate the style: after a Roblox-style Short (metadata.look "plastic") a Minecraft-style one (look "silent") and the other way round, judged by the latest SCHEDULED Short, not drafts.
2. Make a table of EVERY silent Short so far, drafts included: HERO, PLACE and colours, WHAT HAPPENS, KIND, CAMERA, MUSIC, ENDING (from title, content, metadata).
3. Write three complete ideas. Throw away every one that fails the look test or the story test. Of the rest take the one a stranger could least scroll past.
4. The new one differs from EVERY earlier one in what happens, tune, ending and hero (new outfit, hair, face), and from the last six in place, colours and kind. Munch, the running trophy, the musical tower, the balloon pig, the cupcake penguin and the spinning bars never come back. New title pattern too.
5. It needs: something strange or funny already in the first second; one simple question that keeps people watching; something that gets bigger, closer or worse about every 3 seconds; a surprise halfway; a twist in the last seconds; an ending that leads into the first picture. Understood with the sound off and without English.
6. Family-friendly: spooky is fine, no blood, no cruelty to animals. No known characters or game-studio art, no real people, nobody else's plot.

## It may be scheduled only if ALL of this is true
1. Look test passed on 7 frames without the title, next to frames of the approved film of that style; story test passed in one sentence. Write both down.
2. `overlap.py <story>.json .0333` prints "no overlaps", `groups` lists every pair that could touch, and your own eyes find none. Never weaken the check or leave a pair out.
3. 1080x1920, 60 fps, 18-32 seconds, H.264 with sound, -13 to -16 LUFS.
4. First second: look at 0, 0.3, 0.6, 1, 2 and 3 s. A stranger sees at once what is strange.
5. "Something Is KNOCKING Inside The Fridge" (boy and sick frost creature, 2 January) has the right kind of story and look. Do better than it in two points: the hero left the picture twice while the camera moved (at 5 s and 15 s): keep his whole face in the picture all the time; and one calm moment lasted 5 seconds: no calm moment longer than 2.5 seconds. Contact sheet and the fast parts frame by frame: hero visible and not hidden, nobody floats, smooth, nothing black or broken, title readable, story clear without words.
6. Last frame matches the first, without a fade.
7. Every visible action has its sound at that moment; the music follows the story; nothing drowns the rest.
8. At least as good as the approved films. If you would not show it beside them, improve it or schedule nothing and say why.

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
Subclass `Obby` in `backend/silent/<name>.py` (song.py is the shortest example; build your own rooms or street in `solid` and `scenery`, leave its obby out) and override what differs: `story` (the man's path with `Mover.go`, sounds, `s.dur`), `solid` and `scenery` (fixed meshes), `moving(t)` (moving meshes), `view(t)`/`frame(t)` (camera), `groups(t)` (see below), `music()` (stereo array, `SR` samples a second), `SOUNDS` (own sounds by name).

## The file's contract
- Story JSON: `{"film":"<name>","title":"...","title_lines":["...","..."]}`. The module ends with `FILM = <class>`.
- The class has `dur`, `sfx`, `ends`, `setup(w,h,samples)`, `frame(t)` -> uint8 picture, and `groups(t)` -> `{"man_wall": (boxes A, boxes B), ...}` with EVERY pair that could touch: man/thing with floor, blocks, traps, moving parts, and each other. A film without it is refused.

## Work in this order
1. `film.py story.json out.png --stills 0,1,2,...` and LOOK at the picture; fix; repeat. Most time goes here. Look at 24-32 moments over the whole film, then at the fast parts 0.1 s apart.
2. `python3 backend/silent/overlap.py story.json .0333` must print "no overlaps".
3. `python3 backend/silent/film.py story.json out.mp4 > run.log 2>&1` in the background (3-25 minutes on 2 cores; finished pieces in `out.mp4.parts` are kept, delete a piece to redo it).
4. Look at a contact sheet of the finished film, and compare the last frame with the first.
5. Loudness -13 to -16 LUFS. If a melody is played, measure a few notes with an FFT.
