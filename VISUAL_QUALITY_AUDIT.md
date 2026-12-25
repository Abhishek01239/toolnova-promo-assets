# Visual Quality Audit

Compared: `Video-34151.mp4` (target, 28.9 s, 720x1280), `7_Seconds_Before_My_Bridge_Burned.mp4` (old output, 35.5 s, 1080x1920) and the new footage engine. Frames were taken across both full videos and single frames checked at full size. Only the block-world parts of the reference count; its paintings were ignored.

## 1. What makes the reference look good
- **Distance.** Open sea runs to a real horizon and fades into a pale sky.
- **Clean daylight.** White sun, blue sky, soft shadows, no colour tint.
- **Layered block clouds** that get smaller towards the horizon.
- **Water with depth.** You see sand through shallow water; deep water is rich blue with small light pixels.
- **Sharp, even pixel textures** on every surface, all at the same scale.
- **Characters with clear shapes** (body, clothing, face) and a shadow that ties them to the ground.

## 2. Why the Bridge video looked worse
- Orange and purple tint over everything; about a quarter of the picture was nearly black.
- Bare, flat grass and walls with no plants, props or far background.
- Textures at different sizes: oversized planks, brick marks repeating on stone.
- No soft shading in corners, so blocks looked pasted together.
- Water was a flat blue slab; lava was a repeating pattern of blobs.
- The hero was often centred against an empty wall.

| Frame | Brightness (0-255) | Warm tint (red minus blue) | Nearly black |
|---|---|---|---|
| Old Bridge, two frames | 74 / 75 | +78 / +36 | 26 % / 25 % |
| Reference, island / sea | 189 / 104 | -20 / -140 | 3 % / 1 % |
| New ocean | 171 | -18 | 0 % |
| New forest | 126 | +20 | 3 % |
| New village | 151 | +30 | 3 % |
| New bridge | 97 | -30 | 8 % |
| New One Block island | 138 | -8 | 1 % |

The forest and village are warmer than the reference because of wood and paths, not because of a filter.

## 3-7. What was rebuilt
| Part | Before | Now |
|---|---|---|
| Textures | about 45, uneven | 81 original 16x16 block and plant textures at one scale, plus separate character skins |
| World | small hand-placed pieces | real block world with noise terrain, islands, cliffs, sea bed |
| Corner shading and light | flat | soft corner shading, sky light and lamp light spread through the blocks |
| Sun and shadows | one tinted sun | neutral sun, sharp 4096 shadow map locked to a grid so it does not shimmer |
| Water | flat slab | animated pixel surface, see-through shallows, deep blue, sky reflection, waterfalls |
| Sky | tinted | blue gradient, block clouds, square sun, stars at night |
| Plants | almost none | thousands of swaying grass, fern and flower plants |
| Characters | one hero | hero with volume in hair and hood, 5 villagers, cow, sheep, pig, horse, chicken |
| Movement | few poses | 16 jointed poses: idle, walk, run, sprint, jump, fall, land, mine, attack, hold, use, wave, swim, climb, hurt, sit |
| Light presets | sunset look | day (default), cloudy, sunrise, sunset, night, underground, nether, dramatic |

## 8. The ten techniques
All ten run in the picture: noise terrain, procedural building, instanced plants, controlled materials (matte blocks, glossy water, glowing lamps), shadow mapping, water shader, light shafts, glowing lanterns, particles (block chips, smoke, spray), light bloom and tone control.

## Defects found and fixed while testing
Camera inside a hill; hidden sea; gaps along paths; oversized grey clouds; greyish shallow water; hero standing in full shade; rocks and a sheep on the walking path; waving arm covering the face; washed-out dramatic light.

## Different from the brief, or not done
- **Not Godot and not real Minecraft.** The existing Python/OpenGL renderer was kept and rebuilt. The machine that makes the Shorts has no graphics card, and Godot's advanced lighting is built for one.
- **No official Minecraft mobs or textures.** Villagers are original characters. There are no creepers, pillagers, zombies or skeletons.
- **Lighting** is spread through the blocks when a scene is built; it is not live global illumination (SDFGI). Reflections show the sky only.
- **No physics engine.** Characters are placed on the ground and animated.
- **Not built as scenes yet:** caves and nether. The light presets exist, but were only seen on the island. The underwater view and block fire are coded but not checked.
- **Not connected to the Shorts maker yet.** Automatic Shorts still use the older look.

## Next steps, in order
1. Connect the One Block Shorts maker to this engine (blocks, TNT, fire, lava, collapse, captions).
2. Build cave, nether and underwater scenes.
3. Add original hostile creatures.
