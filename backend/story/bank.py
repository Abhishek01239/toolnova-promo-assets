"""Story bank: original lines for the 'escape' plot, one set per danger. {n}/{N} = countdown."""
NUM="zero one two three four five six seven eight nine ten".split()
DANGERS=dict(
 fire=dict(keys="burn fire flame lava hot blaze".split(),title=["{n} Seconds Before My One Block BURNS","My One Block Is on FIRE. {n} Seconds Left","{n} Seconds to Escape My Burning Island"],
  hook=["{N} seconds until my whole island burns, and I'm still on it!","My whole island is on fire, and I've got {N} seconds!"],
  turn=["Except planks burn, and the fire is right behind me!","Great idea. Wooden bridge. Giant fire. Now RUN!"],end="Then this block starts smoking. {N}... {M}..."),
 collapse=dict(keys="collaps disappear fall crumbl shrink slowly vanish gravity".split(),title=["{n} Seconds Before My One Block FALLS","My Island Is Disappearing. {n} Seconds Left"],
  hook=["{N} seconds until my whole island falls, and I'm still on it!","My island is falling apart, and I've got {N} seconds!"],
  turn=["But the bridge is falling too, block by block, right behind me!","And the bridge starts dropping behind me. RUN!"],end="Then this block starts cracking. {N}... {M}..."),
 tnt=dict(keys="explo tnt bomb blow danger random secret".split(),title=["{n} Seconds Before My One Block EXPLODES","My One Block Gave Me TNT. {n} Seconds Left"],
  hook=["{N} seconds until my whole island explodes, and I'm still on it!","There's TNT on my island, and I've got {N} seconds!"],
  turn=["The fuse is hissing, and I'm building with my hands shaking. RUN!","It's hissing louder, so I don't look back!"],end="Then this block starts hissing. {N}... {M}..."))
COMMON=dict(setup=["All I have is one block. I break it, and get... slime. Useless!","One block. That's my whole world. I break it, and get... slime. Useless!"],
 throw=["I throw it off the edge and keep digging.","So I throw it over the side and keep digging."],
 planks=["Planks! Just enough to bridge to that island.","Finally, planks! Just enough to reach that island."],
 short=["Now I'm out of blocks. Five short.","And that was my last block. Five short."],
 jump=["So I jump. And I miss.","I jump anyway. And I miss."],
 fall=["Falling, falling... wait. Is that my slime?","Falling, falling... hold on. Is that my slime?"],
 boing=["BOING! It launches me straight up!"],
 made=["I made it! My old island is gone.","I made it! And my old island? Gone."])
ORDER="hook setup throw planks turn short jump fall boing made end".split()
