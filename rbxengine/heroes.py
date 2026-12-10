"""Ready-made attractive hero looks for the main character.

Use in CAST:  "me": {"preset": "hero_3", "name": "Jake"};  supporting cast: "craig": {"preset": "rival_1", "name": "Craig"}
(CAST_LOOKS: rival_1-3, rival_girl, friend_1-4, mom_1-2, dad_1-2, teacher, coach, grandpa, grandma, shopkeeper)
Unique looks: "auto:<seed>" (hero boy), "auto_girl:<seed>", "auto_cast:<seed>", "auto_cast_girl:<seed>" -> auto_look().   (any look key given next to it overrides the preset)
Every preset: bright, coordinated colours, big modern hair, a graphic or layered top, contrasting pants,
clean white or coloured sneakers and one stylish accessory (or none), so the hero stands out from extras.
"""

HEROES = {
    # boys
    "hero_1": dict(skin="tan", shirt=("hoodie_star", "royal_blue", "yellow"), pants=("black", "white"),
                   hair=("swoop", "dark_brown"), accessory=("headphones", "red")),
    "hero_2": dict(skin="light", shirt=("varsity", "red", "white"), pants=("navy", "white"),
                   hair=("swoop", "blonde"), accessory=None),
    "hero_3": dict(skin="brown", shirt=("denim", "sky", "white"), pants=("black", "red"),
                   hair=("fluffy", "black"), accessory=None),
    "hero_4": dict(skin="yellow", shirt=("flame", "black", "orange"), pants=("dark_gray", "white"),
                   hair=("spiky", "dark_brown"), accessory=("glasses", "black")),
    "hero_5": dict(skin="light", shirt=("hoodie", "lime", "white"), pants=("black", "lime"),
                   hair=("swoop", "ginger"), accessory=("headphones", "black")),
    "hero_6": dict(skin="dark", shirt=("varsity", "purple", "gold"), pants=("black", "white"),
                   hair=("fluffy", "black"), accessory=None),
    # girls
    "hero_7": dict(skin="light", shirt=("hoodie_star", "hot_pink", "white"), pants=("navy", "white"),
                   hair=("wavy_long", "blonde"), accessory=("bow", "hot_pink")),
    "hero_8": dict(skin="tan", shirt=("denim", "violet", "white"), pants=("black", "white"),
                   hair=("wavy_long", "dark_brown"), accessory=None),
    "hero_9": dict(skin="brown", shirt=("varsity", "teal", "white"), pants=("dark_gray", "white"),
                   hair=("ponytail", "black"), accessory=("headphones", "white")),
    "hero_10": dict(skin="yellow", shirt=("lightning", "red", "yellow"), pants=("black", "white"),
                    hair=("wavy_long", "ginger"), accessory=("bow", "red")),
}


# Stylish supporting cast: attractive and well put together, but a step calmer than the hero
# (layered tops in rich colours, neat modern hair), so the hero still stands out.
CAST_LOOKS = {
    # rivals / bullies: cool, confident, a bit edgy
    "rival_1": dict(skin="light", shirt=("jacket", "black", "red"), pants=("dark_gray", "white"),
                    hair=("spiky", "black"), accessory=("glasses", "black")),
    "rival_2": dict(skin="tan", shirt=("varsity", "maroon", "gold"), pants=("black", "white"),
                    hair=("swoop", "black"), accessory=None),
    "rival_3": dict(skin="brown", shirt=("denim", "navy", "red"), pants=("black", "red"),
                    hair=("fluffy", "dark_brown"), accessory=None),
    "rival_girl": dict(skin="light", shirt=("jacket", "violet", "black"), pants=("black", "white"),
                       hair=("ponytail", "blonde"), accessory=("glasses", "black")),
    # friends / classmates
    "friend_1": dict(skin="dark", shirt=("hoodie", "orange", "white"), pants=("navy", "white"),
                     hair=("fluffy", "black"), accessory=None),
    "friend_2": dict(skin="yellow", shirt=("stripes", "teal", "white"), pants=("dark_gray", "white"),
                     hair=("messy", "ginger"), accessory=("glasses", "dark_brown")),
    "friend_3": dict(skin="tan", shirt=("hoodie", "lavender", "white"), pants=("navy", "white"),
                     hair=("bob", "dark_brown"), accessory=("bow", "lavender")),
    "friend_4": dict(skin="brown", shirt=("denim", "mint", "white"), pants=("black", "white"),
                     hair=("bun", "black"), accessory=None),
    # family and adults
    "mom_1": dict(skin="light", shirt=("denim", "coral", "white"), pants=("navy", "white"),
                  hair=("wavy_long", "brown"), accessory=None, height=1.08),
    "mom_2": dict(skin="brown", shirt=("jacket", "teal", "cream"), pants=("black", "white"),
                  hair=("bun", "black"), accessory=None, height=1.08),
    "dad_1": dict(skin="light", shirt=("jacket", "navy", "sky"), pants=("beige", "dark_brown"),
                  hair=("swoop", "dark_brown"), accessory=None, height=1.14),
    "dad_2": dict(skin="dark", shirt=("denim", "maroon", "white"), pants=("dark_gray", "white"),
                  hair=("short", "black"), accessory=("glasses", "black"), height=1.14),
    "teacher": dict(skin="tan", shirt=("suit", "navy", "red"), pants=("navy", "black"),
                    hair=("bun", "dark_brown"), accessory=("glasses", "black"), height=1.1),
    "coach": dict(skin="brown", shirt=("varsity", "green", "white"), pants=("dark_gray", "white"),
                  hair=("cap", "red"), accessory=None, height=1.12),
    "grandpa": dict(skin="light", shirt=("jacket", "dark_green", "cream"), pants=("beige", "dark_brown"),
                    hair=("short", "silver"), accessory=("glasses", "dark_brown"), height=1.04),
    "grandma": dict(skin="tan", shirt=("dress", "lavender", "white"), pants=("lavender", "white"),
                    hair=("bun", "silver"), accessory=("glasses", "silver"), height=1.0),
    "shopkeeper": dict(skin="yellow", shirt=("overalls", "white", "red"), pants=("red", "black"),
                       hair=("cap", "navy"), accessory=None, height=1.1),
}

# Background walkers: neat, colourful, varied (no default plain looks).
EXTRAS = [
    dict(skin="tan", shirt=("hoodie", "coral", "white"), pants=("navy", "white"), hair=("swoop", "dark_brown")),
    dict(skin="dark", shirt=("denim", "yellow", "white"), pants=("black", "white"), hair=("fluffy", "black")),
    dict(skin="light", shirt=("stripes", "sky", "white"), pants=("dark_gray", "white"), hair=("ponytail", "ginger")),
    dict(skin="brown", shirt=("jacket", "green", "white"), pants=("black", "white"), hair=("cap", "orange")),
    dict(skin="yellow", shirt=("hoodie", "violet", "white"), pants=("navy", "white"), hair=("wavy_long", "dark_brown")),
    dict(skin="light", shirt=("varsity", "navy", "white"), pants=("beige", "dark_brown"), hair=("messy", "blonde")),
    dict(skin="tan", shirt=("star", "teal", "yellow"), pants=("black", "white"), hair=("bob", "black")),
    dict(skin="dark", shirt=("stripes", "pink", "white"), pants=("navy", "white"), hair=("bun", "black")),
]


# ---- Unique character generator: a brand-new stylish look every Short --------------------------------------
# "preset": "auto:<seed>" (hero, bright and best-dressed) or "auto_cast:<seed>" (supporting cast, a step calmer).
# Same seed -> same look, so a character stays identical through the whole Short.
_HERO_TOPS = ["hoodie_star", "varsity", "denim", "flame", "lightning", "hoodie", "star", "jacket"]
_CAST_TOPS = ["hoodie", "jacket", "denim", "stripes", "varsity", "star"]
_BOY_HAIR = ["swoop", "fluffy", "spiky", "messy", "short", "cap"]
_GIRL_HAIR = ["wavy_long", "ponytail", "bun", "bob", "long", "pigtails"]
_BRIGHT = ["royal_blue", "red", "hot_pink", "lime", "orange", "purple", "teal", "yellow", "cyan", "coral", "violet", "green"]
_CALM = ["navy", "maroon", "dark_green", "teal", "mint", "lavender", "sky", "peach", "beige", "dark_gray", "coral", "sky"]
_ACCENT = ["white", "yellow", "gold", "black", "red", "cyan", "orange", "hot_pink"]
_HAIR_COL = ["black", "dark_brown", "brown", "blonde", "ginger", "dark_brown", "black"]
_SKIN = ["light", "tan", "brown", "dark", "yellow"]
_PANTS = ["black", "navy", "dark_gray", "white", "beige", "black"]
_SHOES = ["white", "red", "black", "lime", "orange", "cyan"]


def auto_look(seed, girl=False, hero=True):
    import random
    rg = random.Random(f"{seed}|{girl}|{hero}")
    tops = _HERO_TOPS if hero else _CAST_TOPS
    main = rg.choice(_BRIGHT if hero else _CALM)
    acc = rg.choice([c for c in _ACCENT if c != main])
    look = dict(skin=rg.choice(_SKIN), shirt=(rg.choice(tops), main, acc),
                pants=(rg.choice([p for p in _PANTS if p != main]), rg.choice(_SHOES)),
                hair=(rg.choice(_GIRL_HAIR if girl else _BOY_HAIR), rg.choice(_HAIR_COL)))
    r = rg.random()
    look["accessory"] = (("headphones", rg.choice(_ACCENT)) if r < 0.25 else ("glasses", "black") if r < 0.4
                         else ("bow", main) if (girl and r < 0.6) else None)
    return look


def hero_look(name):
    if isinstance(name, str) and name.split(":")[0] in ("auto", "auto_girl", "auto_cast", "auto_cast_girl"):
        kind, _, seed = name.partition(":")
        return auto_look(seed or "0", girl=kind.endswith("girl"), hero=not kind.startswith("auto_cast"))
    table = HEROES if name in HEROES else CAST_LOOKS
    if name not in table:
        raise KeyError(f"unknown preset {name!r}; choose one of {sorted(HEROES) + sorted(CAST_LOOKS)}")
    return dict(table[name])
