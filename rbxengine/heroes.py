"""Ready-made attractive hero looks for the main character.

Use in CAST:  "me": {"preset": "hero_3", "name": "Jake"}   (any look key given next to it overrides the preset)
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


def hero_look(name):
    if name not in HEROES:
        raise KeyError(f"unknown hero preset {name!r}; choose one of {sorted(HEROES)}")
    return dict(HEROES[name])
