"""Episode data for a Roblox-style story Short. A new episode = a new copy of this file.

Format (Gneef-style "In this world..." story Shorts): one high-concept rule stated in the first line,
first-person narrator ("me") living it, quick escalation, one twist, an emotional or funny payoff,
and a closing question that loops back to line 1. One big word at a time as captions.
See rbxengine/director.py for every field.
"""

META = {
    "title": "Everyone Gets ONE Wish 🎂",
    "slug": "one_wish",
    "voice": "rbx_storyteller",
}

CAST = {
    "me": dict(skin="yellow", shirt=("hoodie", "purple", "white"), pants=("black", "white"), hair=("spiky", "orange")),
    "sis": dict(skin="light", shirt=("heart", "pink", "white"), pants=("navy", "white"), hair=("long", "dark_brown")),
    "pal": dict(skin="tan", shirt=("stripes", "teal", "white"), pants=("dark_gray", "red"), hair=("cap", "red")),
    "gran": dict(skin="pale", shirt=("dress", "lavender", "white"), pants=("lavender", "dark_brown"),
                 hair=("bun", "light_gray"), accessory=("glasses", "dark_gray"), height=0.92),
    "x1": dict(skin="brown", shirt=("jacket", "green", "dark_green"), pants=("navy", "black"), hair=("short", "black")),
    "x2": dict(skin="light", shirt=("star", "yellow", "orange"), pants=("blue", "white"), hair=("bob", "yellow")),
    "x3": dict(skin="dark", shirt=("plain", "red", "white"), pants=("black", "black"), hair=("messy", "black")),
}

LINES = [
    "[suspenseful] In this world, every kid gets exactly one wish on their tenth birthday.",
    "My sister wished for a million coins... and got them.",
    "[excited] My best friend wished he could fly, and floated right out the window.",
    "But me? I didn't wish for anything. I saved it.",
    "Everyone laughed at me. Who wastes a free wish?",
    "[sad] Then, years later, Grandma's bakery went quiet. No customers. No money. Closing for good.",
    "[determined] So I finally used it. I wished that everyone in town would come back... just once.",
    "[excited] The next morning, the line went all the way down the street.",
    "[relieved] And Grandma? She never closed again.",
    "[curious] So... what would you have wished for?",
]

SHOTS = [
    # 0 hook: rule + birthday cake, danger/premise on screen at frame 1
    dict(line=0, set="kitchen", time="day", mood="suspense",
         actors={"me": dict(mark="a", expr="shocked", yaw="cam", talk=True, pose_at=[["wish", {"arms_up": 0.6}]])},
         props=[dict(name="cake", mark="table")],
         cam=dict(shot="close", on="me", yaw=-10, move="push"), sfx=[["shimmer", "wish"]]),
    # 1 sister + coins
    dict(line=1, set="living_room", time="day", mood="adventure",
         actors={"sis": dict(mark="center", expr="happy", yaw="cam", pose=dict(arms_up=1.0, bounce=1.0))},
         props=[dict(name="coin", mark="a", spin=4.0, scale=1.6), dict(name="coin", mark="b", spin=-3.0, scale=1.6),
                dict(name="coin", mark=[0, 6.5, 3.0], spin=5.0, scale=1.4)],
         cam=dict(shot="medium", on="sis", yaw=12, move="push"), sfx=[["ding", "coins"], ["pop", "got"]]),
    # 2 friend floats out the window
    dict(line=2, set="bedroom", time="day",
         actors={"pal": dict(mark="center", walk_to=[-5.7, 6.0, -7.5], walk_at="floated", speed=3.0, float=True,
                             yaw=180, expr="grin", pose=dict(arms_up=0.4)),
                 "me": dict(mark=[4, 0, 3], yaw="face:pal", expr="shocked")},
         cam=dict(shot="wide", on="pal", yaw=20, move="pull"), sfx=[["whoosh", "floated"]]),
    # 3 me, saved my wish
    dict(line=3, set="kitchen", time="day",
         actors={"me": dict(mark="a", expr="smirk", yaw="cam", talk=True, pose_at=[["saved", {"cross_arms": 1.0}]])},
         props=[dict(name="cake", mark="table")],
         cam=dict(shot="medium", on="me", yaw=-15, move="push")),
    # 4 everyone laughs
    dict(line=4, set="classroom", time="day",
         actors={"me": dict(mark="center", expr="worried", yaw="cam"),
                 "x1": dict(mark="a", yaw="face:me", expr="laugh", pose=dict(bounce=0.6)),
                 "x2": dict(mark="b", yaw="face:me", expr="laugh", pose=dict(point=1.0)),
                 "sis": dict(mark=[-6, 0, 3], yaw="face:me", expr="grin"),
                 "pal": dict(mark=[6, 0, 3], yaw="face:me", expr="laugh", pose=dict(bounce=0.5))},
         cam=dict(shot="medium", on="me", yaw=0, move="orbit"), fx=dict(zoom_word="wastes")),
    # 5 grandma's empty bakery at night
    dict(line=5, set="store", time="night", mood="silence",
         actors={"gran": dict(mark="register", yaw=-60, expr="sad", pose=dict(shrug=0.3))},
         cam=dict(shot="wide", on="gran", yaw=-30, move="push"), fx=dict(sat=0.65), sfx=[["heartbeat", "Closing"]]),
    dict(line=5, word="Closing", set="store", time="night", mood="silence",
         actors={"gran": dict(mark="register", yaw="cam", expr="cry")},
         cam=dict(shot="close", on="gran", yaw=-20, move="push"), fx=dict(sat=0.6)),
    # 6 the wish
    dict(line=6, set="street", time="night", mood="build",
         actors={"me": dict(mark="center", expr="angry", yaw="cam", talk=True,
                            pose_at=[["used", {"arms_up": 1.0}]], expr_at=[["once", "happy"]])},
         cam=dict(shot="low", on="me", yaw=-8, move="push"), fx=dict(flash="used"), sfx=[["riser", 0.2], ["shimmer", "used"]]),
    # 7 the line down the street
    dict(line=7, set="street", time="day", mood="resolve",
         actors={"x1": dict(mark=[-4, 0.35, 6.5], yaw=90, expr="happy", pose=dict(bounce=0.4)),
                 "x2": dict(mark=[-8, 0.35, 6.5], yaw=90, expr="smile"),
                 "x3": dict(mark=[-12, 0.35, 6.5], yaw=90, expr="happy"),
                 "sis": dict(mark=[-16, 0.35, 6.5], yaw=90, expr="smile"),
                 "pal": dict(mark=[-20, 0.35, 6.5], yaw=90, expr="grin"),
                 "me": dict(mark=[0.5, 0.35, 6.5], yaw=90, expr="happy", pose=dict(wave=1.0))},
         cam=dict(shot="wide", on="x2", yaw=72, move="crane"), title=dict(text="NEXT MORNING", emoji="☀️", word=0.1),
         sfx=[["ding", "line"]]),
    # 8 grandma happy, hug
    dict(line=8, set="store", time="day", mood="resolve",
         actors={"gran": dict(mark="a", yaw="face:me", expr="happy", pose_at=[["never", {"hug": 1.0}]]),
                 "me": dict(mark=[0.2, 0, 7], yaw="face:gran", expr="happy", pose_at=[["never", {"hug": 1.0}]])},
         cam=dict(shot="two", on="gran", other="me", yaw=0, move="push")),
    # 9 loop question
    dict(line=9, set="kitchen", time="day",
         actors={"me": dict(mark="a", expr="smirk", yaw="cam", talk=True, pose=dict(shrug=1.0))},
         props=[dict(name="cake", mark="table")],
         cam=dict(shot="close", on="me", yaw=-10, move="push")),
]

STORY = dict(lines=LINES, cast=CAST, shots=SHOTS,
             keywords={"WISH": (255, 221, 0), "WISHED": (255, 221, 0), "GRANDMA": (255, 150, 200)})

DESCRIPTION = """In this world, every kid gets one wish on their tenth birthday. My sister took the coins. My best friend took flight. I saved mine... until Grandma needed it. 🎂

What would YOU have wished for? Tell me in the comments 👇

#roblox #robloxanimation #robloxstory #shorts"""
TAGS = ["roblox", "roblox animation", "roblox story", "roblox shorts", "in this world", "one wish", "animation",
        "story time", "roblox edit", "wholesome story"]
