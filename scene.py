"""What goes on beyond the edges of the art: bodies that an edge cuts through, and what lies below the picture.

Without these questions a pair of legs gets no body, and everything gets a floor, even a shaft or the open sky."""

import re

EDGES = ("top", "left", "right", "bottom")
CUTS_SCHEMA = {
    "type": "object",
    "properties": {"cuts": {"type": "array", "maxItems": 6, "items": {
        "type": "object",
        "properties": {
            "figure": {"type": "string"},
            "edge": {"type": "string", "enum": list(EDGES)},
            "touches_edge": {"type": "string"},
            "part_is": {"type": "string", "enum": ["body or limb", "worn clothing or armour", "banner, weapon or other object"]},
            "missing": {"type": "string"},
            "continues": {"type": "string", "enum": ["runs on", "ends soon"]},
            "importance": {"type": "string", "enum": ["main", "background"]},
        },
        "required": ["figure", "edge", "touches_edge", "part_is", "missing", "continues", "importance"]}}},
    "required": ["cuts"],
}
CUTS = """This painting is a crop of a larger scene. Its four edges may cut through people, creatures, statues or parts of a body. Check the top, left, right and bottom edge one after the other. Pictures of boots, gloves, hands or a cloak often show only the legs, an arm or a back: then the rest of the wearer is cut off too. List every place where a body, limb, finger, wing, tail, hair or worn clothing runs out of the picture. Answer in English as JSON, for each place:
- figure: whose body it is, in a few words, for example "the walking person wearing the boots".
- edge: the edge that cuts through it.
- touches_edge: the part that touches this edge, for example "hips and cloak" or "two fingertips".
- part_is: "body or limb" for torso, head, hair, arm, hand, finger, leg, foot, wing, tail or horn, "worn clothing or armour" for what someone wears, like a cloak, "banner, weapon or other object" for everything else, also flags, curtains, staffs and artifacts.
- missing: in 8 to 20 words, what follows beyond this edge and how it goes on, for example "the waist, back and chest in the same dark cloak continue upwards" or "the tips of the two long fingers end a little above". Only what directly follows, never a new person or thing.
- continues: "runs on" if a large part follows, like a torso, legs or an arm, "ends soon" if only a tip is missing, like fingertips, horns, hair or the tip of a wing.
- importance: "main" if it belongs to the main subject or is large, otherwise "background".
Leave out scenery, buildings, plants, light, lightning, smoke and loose objects. If nothing is cut off, return an empty list."""

SURE_SCHEMA = {
    "type": "object",
    "properties": {"at_edge": {"type": "string"}, "answer": {"type": "string", "enum": ["cut off", "ends inside", "no body there"]},
                   "it_is": {"type": "string", "enum": ["person or animal", "tentacles, roots or coils", "statue, giant or part of the landscape", "nothing"]}},
    "required": ["at_edge", "answer", "it_is"],
}
SURE = """This is a part of a painting. Look only at its {edge} edge.
- at_edge: what touches the {edge} edge, from one end to the other, in up to 20 words.
- answer: "cut off" if a body, limb, finger, wing or worn clothing touches the {edge} edge and a piece of it must lie outside the picture, "ends inside" if the bodies near it end before they reach it, "no body there" if only scenery, light, smoke or things touch it.
- it_is: what the cut off body belongs to. "person or animal" for a living figure, also if one sees only its legs, an arm, clothing or a wing. "tentacles, roots or coils" for long winding limbs. "statue, giant or part of the landscape" for statues, stone faces and colossal beings that stand in the background like a mountain. "nothing" if there is no body."""
HALF = {"top": (0, 0, 1, 0.55), "bottom": (0, 0.45, 1, 1), "left": (0, 0, 0.55, 1), "right": (0.45, 0, 1, 1)}


SHADE = r"(?:(?:very|deep|dark|light|pale|bright|vivid|vibrant|dull|rich|glowing)[ -])*"
COLOUR = (SHADE + r"(?:black|white|gr[ae]y|blue|navy|teal|turquoise|cyan|green|olive|red|crimson|scarlet|maroon|orange|yellow|golden|gold|"
          r"purple|violet|magenta|pink|brown|beige|ochre|silver)(?:ish)?")
COLOURS = COLOUR + r"(?:(?:,| and|, and|-) ?" + COLOUR + r")*"


def without_colours(text):
    """A cloak called blue is painted bright blue, whatever it looks like at the edge. The painter sees the right colour itself."""
    text = re.sub(r"\b(?:in|of) " + COLOURS + r"(?=$|[,.;]| (?:who|that|and|with|continues?|extends?)\b)", "", text, flags=re.I)
    return re.sub(r" +", " ", re.sub(r"\b" + COLOURS + r"\b,? ?", "", text, flags=re.I)).strip()


# Whatever the answers say, these are no bodies that have to be completed.
SCENERY = re.compile(r"\b(?:tentacles?|octopus|squid|kraken|statues?|sculptures?|coloss(?:us|al)|stone (?:face|head|figure)|giant (?:\w+ )?(?:face|head)|curtains?|drapes?|drapery)\b", re.I)


def find_cuts(ask, im):
    """The main bodies that an edge cuts through, one entry per edge. Only what a second look at that edge confirms."""
    found = {}
    for c in ask(CUTS, CUTS_SCHEMA)["cuts"]:
        c = {k: v.strip().rstrip(".") for k, v in c.items()}
        if c["importance"] == "main" and c["missing"] and not c["part_is"].startswith("banner") and not SCENERY.search(f"{c['figure']} {c['missing']}"):
            found.setdefault(c["edge"], []).append(c)
    cuts = []
    for edge, group in found.items():
        part = im.crop(tuple(round(v * s) for v, s in zip(HALF[edge], im.size * 2)))
        sure = ask(SURE.format(edge=edge), SURE_SCHEMA, part)
        # Tentacles, statues and giants are scenery: the painter with the sketch lets them run on, the other one invents a new figure.
        if sure["answer"] != "cut off" or sure["it_is"] not in ("person or animal", "nothing"):
            continue
        runs_on = any(c["continues"] == "runs on" for c in group)
        if edge == "bottom" and not runs_on:
            continue  # the sole of a boot
        cuts.append({"edge": edge, "figure": without_colours(group[0]["figure"]),
                     "missing": without_colours("; ".join(dict.fromkeys(c["missing"] for c in group))),
                     "runs_on": runs_on})
    return cuts


def body_text(cuts):
    """The sentences for the painter that completes bodies."""
    side = {"top": "Above", "bottom": "Below", "left": "To the left of", "right": "To the right of"}
    out = ""
    for c in cuts:
        if c.get("feet"):
            out += (f"Below the original picture the body of {c['figure']} is completed down to the feet: hips, both legs and both feet in matching "
                    "clothing and footwear, in natural proportions, with exactly the colours, light and brushwork it has there. Both feet stand "
                    "firmly on the ground and are fully visible, with more of the ground in front of them. ")
            continue
        out += f"{side[c['edge']]} the original picture the body of {c['figure']} goes on without a break: {c['missing']}"
        out += (f", in the same size and clothing, with exactly the colours, light and brushwork it has there, large and solid, until the {c['edge']} edge of the whole picture crops it. "
                if c["runs_on"] else ", in full, with the same shape, light and brushwork. ")
    return out


NEAR = ("ground", "water", "wetland")  # comes closer to the viewer like a floor
KINDS = ("ground", "depth", "water", "wetland", "air", "structure", "backdrop")
BELOW_SCHEMA = {
    "type": "object",
    "properties": {"at_bottom_edge": {"type": "string"},
                   "picture_shows": {"type": "string", "enum": ["on land", "over a drop", "mere background"]},
                   "runs_through_edge": {"type": "string"}, "further_down": {"type": "string"},
                   "kind": {"type": "string", "enum": list(KINDS)}},
    "required": ["at_bottom_edge", "picture_shows", "runs_through_edge", "further_down", "kind"],
}
BELOW = """This is a painting with the title "{name}". If the title names a kind of place, like a marsh or a desert, that is the place. The picture will be made taller, so that one sees what lies further down, below its bottom edge. Do not simply assume a floor, and do not invent a drop that one cannot see. Answer in English as JSON:
- at_bottom_edge: what touches the bottom edge from left to right, in up to 20 words. Ignore people and creatures.
- picture_shows: "on land" for a place with a floor, land or water, "over a drop" if the place is high up or hangs in the air and walls, pillars, rock faces, a gorge or an abyss lead further down, "mere background" if a figure, hand, head or object is shown before a pattern, colour, glow, rays, darkness, sky or cloth without a real place.
- runs_through_edge: scenery that leaves the picture downwards through the bottom edge and must go on there, for example "beam of light", "waterfall", "lightning", "pillars", "cliff wall". Empty if there is nothing like that. Never people or creatures.
- further_down: 10 to 20 words on what one would really see further down.
- kind: "ground" if a floor, soil, rock, grass, snow or road on which one could stand reaches the bottom edge and comes closer to the viewer. "wetland" for a marsh, swamp, bog, mudflat or flooded land, where dark mud, silt or reeds lie between puddles and shallow pools, even if all of it is wet and shiny. "water" only for open water without mud in between: a sea, river or lake. "backdrop" if the bottom edge shows a flat surface behind an object: marbled or patterned surface, cloth, paper, parchment, a painted wall. "air" for sky, clouds, mist, smoke, fire, rays, glow, outer space or plain darkness without anything solid. "structure" if one upright or built thing fills the bottom edge and goes on downwards: wall, tower, tree trunk, stairs, machine. "depth" only if one can see that the place itself drops away: walls of a shaft, cliff, canyon, gorge, chasm, or land far below."""


def settle(answer):
    """The two answers about the same thing must fit together."""
    shows, kind = answer["picture_shows"], answer["kind"]
    falls = any(w in answer["runs_through_edge"].lower() for w in ("cliff", "beam", "fall", "shaft", "abyss", "gorge", "chasm", "canyon"))
    if kind == "structure" and falls:
        return "depth"
    if shows == "over a drop" and kind in ("ground", "structure"):
        return "depth"
    if shows == "mere background" and kind in ("ground", "depth", "structure"):
        return "backdrop"
    if kind == "structure":
        return "ground"  # stairs, houses and thrones stand on something
    return kind


def what_is_below(ask, im, name=""):
    """(kind, answer) by majority of the whole picture and two crops of its lower part."""
    parts = (im, im.crop((0, int(im.height * 0.4), im.width, im.height)), im.crop((0, int(im.height * 0.2), im.width, im.height)))
    question = BELOW.format(name=name)
    answers = [ask(question, BELOW_SCHEMA, p) for p in parts[:2]]
    if settle(answers[0]) != settle(answers[1]):
        answers.append(ask(question, BELOW_SCHEMA, parts[2]))
    kinds = [settle(a) for a in answers]
    kind = max(kinds, key=kinds.count)  # the whole picture decides if all differ
    return kind, answers[kinds.index(kind)]


# How the question about the lowest strip starts, what the two painters are told, and how the sketch is drawn.
STRIP_START = {
    "ground": "A painter will add more ground below its bottom edge, closer to the viewer.",
    "depth": "Below its bottom edge there is no floor, the place drops away. A painter will add the depth: walls, rock faces, light and mist further down.",
    "water": "A painter will add more water below its bottom edge, closer to the viewer.",
    "wetland": "A painter will add more of the same wet, muddy land below its bottom edge, closer to the viewer.",
    "air": "Below its bottom edge there is no floor, only more of the same air, clouds, mist, light or darkness. A painter will add that.",
    "backdrop": "It shows no place, only a background behind an object. A painter will add more of this background below its bottom edge.",
}
STRIP_WHAT = {
    "ground": "the plain ground that lies between and in front of these things at the bottom edge",
    "depth": "the walls, rock faces, light, mist and darkness that lead down into the depth at the bottom edge, not a floor",
    "water": "the water at the bottom edge and whether it is still or has waves",
    "wetland": "the mud, silt and shallow puddles at the bottom edge, not a sea",
    "air": "the clouds, mist, smoke, light or darkness at the bottom edge, not a floor",
    "backdrop": "the background at the bottom edge, without the object",
}
QWEN_FLOW = {
    "ground": ", coming closer to the viewer, lit by the scene above",
    "depth": ", dropping steeply away into the deep, ever dimmer and hazier further down",
    "water": ", coming closer to the viewer, lit by the scene above",
    "wetland": ", coming closer to the viewer, lit by the scene above",
    "air": ", open and bottomless, lit by the scene above",
    "backdrop": ", flat and even like the background above, lit in the same way",
}
KLEIN_LOWER = {
    "ground": ("the same ground runs on towards the viewer, seen from above, with sharp details",
               "No sky, no horizon, no people, no smears and no new scene in the lower part."),
    "depth": ("the place drops away into a deep abyss: its walls, rock faces and beams of light run on steeply downwards with sharp details "
              "and get dimmer and hazier with the depth, seen from high above",
              "The bottom edge shows only the depth: no floor, no paving, no flat ground, no people, no smears and no new scene."),
    "water": ("the same water runs on towards the viewer, just as calm or rough as at the lower edge of the finished part, with sharp reflections",
              "No shore, no horizon, no people, no smears and no new scene in the lower part."),
    "wetland": ("the same flat, wet land runs on towards the viewer, seen from above: broad banks of dark mud and silt with shallow, still puddles "
                "between them, with sharp details",
                "No open sea, no waves, no foam, no shore, no horizon, no people, no smears and no new scene in the lower part."),
    "air": ("each colour, swirl and glow that reaches the lower edge of the finished part flows on downwards past that edge without a break and slowly "
            "fades out further down, open and bottomless, with visible brushwork",
            "No straight edge or line where the finished part ends, no floor, no ground, no water surface, no new clouds, no horizon, no people, no smears and no new scene in the lower part."),
    "backdrop": ("the same flat background goes on with its pattern and texture in sharp detail, seen straight from the front",
                 "No floor, no ground, no horizon, no shadow of a table, no people, no smears and no new scene in the lower part."),
}
FLAT = {"depth", "air", "backdrop"}  # a floor would be wrong here

PARTS_SCHEMA = {
    "type": "object",
    "properties": {"things": {"type": "string"}, "answer": {"type": "string", "enum": ["body or animal", "only scenery"]}},
    "required": ["things", "answer"],
}
PARTS = """This is a strip of a painting.
- things: what one sees in it, in up to 20 words.
- answer: "body or animal" if a person, creature, animal, face, hand, leg, foot, shoe or boot is painted there, even a small or cut-off one, "only scenery" if it shows nothing but ground, rocks, plants, water, walls, sky, light or background."""


FLOOR_SCHEMA = {
    "type": "object",
    "properties": {"lowest_part": {"type": "string"}, "answer": {"type": "string", "enum": ["floor", "no floor"]}},
    "required": ["lowest_part", "answer"],
}
FLOOR = """This is the lower half of a painting. What does its lowest third show?
- lowest_part: what one sees there, in up to 15 words.
- answer: "floor" if it is a level floor, paving, road, soil or rocky ground on which one could stand, "no floor" if it is a depth, cliff, wall, sky, clouds, mist, light, water, darkness or a flat background."""
