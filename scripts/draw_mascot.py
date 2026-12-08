"""Draw Chitti, the little palm squirrel who helps at the village computer centre, as Telegram stickers.

    python scripts/draw_mascot.py            -> pingfarm/static/mascot/<mood>.webp (512 x 512, see-through background)

Our own drawing, made from simple shapes, so there is no picture licence to worry about.
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "pingfarm" / "static" / "mascot"
S = 3  # draw three times bigger, then shrink: smooth edges

FUR, BELLY, STRIPE, LINE = (196, 134, 78), (255, 236, 205), (255, 226, 160), (92, 56, 36)
EYE, PINK, WHITE = (50, 32, 26), (247, 150, 150), (255, 255, 255)
GREEN, BLUE, GOLD, SOIL = (88, 170, 80), (86, 160, 226), (247, 194, 60), (150, 100, 66)


def box(*xy):
    return [v * S for v in xy]


def oval(d, xy, fill, outline=LINE, width=6):
    d.ellipse(box(*xy), fill=fill, outline=outline, width=width * S if outline else 0)


def poly(d, points, fill, outline=LINE, width=6):
    pts = [(x * S, y * S) for x, y in points]
    d.polygon(pts, fill=fill)
    if outline:
        d.line(pts + pts[:1], fill=outline, width=width * S, joint="curve")


def line(d, points, fill=LINE, width=6):
    d.line([(x * S, y * S) for x, y in points], fill=fill, width=width * S, joint="curve")


def squirrel(d, wave=False, closed_eyes=False):
    # the big striped tail, curling up behind
    for cx, cy, r in ((372, 372, 62), (404, 306, 70), (408, 228, 72), (382, 160, 66), (334, 128, 52)):
        oval(d, (cx - r, cy - r, cx + r, cy + r), FUR)
    for cx, cy, r in ((372, 372, 56), (404, 306, 64), (408, 228, 66), (382, 160, 60), (334, 128, 46)):
        oval(d, (cx - r, cy - r, cx + r, cy + r), FUR, outline=None)
    line(d, [(372, 370), (410, 300), (410, 225), (378, 165), (336, 134)], STRIPE, 24)
    # ears
    for x in (122, 286):
        oval(d, (x, 52, x + 74, 140), FUR)
        oval(d, (x + 20, 74, x + 54, 126), PINK, outline=None)
    # body and belly
    oval(d, (134, 250, 350, 478), FUR)
    oval(d, (176, 296, 308, 462), BELLY, outline=None)
    # feet
    oval(d, (136, 440, 220, 488), FUR)
    oval(d, (262, 440, 346, 488), FUR)
    # head
    oval(d, (104, 84, 380, 324), FUR)
    for dx, w in ((0, 18), (-44, 12), (44, 12)):  # the three stripes
        line(d, [(242 + dx, 92 if dx == 0 else 102), (242 + dx * 0.8, 146)], STRIPE, w)
    oval(d, (158, 226, 326, 316), BELLY, outline=None)
    # eyes
    for x in (176, 274):
        if closed_eyes:
            d.arc(box(x - 4, 176, x + 42, 216), 200, 340, fill=EYE, width=8 * S)
        else:
            oval(d, (x, 166, x + 40, 218), EYE, outline=None)
            oval(d, (x + 20, 174, x + 34, 190), WHITE, outline=None)
            oval(d, (x + 8, 200, x + 16, 208), WHITE, outline=None)
    for x in (128, 316):
        oval(d, (x, 222, x + 40, 248), PINK, outline=None)
    # nose and smile
    oval(d, (228, 228, 256, 248), EYE, outline=None)
    d.arc(box(210, 232, 242, 272), 20, 160, fill=LINE, width=6 * S)
    d.arc(box(242, 232, 274, 272), 20, 160, fill=LINE, width=6 * S)
    poly(d, [(232, 270), (252, 270), (250, 290), (234, 290)], WHITE, width=4)
    # paws
    if wave:
        oval(d, (74, 214, 138, 278), FUR)
        line(d, [(170, 330), (116, 270)], LINE, 34)
        line(d, [(170, 330), (116, 270)], FUR, 24)
        oval(d, (74, 220, 136, 280), FUR)
        for a in ((52, 214, 66, 232), (66, 190, 86, 206), (100, 178, 106, 200)):
            line(d, [a[:2], a[2:]], GOLD, 8)
    else:
        oval(d, (146, 322, 204, 372), FUR)
    oval(d, (280, 322, 338, 372), FUR)


def seedling(d):
    poly(d, [(180, 386), (304, 386), (286, 456), (198, 456)], SOIL)
    line(d, [(242, 386), (242, 322)], GREEN, 12)
    poly(d, [(242, 340), (196, 326), (182, 288), (230, 298)], GREEN, width=5)
    poly(d, [(242, 328), (282, 306), (312, 270), (256, 280)], GREEN, width=5)


def watering_can(d):
    d.arc(box(214, 300, 296, 380), 180, 360, fill=LINE, width=14 * S)
    poly(d, [(196, 340), (306, 340), (296, 430), (206, 430)], BLUE)
    poly(d, [(204, 372), (112, 330), (104, 352), (206, 406)], BLUE)
    for x, y in ((92, 368), (112, 392), (82, 406), (104, 432)):
        poly(d, [(x, y - 16), (x + 9, y), (x, y + 9), (x - 9, y)], BLUE, width=3)


def magnifier(d):
    line(d, [(244, 384), (312, 452)], LINE, 32)
    oval(d, (150, 294, 262, 406), (214, 240, 255), width=14)
    poly(d, [(176, 366), (204, 316), (240, 342), (222, 380)], GREEN, width=4)
    oval(d, (200, 346, 216, 362), SOIL, outline=None)


def coins(d):
    for x, y in ((160, 404), (222, 420), (264, 390), (200, 372)):
        oval(d, (x, y, x + 64, y + 50), GOLD)
        line(d, [(x + 22, y + 16), (x + 42, y + 16)], LINE, 5)
        line(d, [(x + 22, y + 24), (x + 42, y + 24)], LINE, 5)
        line(d, [(x + 28, y + 16), (x + 40, y + 38)], LINE, 5)


def heart(d):
    oval(d, (182, 330, 246, 394), PINK, outline=None)
    oval(d, (238, 330, 302, 394), PINK, outline=None)
    poly(d, [(184, 372), (300, 372), (242, 436)], PINK, outline=None)


MOODS = {
    "hello": ({"wave": True}, None),
    "soil": ({}, seedling),
    "water": ({}, watering_can),
    "doctor": ({}, magnifier),
    "money": ({"closed_eyes": True}, coins),
    "bye": ({"wave": True, "closed_eyes": True}, heart),
}


def draw(mood: str) -> Image.Image:
    options, prop = MOODS[mood]
    image = Image.new("RGBA", (512 * S, 512 * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    squirrel(d, **options)
    if prop:
        prop(d)
        for x in ((146, 196) if mood != "water" else (166,)):
            oval(d, (x, 380, x + 52, 424), FUR)  # a paw holding it
        oval(d, (286, 376, 338, 420), FUR)
    return image.resize((512, 512), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mood in MOODS:
        draw(mood).save(OUT / f"{mood}.webp", "WEBP", quality=90, method=6)
    sheet = Image.new("RGB", (1536, 1024), (255, 255, 255))
    for i, mood in enumerate(MOODS):
        picture = draw(mood)
        sheet.paste(picture, ((i % 3) * 512, (i // 3) * 512), picture)
    sheet.resize((768, 512), Image.LANCZOS).save(OUT / "all.png")
    print("saved", len(MOODS), "stickers to", OUT)


if __name__ == "__main__":
    main()
