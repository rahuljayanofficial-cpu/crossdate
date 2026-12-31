"""Draws docs/pictures/lead.svg from the first table of README.tmpl.md, so that the picture and the table can't differ. build.py calls it."""
import re
from pathlib import Path

CHOSEN = {"13,400-14,400": "recipe chosen here", "16,300-17,400": "looked at for the recipe"}      # the two heights with a part in the choice: marked in the picture
GREY, BLUE, INK, SOFT, GRID = "#8c8c8c", "#257de0", "#191919", "#666666", "#e4e4e4"
ROW = re.compile(r"^\| (\d+,?\d*-\d+,?\d*) \| (\d+\.\d), (\d+\.\d) \| (\d+\.\d) \| \+", re.M)
TITLE = "Score on the organisers' hidden points (mean over the kinds of points), in %"
NOTES = ("Scroll 1 (PHercParis4), seven heights of about 1 cm each, 30,000 steps. None of these points goes into a fit.",
         "Kinds: arcs, hand-traced fibres, marks. The fibres alone at the step where they score highest (at z 12,400-13,400 at step 30,000).")


def svg(rows):
    width, left, right, top, high = 860, 156, 90, 92, 32
    end = top + high * len(rows)

    def x(v):
        return left + (width - left - right) * (v - 40) / 45

    def dot(v, y, colour):
        return f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="6.5" fill="{colour}" stroke="#ffffff" stroke-width="2"/>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {end + 79}" width="{width}" height="{end + 79}" role="img" aria-label="{TITLE}" font-family="system-ui,Segoe UI,Helvetica,Arial,sans-serif">',
        f'<rect width="{width}" height="{end + 79}" fill="#ffffff"/>',
        f'<text x="16" y="28" font-size="17" font-weight="600" fill="{INK}">{TITLE}</text>',
        f'<circle cx="22" cy="54" r="5.5" fill="{GREY}"/><text x="34" y="58.5" font-size="13" fill="{INK}">automatic fibres alone</text>',
        f'<circle cx="196" cy="54" r="5.5" fill="{BLUE}"/><text x="208" y="58.5" font-size="13" fill="{INK}">with Crossdate, two random starts</text>',
    ]
    for v in range(40, 86, 10):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 8}" y2="{end}" stroke="{GRID}"/><text x="{x(v):.1f}" y="{end + 18}" font-size="12" text-anchor="middle" fill="{SOFT}">{v}</text>')
    for i, (z, first, second, fibres) in enumerate(rows):
        y = top + high * (i + 0.5)
        out += [
            f"<g><title>z {z}: fibres alone {fibres}, Crossdate {first} and {second}</title>",
            f'<text x="{left - 20}" y="{y + 4.5:.1f}" font-size="13" text-anchor="end" fill="{INK}">z {z}</text>',
            f'<line x1="{x(fibres):.1f}" x2="{x(max(first, second)):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{BLUE}" stroke-opacity=".35" stroke-width="4"/>',
            dot(fibres, y, GREY), dot(first, y, BLUE), dot(second, y, BLUE),
            *([f'<text x="{x(fibres) - 14:.1f}" y="{y + 4.5:.1f}" font-size="12" text-anchor="end" fill="{SOFT}">{CHOSEN[z]}</text>'] if z in CHOSEN else []),
            f'<text x="{x(max(first, second)) + 13:.1f}" y="{y + 4.5:.1f}" font-size="13" fill="{INK}">{first}, {second}</text></g>',
        ]
    out += [f'<text x="16" y="{end + 46 + 17 * i}" font-size="12" fill="{SOFT}">{note}</text>' for i, note in enumerate(NOTES)]
    out += ["</svg>", ""]
    return "\n".join(out)


def draw(docs):
    text = (docs / "README.tmpl.md").read_text(encoding="utf-8")
    rows = [(z, float(a), float(b), float(c)) for z, a, b, c in ROW.findall(text)]
    assert len(rows) == 7, f"{len(rows)} heights found in the first table"
    (docs / "pictures" / "lead.svg").write_text(svg(rows), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent)
