"""Export the paper figures and matching editable Excalidraw diagrams."""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as DrawingPath

INK = "#182c40"
MUTED = "#496078"
OUTLINE = "#bccbd8"
BLUE = "#275a8a"
TEAL = "#087e74"
AMBER = "#9b4d25"
PALE_BLUE = "#eaf2fa"
PALE_TEAL = "#e6f5f0"
PALE_AMBER = "#fff2e6"


@dataclass
class Diagram:
    name: str
    width: int
    height: int
    elements: list = field(default_factory=list)

    def text(self, x, y, label, *, size=24, color=INK, align="left", bold=False):
        self.elements.append(("text", x, y, label, size, color, align, bold))

    def rectangle(self, x, y, w, h, fill, stroke=OUTLINE, radius=11):
        self.elements.append(("rectangle", x, y, w, h, fill, stroke, radius))

    def node(self, x, y, w, h, title, detail, *, fill="#ffffff", color=BLUE):
        self.rectangle(x, y, w, h, fill)
        self.text(x + 15, y + 13, title, color=color, size=23, bold=True)
        self.text(x + 15, y + 44, detail, color=MUTED, size=19)

    def arrow(self, *points, color=BLUE, thickness=2.4, head=True):
        self.elements.append(("arrow", points, color, thickness, head))

    def circle(self, x, y, radius, color, fill="transparent"):
        self.elements.append(("ellipse", x, y, radius, color, fill))

    def figure(self):
        figure = plt.figure(
            figsize=(self.width / 112, self.height / 112), facecolor="white"
        )
        axes = figure.add_axes((0, 0, 1, 1))
        axes.set(xlim=(0, self.width), ylim=(self.height, 0), aspect="equal")
        axes.axis("off")
        for item in self.elements:
            kind, *props = item
            if kind == "rectangle":
                x, y, w, h, fill, stroke, radius = props
                axes.add_patch(
                    FancyBboxPatch(
                        (x, y),
                        w,
                        h,
                        boxstyle=f"round,pad=0,rounding_size={radius}",
                        facecolor=fill,
                        edgecolor=stroke,
                        linewidth=0.85,
                    )
                )
            elif kind == "text":
                x, y, label, size, color, align, bold = props
                axes.text(
                    x,
                    y,
                    label,
                    fontsize=size * 72 / 112,
                    color=color,
                    horizontalalignment=align,
                    verticalalignment="top",
                    weight="semibold" if bold else "regular",
                    linespacing=1.26,
                )
            elif kind == "ellipse":
                x, y, radius, color, fill = props
                axes.add_patch(
                    Circle(
                        (x, y),
                        radius,
                        edgecolor=color,
                        facecolor="none" if fill == "transparent" else fill,
                        linewidth=1.7,
                    )
                )
            else:
                points, color, thickness, head = props
                drawing = DrawingPath(
                    points,
                    [DrawingPath.MOVETO, *([DrawingPath.LINETO] * (len(points) - 1))],
                )
                axes.add_patch(
                    FancyArrowPatch(
                        path=drawing,
                        arrowstyle="-|>" if head else "-",
                        color=color,
                        mutation_scale=11,
                        linewidth=thickness * 72 / 112,
                        capstyle="round",
                        joinstyle="round",
                    )
                )
        return figure

    def excalidraw(self):
        elements = []
        for index, item in enumerate(self.elements):
            kind, *props = item
            element = {
                "id": f"item-{index:03d}",
                "type": kind,
                "angle": 0,
                "strokeStyle": "solid",
                "roughness": 0,
                "opacity": 100,
                "fillStyle": "solid",
                "strokeWidth": 2,
                "backgroundColor": "transparent",
                "groupIds": [],
                "frameId": None,
                "roundness": None,
                "seed": index + 601,
                "version": 1,
                "versionNonce": index + 1101,
                "isDeleted": False,
                "boundElements": [],
                "updated": 0,
                "link": None,
                "locked": False,
            }
            if kind == "rectangle":
                x, y, w, h, fill, stroke, radius = props
                element.update(
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    strokeColor=stroke,
                    backgroundColor=fill,
                    roundness={"type": 3, "value": radius},
                )
            elif kind == "ellipse":
                x, y, radius, stroke, fill = props
                element.update(
                    x=x - radius,
                    y=y - radius,
                    width=radius * 2,
                    height=radius * 2,
                    strokeColor=stroke,
                    backgroundColor=fill,
                )
            elif kind == "text":
                x, y, label, size, color, align, _ = props
                lines = label.splitlines()
                width = max(len(line) for line in lines) * size * 0.58
                element.update(
                    x=x - width / 2 if align == "center" else x,
                    y=y,
                    width=width,
                    height=len(lines) * size * 1.25,
                    strokeColor=color,
                    text=label,
                    originalText=label,
                    fontSize=size,
                    fontFamily=2,
                    textAlign=align,
                    verticalAlign="top",
                    lineHeight=1.25,
                    containerId=None,
                    autoResize=True,
                )
            else:
                points, color, thickness, head = props
                x, y = points[0]
                w, h = np.ptp(points, axis=0)
                element.update(
                    type="arrow" if head else "line",
                    x=float(x),
                    y=float(y),
                    width=float(w),
                    height=float(h),
                    points=[[float(px - x), float(py - y)] for px, py in points],
                    strokeColor=color,
                    strokeWidth=thickness,
                    startBinding=None,
                    endBinding=None,
                    startArrowhead=None,
                    endArrowhead="arrow" if head else None,
                    lastCommittedPoint=None,
                    elbowed=False,
                )
            elements.append(element)
        return {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": elements,
            "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
            "files": {},
        }


def architecture():
    d = Diagram("control-architecture", 1120, 534)
    for y, h, label, color in (
        (18, 130, "Offline calibration", BLUE),
        (165, 125, "At reset", BLUE),
        (309, 208, "At each command tick", TEAL),
    ):
        d.rectangle(16, y, 1088, h, "#f6f9fc", "#e2eaf1")
        d.text(37, y + 12, label, size=19, color=color, bold=True)
    d.node(38, 58, 260, 71, "Demonstrations", "Actions and outcomes")
    d.node(353, 58, 273, 71, "Native simulation", "Replay and label events")
    d.node(
        681,
        58,
        361,
        71,
        "Frozen motion bank",
        "Validated motions and parameters",
        fill=PALE_BLUE,
    )
    d.arrow((298, 94), (353, 94))
    d.arrow((626, 94), (681, 94))
    d.node(38, 204, 260, 67, "Observe the scene", "Reset poses or RGB")
    d.node(353, 204, 273, 67, "Select and retune", "Choose timing and frames")
    d.node(
        681,
        204,
        361,
        67,
        "Reference",
        "Planned joints q̂ₜ and command u⁰ₜ",
        fill=PALE_BLUE,
    )
    d.arrow((298, 238), (353, 238))
    d.arrow((626, 238), (681, 238))
    d.arrow((844, 129), (844, 153), (490, 153), (490, 204))
    d.node(38, 363, 260, 73, "Read the hand", "Joints qₜ, contacts kₜ", color=TEAL)
    d.node(
        353,
        363,
        273,
        73,
        "Track or recover",
        "Bound the actuator target",
        color=TEAL,
        fill=PALE_TEAL,
    )
    d.node(830, 363, 212, 73, "Native physics", "Hand and object", color=TEAL)
    d.arrow((298, 399), (353, 399), color=TEAL)
    d.arrow((626, 399), (830, 399), color=TEAL)
    d.text(728, 370, "Actuator target uₜ", size=19, color=TEAL, align="center")
    d.arrow((844, 271), (844, 301), (490, 301), (490, 363), color=TEAL)
    d.arrow((937, 436), (937, 480), (163, 480), (163, 436), color=TEAL)
    d.text(
        549,
        485,
        "New joint and contact measurements",
        size=19,
        color=TEAL,
        align="center",
    )
    return d


def switch():
    d = Diagram("control-recovery", 1120, 375)
    d.rectangle(23, 51, 253, 122, PALE_TEAL)
    d.text(39, 65, "Track the motion", color=TEAL, bold=True)
    d.text(39, 106, "Bounded correction to\nplanned joint targets", size=21)
    d.rectangle(330, 22, 429, 181, "#f6f9fc")
    d.text(350, 39, "Loss persists for two ticks", color=INK, bold=True)
    d.text(
        350,
        80,
        "At least two expected contacting digits\nZero measured contacting digits\nPosition error above 12 mm\nPen height above 100 mm",
        size=20,
        color=MUTED,
    )
    d.rectangle(810, 51, 286, 122, PALE_AMBER)
    d.text(828, 65, "Recover", color=AMBER, bold=True)
    d.text(828, 106, "Forecast five commands\n20 ms each, choose one", size=21)
    d.arrow((276, 111), (330, 111), color=TEAL)
    d.arrow((759, 111), (810, 111), color=AMBER)
    d.arrow((906, 173), (906, 265), (150, 265), (150, 173), color=TEAL)
    d.text(
        528,
        226,
        "At least two contacting digits for three ticks",
        size=21,
        color=TEAL,
        align="center",
    )
    d.arrow((984, 173), (984, 299), color=AMBER)
    d.text(
        919, 311, "Return to tracking below 75 mm", size=19, color=AMBER, align="center"
    )
    return d


def spin():
    d = Diagram("pen-spin-measure", 1120, 395)
    d.rectangle(16, 20, 518, 357, "#f6f9fc", "#dae6ef")
    d.text(36, 38, "Viewed in the palm frame", size=21, color=BLUE, bold=True)
    d.arrow((66, 258), (477, 258), color=OUTLINE, thickness=2)
    d.arrow((225, 347), (225, 83), color=OUTLINE, thickness=2)
    d.text(475, 272, "e₁", size=23, color=MUTED)
    d.text(198, 84, "e₂", size=23, color=MUTED)
    start = np.array([225, 258])
    gap = np.deg2rad(np.array([18, 74]))
    one, two = [np.array([np.cos(a), -np.sin(a)]) for a in gap]
    d.arrow(tuple(start), tuple(start + 139 * one), color=BLUE)
    d.arrow(tuple(start), tuple(start + 160 * two), color=TEAL)
    arc = [
        tuple(start + 73 * np.array([np.cos(a), -np.sin(a)]))
        for a in np.linspace(*gap, 18)
    ]
    d.arrow(*arc, color=AMBER)
    d.text(292, 179, "Δφₖ", size=25, color=AMBER, bold=True)
    d.text(370, 218, "rₖ₋₁", size=24, color=BLUE)
    d.text(279, 92, "rₖ", size=25, color=TEAL)
    d.circle(225, 258, 12, BLUE, "#f6f9fc")
    d.circle(225, 258, 4, BLUE, BLUE)
    d.text(44, 319, "n points out of the plane", size=18, color=MUTED)
    d.node(
        562,
        23,
        528,
        79,
        "Order the pen tips",
        "Bottom to top gives a directed axis dₖ",
        fill=PALE_BLUE,
    )
    d.node(
        562,
        125,
        528,
        79,
        "Remove palm motion",
        "Rotate dₖ into the palm frame and project to get rₖ",
        fill=PALE_TEAL,
        color=TEAL,
    )
    d.node(
        562,
        227,
        528,
        79,
        "Add signed angle increments",
        "One turn takes 2π retained radians",
        fill=PALE_AMBER,
        color=AMBER,
    )
    d.arrow((825, 102), (825, 125), color=TEAL)
    d.arrow((825, 204), (825, 227), color=AMBER)
    d.text(
        576,
        325,
        "Long gaps or outside contact end the interval.",
        size=20,
        color=MUTED,
    )
    return d


def paced():
    d = Diagram("control-paced-recovery", 1110, 332)
    release = 764
    d.text(222, 20, "Snapshot at tick t", size=22, bold=True)
    d.text(release, 20, "Release at tick t + L", size=22, color=TEAL, bold=True)
    d.text(28, 88, "Actuator clock", size=22, bold=True)
    d.text(28, 117, "Every 10 ms", size=19, color=MUTED)
    d.rectangle(222, 61, release - 222, 74, PALE_BLUE)
    d.rectangle(release, 61, 317, 74, PALE_TEAL)
    d.text(240, 74, "Buffered commands execute", size=21, color=BLUE, bold=True)
    d.text(784, 74, "Accepted update", size=21, color=TEAL, bold=True)
    for x in np.linspace(242, 744, 9):
        d.arrow((float(x), 109), (float(x), 120), color=BLUE, thickness=1.4, head=False)
    for x in np.linspace(787, 1058, 5):
        d.arrow((float(x), 109), (float(x), 120), color=TEAL, thickness=1.4, head=False)
    d.arrow((release, 50), (release, 263), color=TEAL, thickness=1.5, head=False)

    d.text(28, 197, "Planner thread", size=22, bold=True)
    d.node(222, 170, 259, 79, "Predict state", "Advance queued inputs", fill=PALE_BLUE)
    d.arrow((485, 210), (508, 210), color=BLUE)
    d.node(
        512,
        170,
        219,
        79,
        "Check motions",
        "Offer updates early",
        fill=PALE_TEAL,
        color=TEAL,
    )
    d.arrow((730, 190), (752, 190), (752, 139), (772, 139), color=TEAL)
    d.node(
        787,
        170,
        294,
        79,
        "Late refinement",
        "Keep executing the queue",
        fill=PALE_AMBER,
        color=AMBER,
    )
    d.arrow((733, 226), (781, 226), color=AMBER)
    d.text(
        222,
        283,
        "The release lead L is four ticks for tracking and eight for recovery.",
        color=MUTED,
        size=20,
    )
    return d


def main():
    diagrams = (architecture(), switch(), spin(), paced())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=tuple(diagram.name for diagram in diagrams))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    documentation = root / "docs" / "figures"
    paper = root / "paper" / "figures"
    documentation.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "path"}
    ):
        for diagram in diagrams:
            if args.only is not None and args.only != diagram.name:
                continue
            figure = diagram.figure()
            figure.savefig(documentation / f"{diagram.name}.svg")
            figure.savefig(paper / f"{diagram.name}.pdf")
            plt.close(figure)
            (documentation / f"{diagram.name}.excalidraw").write_text(
                json.dumps(diagram.excalidraw(), ensure_ascii=False, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
