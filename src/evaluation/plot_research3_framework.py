#!/usr/bin/env python3
"""Draw the Study 3 closed loop as a checked 300 dpi PNG and two vector figures."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.ft2font import FT2Font
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve

OUT = Path(__file__).resolve().parents[2] / "runs/evaluation/20261214-research3-paper-figs"
FLIGHT = OUT.parents[1] / "flight/20261214-research3-12target-e2e-ab"
CAPTURES = FLIGHT / "harbor_upgraded_e2e/captures/Vessel_027/direct"
INK, GREY, LINE = "#142F39", "#4F6972", "#BDD1D3"
SEA, MINT, LIGHT = "#007E80", "#84D9CA", "#E1F5F1"
AMBER, GOLD = "#C66019", "#FFBE53"
W, H = 1080, 756


def fonts():
    """Resolve the actual files so a missing CJK font cannot silently become tofu."""
    for reg, bold in [
        ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ("/mnt/c/Windows/Fonts/simhei.ttf", "/mnt/c/Windows/Fonts/simhei.ttf"),
    ]:
        if Path(reg).is_file() and Path(bold).is_file():
            return [fm.FontProperties(fname=path) for path in (reg, bold)]
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei"):
        try:
            return [fm.FontProperties(fname=fm.findfont(
                fm.FontProperties(family=family, weight=w), fallback_to_default=False
            )) for w in ("normal", "bold")]
        except ValueError:
            continue
    raise RuntimeError("A Chinese font is required, e.g. Noto Sans CJK SC.")


def main():
    face = fonts()
    glyphs = [FT2Font(f.get_file()).get_charmap() for f in face]
    matplotlib.rcParams.update({"mathtext.fontset": "stix", "svg.fonttype": "path",
                                "pdf.fonttype": 42, "svg.hashsalt": "research3"})
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    labels, routes = [], []

    def text(x, y, s, size=17, color=INK, bold=False, align="center"):
        for ch in "".join(s.split("$")[::2]):
            if ord(ch) not in glyphs[bold]:
                raise ValueError(f"Missing glyph {ch!r} in {face[bold].get_file()}")
        obj = ax.text(x, y, s, fontsize=size, fontproperties=face[bold],
                      ha=align, va="center", color=color, zorder=12)
        labels.append(obj)

    def poly(points, fill, edge="none", lw=1, alpha=1):
        ax.add_patch(Polygon(points, facecolor=fill, edgecolor=edge,
                             lw=lw, alpha=alpha, joinstyle="round", zorder=3))

    def line(*points, c=GREY, lw=1.5, dash="-", alpha=1):
        ax.plot(*zip(*points), color=c, lw=lw, linestyle=dash, alpha=alpha,
                solid_capstyle="round", solid_joinstyle="round", zorder=3)

    def oval(x, y, w, h, fill, edge="none", lw=1, angle=0, alpha=1):
        ax.add_patch(Ellipse((x, y), w, h, angle=angle, facecolor=fill,
                             edgecolor=edge, lw=lw, alpha=alpha, zorder=3))

    def arrow(*points, c=INK, lw=2, head=14, dash="-", check=True):
        if check:
            routes.append(points)
        ax.add_patch(FancyArrowPatch(path=Curve(points), arrowstyle="-|>",
                                     mutation_scale=head, lw=lw, color=c, ls=dash,
                                     capstyle="round", joinstyle="round", zorder=5))

    def rect(x, y, w, h, color, edge="none", lw=1):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=edge, lw=lw, zorder=3))

    def frame(x, file, width, center, selection=None):
        """Display a viewport on an original UE frame, with the recorded ROI in pixel coordinates."""
        rgb = np.asarray(Image.open(CAPTURES / file))
        scale = 290 / width
        cx, cy = center
        left, top = x + 145 - cx * scale, 90 - cy * scale
        bottom, right = top + rgb.shape[0]*scale, left + rgb.shape[1]*scale
        if left > x or top > 12 or bottom < 168 or right < x+290:
            raise ValueError("Image viewport outside frame")
        photo = ax.imshow(rgb, extent=(left, right, bottom, top), aspect="auto",
                          origin="upper", interpolation="lanczos", zorder=1)
        clip = FancyBboxPatch((x, 12), 290, 156, boxstyle="round,pad=0,rounding_size=6",
                             fc="none", ec="none", transform=ax.transData)
        photo.set_clip_path(clip)
        if selection:
            folder, key = selection
            data = json.loads((CAPTURES / folder / "selector_metadata.json").read_text())
            x1, y1, x2, y2 = data[key]
            a, b = left + x1*scale, top + y1*scale
            width, height = (x2-x1)*scale, (y2-y1)*scale
            rect(a, b, width, height, "none", INK, 2.4)
            rect(a, b, width, height, "none", GOLD, 1.6)
            for u, sign_x in ((a, 1), (a+width, -1)):
                for v, sign_y in ((b, 1), (b+height, -1)):
                    line((u+9*sign_x, v), (u, v), (u, v+9*sign_y), c=GOLD, lw=3.1)

    def drone(x, y, k, flip=1):
        """Oblique view of the quadrotor with a downward-looking RGB-D gimbal."""
        def p(a, b):
            return x + flip*k*a, y + k*b

        def shell(coords, fill, edge="none", lw=0.8):
            poly([p(*v) for v in coords], fill, edge, lw*k)

        def disk(a, b, w, h, fill, edge="none", lw=1):
            oval(*p(a, b), w*k, h*k, fill, edge, lw*k)

        def strut(pts, col, width):
            line(*[p(*pt) for pt in pts], c=col, lw=width*k)

        for u in [-18, 16]:
            strut([(u, 4), (u-5, 23), (u+6, 21)], INK, 3)
        for a, b in [(-39, -20), (56, -12), (-59, 0), (36, 8)]:
            sign = np.sign(a)
            strut([(3*sign, 0), (a, b)], INK, 7)
            strut([(3*sign, -2), (a, b-2)], "#8DA8AF", 2.4)
            shell([(a-7, b-10), (a+7, b-10), (a+6, b+3), (a-5, b+3)], INK)
            disk(a, b-10, 14, 5.5, "#647C88")
            disk(a, b-13, 57, 10, "#D9E7EA", "#76959E", .85)
            strut([(a-24, b-14), (a+24, b-12)], "#405864", 1.75)
            disk(a, b-14, 8, 4, INK)
            strut([(a-3, b-4), (a+3, b-4)], MINT, 1.8)
        shell([(-30,-8), (-13,-15), (20,-12), (32,-4), (24,9),
               (-3,12), (-27,3)], "#425C68", INK, 1.3)
        shell([(-30,-8), (-12,-16), (16,-15), (32,-5), (9,1)], "#F4FAFC", INK, 1)
        shell([(-30,-8), (9,1), (7,7), (-23,0)], "#B3C9D0")
        shell([(9,1), (32,-5), (23,5), (7,7)], "#6E8B94")
        shell([(-8,-14), (0,-15), (17,-5), (10,-4)], SEA)
        strut([(18, 7), (19, 14)], INK, 6)
        disk(21, 17, 19, 15, "#425865", INK)
        disk(25, 18, 12, 12, INK, "white", 1.1)
        disk(25, 18, 6, 6, SEA)
        disk(26, 17, 2.8, 2.8, "white")

    # One flight and one target throughout. No synthesized bounding boxes.
    frame(57, "round1_far.jpg", 840, (970, 552),
          ("selector_round1", "whole_target_bbox_xyxy"))
    frame(395, "selector_midrange/midrange_rgb.jpg", 835, (925, 765),
          ("selector_midrange", "damage_bbox_xyxy"))
    frame(733, "round2_close.jpg", 1920, (960, 540))
    for x in (354, 692):
        arrow((x, 90), (x+34, 90), c=SEA, lw=2.8, head=17)
    for x, title in [(202, "远距整目标匹配"), (540, "中距受损部位交接"), (878, "近距部位观测")]:
        text(x, 192, title, 20, bold=True)

    # The two branches consume the same frame and its timestamps.
    line((540, 211), (540, 229), c=INK, lw=1.9)
    for x in (285, 795):
        arrow((540, 229), (x, 229), (x, 249), lw=1.9)
    oval(540, 229, 7, 7, INK)
    line((540, 270), (540, 518), c=LINE, lw=1)
    text(285, 270, r"支柱 1    斜视有效观测域 $\mathcal{D}_{\mathrm{obs}}$", 21, SEA, True)
    text(795, 270, "支柱 2    视觉延迟与风扰补偿", 21, SEA, True)

    # Projective geometry. A translucent cross section shows the retained viewing envelope.
    def facade():
        poly([(308, 460), (440, 432), (516, 458), (382, 493)], "#EEF4F4")
        poly([(363, 342), (454, 324), (500, 343), (409, 364)], "#F1F7F8", GREY)
        poly([(454, 324), (500, 343), (500, 452), (454, 469)], "#AFC6CB", GREY)
        poly([(363, 342), (454, 324), (454, 469), (363, 489)], "#DBE7E9", GREY)
        for i in range(4):
            for j in range(4):
                u = 370 + i*21
                v = 354 + j*32 - i*4.3
                poly([(u,v), (u+14,v-3), (u+14,v+14), (u,v+17)], "#829FA8")
                line((u,v+17), (u+14,v+14), c="white", lw=1.5)
            for j in range(2):
                u = 460+j*19
                v = 344+i*28+j*7
                poly([(u,v), (u+13,v+5), (u+13,v+18), (u,v+13)], "#637F89")
        eye = (147, 349)
        roi = [(372,375),(443,360),(443,434),(372,449)]
        poly(roi, GOLD, alpha=.52)
        poly(roi, "none", AMBER, 2)
        poly([eye, roi[1], roi[2], roi[3]], MINT, alpha=.28)
        for i in range(4):
            line(eye, roi[i], c=SEA, lw=1.1, alpha=.70)
        for scale, fill, alpha in ((.45, MINT, .33), (.76, MINT, .70)):
            section = [tuple(np.array(eye) + scale*(np.array(pt)-eye)) for pt in roi]
            poly(section, fill, SEA, 1.5, alpha)
        line(eye, (407,405), c=SEA, lw=1.7, dash=(0,(4,3)))
        oval(407, 405, 9, 9, AMBER, "white", 1.5)
        drone(125, 333, .83)
        text(397, 303, "RGB-D 竖直立面辨识", 16.5, INK, True)
        text(261, 332, r"$\Delta Z_y$", 20, AMBER)
        line((282,332),(300,332),(372,375), c=AMBER, lw=1.2)
        oval(372,375,6,6,AMBER)
        # The feasible interval on the viewing axis is a schematic, not metric data.
        line((89,443), (344,443), c=LINE, lw=2)
        line((174,443), (294,443), c=SEA, lw=6)
        for u in (174,294):
            line((u,435), (u,451), c=SEA, lw=2)
        poly([(235,431), (247,431), (241,441)], AMBER)
        text(235, 467, "停距相容性投影", 17, SEA, True)
        text(285, 515, "轴解耦区域 FOV-CBF", 19, INK, True)

    def compensation():
        # Both the prediction and the innovation are placed on the capture-time line.
        for x in (710, 970):
            line((x,328), (x,456), c=LINE, dash=(0,(3,3)))
        line((710,328),(970,328), c=GREY, lw=1)
        for x in (710, 970):
            line((x,322),(x,334), c=GREY)
        text(840, 307, r"视觉延迟 $\tau_k$", 16.5, GREY)
        text(694, 475, r"采图 $t_I$", 16, GREY)
        text(970, 475, r"控制 $t_k$", 16, GREY)
        line((579,454), (1016,454), c=LINE, lw=1.2)
        arrow((1002,454), (1021,454), c=GREY, lw=1.25, head=10)
        u = np.linspace(0,1,36)
        line(*zip(586+124*u, 436-17*u-14*u*u), c=GREY, lw=2, dash=(0,(3,3)))
        for v in (.1,.43,.72):
            oval(586+124*v, 436-17*v-14*v*v, 7, 7, "white", GREY, 1.3)
        line((710,354), (710,405), c=AMBER, dash=(0,(2,3)))
        line((704,348), (716,360), c=AMBER, lw=2.6)
        line((704,360), (716,348), c=AMBER, lw=2.6)
        text(634, 354, "野值拒收", 16, AMBER)
        text(634, 382, "Huber 门控", 16, INK, True)
        # Midpoint integration over motion history.
        def point(t):
            return 710+260*t, 405-47*t+16*np.sin(np.pi*1.45*t)
        line(*[point(t) for t in u], c=SEA, lw=3)
        for v in (0,.25,.5,.75,1):
            oval(*point(v), 10,10, SEA,"white",1.6)
        oval(*point(1), 20,20, "none", SEA, 1.5)
        arrow(point(.84), point(.96), c=SEA, head=14, lw=2.2)
        text(815, 357, r"$J_{\mathrm{fov}}$  ·  RK2 前推", 18, SEA, True)
        text(855, 431, "同时间戳新息检验", 15.5, GREY)
        line((777,429), (750,429), (714,411), c=GREY, lw=1.1)
        wind(616, 514, .86)
        text(809, 515, "自适应 DOB 风扰观测", 19, INK, True)

    def wind(x, y, s):
        for off, length, r, sign in [(-5, 31, 6, -1),(0,46,7,-1),(6,37,5,1)]:
            a = np.linspace(-np.pi/2, np.pi, 32)
            pts = [(x+s*(length+r*np.cos(t)), y+s*(off+sign*r*(1+np.sin(t)))) for t in a]
            line((x,y+s*off), *pts, c=SEA, lw=1.9*s)

    facade()
    compensation()


    # Two inputs meet in a single optimizer. The feedback loop remains outside the artwork.
    for x in (285, 795):
        line((x, 535), (x, 548), (540, 548), c=SEA, lw=2)
    arrow((540,548), (540,570), c=SEA)
    ax.add_patch(FancyBboxPatch((56,570), 720, 124, boxstyle="round,pad=0,rounding_size=8",
                                edgecolor="none", facecolor="#EFF6F5", zorder=1))

    def column(x, y, h):
        poly([(x-18,y-h),(x,y-h+9),(x,y+9),(x-18,y)], "#83ADA9", "white")
        poly([(x+18,y-h),(x,y-h+9),(x,y+9),(x+18,y)], "#386666", "white")
        poly([(x-18,y-h),(x,y-h+9),(x+18,y-h),(x,y-h-9)], "#B7D7D0", "white")

    column(105, 639, 36)
    column(134, 655, 49)
    column(99, 664, 24)
    line((76,620),(76,593),(155,593),(155,615), c=SEA, dash=(0,(3,3)))
    text(176, 606, "3D 避障与 6 s 盲区记忆", 17, align="left", bold=True)
    text(176, 652, "高度与执行约束", 17, align="left", bold=True)
    arrow((376,632),(407,632), c=SEA)
    # Contours of a weighted projection on a constrained velocity plane.
    poly([(416,664),(416,590),(492,590),(457,664)], "#CDEAE4")
    for rad in (13,27,43):
        oval(481,638,2*rad,1.27*rad,"none", "#7DA5AC", 1, -34)
    line((458,668),(498,586),c=SEA,lw=2)
    oval(493,645,9,9,AMBER)
    arrow((493,645),(473,635),c=AMBER,head=11,lw=1.6)
    oval(473,635,9,9,SEA,"white",1)
    text(649,610,"6 维严格凸 DOB-CBF-QP",18,INK,True)
    text(649,650,"Dual FISTA 求解",17,SEA,True)
    arrow((776,632),(861,632),c=SEA,lw=2.5,head=16)
    text(817,611,r"$\mathbf{u}_{\mathrm{safe}}$",20,SEA)
    drone(944, 629, .85, flip=-1)
    text(944, 680,"无人机执行",18,INK,True)
    arrow((944,698),(944,731),(22,731),(22,90),(57,90),c=GREY,lw=1.8)
    arrow((1022,629),(1057,629),(1057,515),(927,515),c=GREY,lw=1.8)
    text(991,537,"里程计",16,GREY)
    text(415,711,"RGB-D 图像与时间戳反馈",16,GREY)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    seen = []
    for obj in labels:
        bounds = obj.get_window_extent(renderer).transformed(ax.transData.inverted())
        if min(bounds.xmin, bounds.ymin, W-bounds.xmax, H-bounds.ymax) < 4:
            raise ValueError(f"Text outside layout: {obj.get_text()}")
        if any(bounds.overlaps(b) for b in seen):
            raise ValueError(f"Overlapping text: {obj.get_text()}")
        if any(Curve(path).intersects_bbox(bounds, filled=False) for path in routes):
            raise ValueError(f"Arrow overlaps {obj.get_text()}")
        seen.append(bounds)
    print(face[0].get_name(), len(labels), "labels checked")
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig0_research3_framework.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
