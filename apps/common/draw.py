"""On-screen-display helpers on top of pyservicemaker.osd.

Two different structures draw text — and their field names DIFFER:

    obj.text_params  -> raw osd.TextParams   (.font_params / .set_bg_clr / .text_bg_clr)
    osd.Text()       -> friendly wrapper     (.font        / .set_bg_color / .bg_color)

and one display meta holds at most 16 texts, 16 lines, 16 rects, 16 circles
(MAX_ELEMENTS_IN_DISPLAY_META). add_text/add_line return nothing and SILENTLY
drop the 17th element — `Overlay` below chunks automatically.
"""

from pyservicemaker import osd

# 20 well-separated colours (tab20-like), RGB 0..1
_PALETTE = [
    (0.12, 0.47, 0.71), (1.00, 0.50, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16),
    (0.58, 0.40, 0.74), (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.50, 0.50, 0.50),
    (0.74, 0.74, 0.13), (0.09, 0.75, 0.81), (0.68, 0.78, 0.91), (1.00, 0.73, 0.47),
    (0.60, 0.87, 0.54), (1.00, 0.60, 0.59), (0.77, 0.69, 0.84), (0.77, 0.61, 0.58),
    (0.97, 0.71, 0.82), (0.78, 0.78, 0.78), (0.86, 0.86, 0.55), (0.62, 0.85, 0.90),
]
WHITE = (1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0)


def color(rgb, alpha: float = 1.0) -> osd.Color:
    return osd.Color(rgb[0], rgb[1], rgb[2], alpha)


def color_for(index: int, alpha: float = 1.0) -> osd.Color:
    """Stable colour per class id / track id."""
    return color(_PALETTE[int(index) % len(_PALETTE)], alpha)


def style_box(obj, index: int, width: int = 2) -> None:
    """Colour an object's bounding box (nvdsosd draws obj.rect_params)."""
    rp = obj.rect_params
    rp.border_width = width
    rp.border_color = color_for(index)
    obj.rect_params = rp


def set_label(obj, text: str, index: int = 0, size: int = 12) -> None:
    """Set the text nvdsosd prints above an object's box.

    obj.text_params is a raw osd.TextParams: read -> modify -> assign back.
    """
    tp = obj.text_params
    tp.display_text = text
    tp.x_offset = max(0, int(obj.rect_params.left))
    tp.y_offset = max(0, int(obj.rect_params.top) - size - 8)
    fp = tp.font_params
    fp.name = osd.FontFamily.Serif
    fp.size = size
    fp.color = color(WHITE)
    tp.font_params = fp
    tp.set_bg_clr = True
    tp.text_bg_clr = color_for(index, 0.8)
    obj.text_params = tp


class Overlay:
    """Collect texts/lines/circles for ONE frame, then attach them in one go.

        ov = Overlay(batch_meta, frame_meta)
        ov.text("hello", 10, 10)
        for p, q in segments: ov.line(p, q, color_for(track_id))
        ov.commit()                       # frame_meta.append(display_meta) x N
    """

    LIMIT = 16

    def __init__(self, batch_meta, frame_meta):
        self._batch_meta = batch_meta
        self._frame_meta = frame_meta
        self._metas = []                  # list of [display_meta, {kind: count}]

    def _slot(self, kind: str):
        for meta, used in self._metas:
            if used.get(kind, 0) < self.LIMIT:
                used[kind] = used.get(kind, 0) + 1
                return meta
        meta = self._batch_meta.acquire_display_meta()
        self._metas.append([meta, {kind: 1}])
        return meta

    def text(self, s: str, x: int, y: int, size: int = 14, fg=WHITE, bg=(0.0, 0.0, 0.0, 0.6)):
        t = osd.Text()
        t.display_text = s
        t.x_offset, t.y_offset = int(x), int(y)
        t.font.name = osd.FontFamily.Serif
        t.font.size = size
        t.font.color = color(fg)
        t.set_bg_color = bg is not None
        if bg is not None:
            t.bg_color = osd.Color(*bg)
        self._slot("text").add_text(t)

    def line(self, p, q, col: osd.Color, width: int = 3):
        ln = osd.Line()
        ln.x1, ln.y1 = int(p[0]), int(p[1])
        ln.x2, ln.y2 = int(q[0]), int(q[1])
        ln.width = width
        ln.color = col
        self._slot("line").add_line(ln)

    def circle(self, center, radius: int, col: osd.Color, width: int = 2):
        c = osd.Circle()
        c.xc, c.yc = int(center[0]), int(center[1])
        c.radius = int(radius)
        c.color = col
        c.width = width
        self._slot("circle").add_circle(c)

    def commit(self):
        for meta, _ in self._metas:
            self._frame_meta.append(meta)
        self._metas.clear()
