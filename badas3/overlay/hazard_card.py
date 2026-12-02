"""The hazard card: what the picture shows while an overlay pauses to explain a hazard.

An API or a viewer that narrates hazards (a description from the reasoning model, optionally spoken)
freezes the picture and draws over it. This is that drawing in the Empiric Earth language, so the
pause looks like the rest of the overlay: the picture dims a little, the hazard box is a hairline
rectangle with a grey tab, and the reasoning sits in an evidence card at the foot of the picture,
Action in Geist Medium, Reasoning in Geist, the word being spoken in Fired Earth, the risk as the
card's equation.

The interface is the one the BADAS-2.0 renderer exposes, so a narration pass can use either:

    HazardCard(style).draw_hazard_freeze(frame_bgr, prediction, chars_visible=None, active_word_idx=None)

`frame_bgr` is the picture (any size); `prediction` carries `description`, `bboxes` in the model's
256 grid over the picture, and `probability`. `chars_visible` reveals the description gradually (a
silent pause), `active_word_idx` highlights the word being spoken (a spoken one); both count over the
whitespace-split words of the description in order, Action line first.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .draw import FIRED_EARTH, OBSIDIAN, OverlayStyle, Text, hairline, mix

_LINE_HEAD = re.compile(r"^(Action|Reasoning)\s*:\s*", re.I)


def _sanitize(text: str) -> str:
    return (text.replace("—", ", ").replace("–", "-").replace("’", "'").replace("‘", "'")
            .replace("“", '"').replace("”", '"'))


def split_lines(description: str) -> List[Tuple[str, str]]:
    """[(head, body)] per paragraph: ("Action", "brake immediately"), ("Reasoning", "..."). A paragraph
    without a head gets an empty one."""
    out = []
    for para in _sanitize(description or "").split("\n"):
        para = para.strip()
        if not para:
            continue
        m = _LINE_HEAD.match(para)
        out.append((m.group(1).capitalize(), para[m.end():].strip()) if m else ("", para))
    return out


def wrap(words: Sequence[str], width_px: float, measure) -> List[List[int]]:
    """Greedy line breaks over word indices; `measure(text) -> px`."""
    lines: List[List[int]] = [[]]
    for i, w in enumerate(words):
        cand = " ".join(words[j] for j in lines[-1] + [i])
        if lines[-1] and measure(cand) > width_px:
            lines.append([i])
        else:
            lines[-1].append(i)
    return lines


class HazardCard:
    """Draws the pause over a picture, in the overlay's own language."""

    def __init__(self, style: Optional[OverlayStyle] = None):
        self.style = style or OverlayStyle()

    def draw_hazard_freeze(self, frame: np.ndarray, pred: Dict[str, Any], chars_visible: Optional[int] = None,
                           active_word_idx: Optional[int] = None) -> np.ndarray:
        st = self.style
        H, W = frame.shape[:2]
        s = H / 720.0                                 # the card was drawn for a 720 px picture and scales with it
        P = lambda v: max(1, int(round(v * s)))       # noqa: E731
        out = frame.copy()
        # the picture dims so the card and the box read on any road
        out[:] = (out.astype(np.float32) * 0.62 + np.array(OBSIDIAN, np.float32) * 0.38).astype(np.uint8)
        txt = Text(out)
        # the hazard boxes: hairline rectangles with square corner markers, the primary one tabbed
        sx, sy = W / 256.0, H / 256.0
        for rank, box in enumerate(pred.get("bboxes") or []):
            x1, y1, x2, y2 = (int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)), int(round(box[3] * sy)))
            col = st.text if rank == 0 else mix(st.text, OBSIDIAN, 0.55)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 1, cv2.LINE_8)
            m = P(3)
            for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                cv2.rectangle(out, (cx - m, cy - m), (cx + m, cy + m), col, -1)
            if rank == 0:
                th = P(20)
                label = "HAZARD"
                tw = int(Text.width(label, "sans", P(11), 0.035) + 2 * P(9))
                cv2.rectangle(out, (x1, y1 - th), (x1 + tw, y1 - 1), st.label, -1)
                txt.put(label, x1 + P(9), y1 - th + P(14), "sans", P(11), st.text, tracking=0.035)
        # the reasoning card at the foot of the picture
        lines = split_lines(pred.get("description") or "")
        if lines:
            words: List[str] = []
            heads: List[Tuple[str, int, int]] = []        # (head, first word, last word + 1) per paragraph
            for head, body in lines:
                ws = body.split()
                heads.append((head, len(words), len(words) + len(ws)))
                words += ws
            if chars_visible is not None:
                total, n_show = 0, 0
                for w in words:
                    if total + len(w) <= chars_visible:
                        n_show += 1; total += len(w) + 1
                    else:
                        break
                words_shown = n_show
            else:
                words_shown = len(words)
            margin = P(18)
            card_w = W - 2 * margin
            pad = P(16)
            size_a, size_r = P(20), P(18)
            line_h = P(28)
            head_w = max(Text.width("Reasoning", "sans-medium", size_r), Text.width("Action", "sans-medium", size_a)) + P(14)
            text_w = card_w - 2 * pad - head_w
            layout = []                                    # (face, size, colour, x, y_base, word indices per line)
            y_cursor = 0
            for head, a, b in heads:
                idx = list(range(a, b))
                face, size = ("sans-medium", size_a) if head == "Action" else ("sans", size_r)
                measure = lambda t, f=face, z=size: Text.width(t, f, z)  # noqa: E731
                for li, line in enumerate(wrap([words[i] for i in idx], text_w, measure)):
                    layout.append((head if li == 0 else "", face, size, [idx[i] for i in line], y_cursor))
                    y_cursor += line_h
                y_cursor += P(6)
            card_h = y_cursor + 2 * pad + P(10)
            x0, y0 = margin, H - margin - card_h
            cv2.rectangle(out, (x0, y0), (x0 + card_w - 1, y0 + card_h - 1), st.card, -1)
            cv2.rectangle(out, (x0, y0), (x0 + card_w - 1, y0 + card_h - 1), hairline(st.text_dim, OBSIDIAN), 1)
            th = P(22)
            tab = "REASONING · BADAS"
            tw = int(Text.width(tab, "sans", P(11), 0.035) + 2 * P(10))
            cv2.rectangle(out, (x0, y0 - th), (x0 + tw, y0 - 1), st.label, -1)
            txt.put(tab, x0 + P(10), y0 - th + P(15), "sans", P(11), st.text, tracking=0.035)
            base0 = y0 + pad + P(16)
            for head, face, size, idx, yy in layout:
                if head:
                    txt.put(head, x0 + pad, base0 + yy, "sans-medium", size, st.text_dim)
                x = x0 + pad + head_w
                for i in idx:
                    if i >= words_shown:
                        break
                    col = FIRED_EARTH if (active_word_idx is not None and i == active_word_idx) else \
                        (st.text if face == "sans-medium" else st.text_dim)
                    adv = txt.put(words[i], x, base0 + yy, face, size, col)
                    x += adv + Text.width(" ", face, size)
            prob = pred.get("probability")
            if prob is not None:
                txt.put(f"p = {float(prob):.2f}", x0 + card_w - pad, y0 + card_h - P(12), "stix-italic", P(17), st.label, anchor="rs")
        txt.commit()
        return out


__all__ = ["HazardCard", "split_lines", "wrap"]
