"""Dokumentacja Markdown -> PDF (reportlab, bez przeglądarki i pandoca).

    python scripts/md_to_pdf.py docs/dokumentacja.md docs/dokumentacja.pdf

Obsługuje podzbiór Markdown użyty w dokumentacji: nagłówki #-###, akapity, listy
(także zagnieżdżone), tabele, bloki kodu, obrazy ![](...), **pogrubienie**, *kursywę*
i `kod`. Font DejaVu (z matplotlib) - polskie znaki. Wymaga: pip install reportlab
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, ListFlowable, CondPageBreak, ListItem, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                   ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf"),
                   ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK, MUTED, RULE, CODE_BG = (colors.HexColor(c) for c in ("#1f2328", "#59636e", "#d1d9e0", "#f6f8fa"))
BASE = ParagraphStyle("base", fontName="DV", fontSize=9.5, leading=13.5, textColor=INK,
                      alignment=TA_LEFT, spaceAfter=5)
STYLES = {
    "h1": ParagraphStyle("h1", BASE, fontName="DV-B", fontSize=16, leading=20, spaceAfter=8),
    "h2": ParagraphStyle("h2", BASE, fontName="DV-B", fontSize=13, leading=17, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", BASE, fontName="DV-B", fontSize=11, leading=15, spaceBefore=8, spaceAfter=4),
    "p": BASE,
    "cell": ParagraphStyle("cell", BASE, fontSize=8, leading=10.5, spaceAfter=0),
    "cellh": ParagraphStyle("cellh", BASE, fontName="DV-B", fontSize=8, leading=10.5, spaceAfter=0),
    "code": ParagraphStyle("code", BASE, fontName="DVM", fontSize=7.5, leading=9.8,
                           backColor=CODE_BG, borderPadding=5, spaceBefore=4, spaceAfter=9),
}


def inline(text: str) -> str:
    """Formatowanie w linii -> znaczniki reportlab. Najpierw wycina `kod`, żeby * w nim
    nie były traktowane jako kursywa."""
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f'<font name="DVM" size="8.5" backColor="#eff1f3">{html.escape(part[1:-1])}</font>')
            continue
        t = html.escape(part, quote=False)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
        t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#0969da">\1</link>', t)
        out.append(t)
    return "".join(out)


def table(lines: list[str], width: float):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
    rows = [[re.sub(r"(\d) s\b", "\\1\u00a0s", c) for c in r] for r in rows]  # nie rozdzielaj "11.3 s"
    data = [[Paragraph(inline(c), STYLES["cellh" if i == 0 else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    # minimum kolumny = najdłuższe słowo (żeby nie łamać słów), reszta szerokości
    # rozdzielona proporcjonalnie do długości treści
    n = max(len(r) for r in rows)
    pad = 9

    def plain(c: str) -> str:
        return re.sub(r"[*`]", "", c)

    def text_w(text: str, cell: str, row: int) -> float:
        font = "DV-B" if row == 0 or "**" in cell else "DV"
        return pdfmetrics.stringWidth(text, font, 8)

    def word_w(c: str, row: int) -> float:
        return max((text_w(w, c, row) for w in plain(c).split(" ")), default=0)

    cols = [[r[j] if j < len(r) else "" for r in rows] for j in range(n)]
    mins = [max(word_w(c, i) for i, c in enumerate(col)) + pad for col in cols]
    full = [max(text_w(plain(c), c, i) for i, c in enumerate(col)) + pad for col in cols]
    if sum(full) <= width:
        widths = full
    else:
        extra = width - sum(mins)
        want = [f - m for f, m in zip(full, mins)]
        widths = [m + max(extra, 0) * w / sum(want) for m, w in zip(mins, want)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [t, Spacer(1, 8)]


def bullets(items: list[tuple[int, str]]):
    """items: (poziom wcięcia, tekst) -> zagnieżdżone ListFlowable."""
    def build(start: int, level: int):
        flow, i = [], start
        while i < len(items) and items[i][0] >= level:
            if items[i][0] > level:
                sub, i = build(i, items[i][0])
                flow[-1] = ListItem([flow[-1]._flowables[0], sub], leftIndent=12, value="•")
                continue
            flow.append(ListItem(Paragraph(inline(items[i][1]), ParagraphStyle(
                "li", BASE, spaceAfter=2)), leftIndent=12, value="•"))
            i += 1
        return ListFlowable(flow, bulletType="bullet", start="•", leftIndent=12,
                            bulletFontName="DV", bulletFontSize=8), i
    lst, _ = build(0, items[0][0])
    return [lst, Spacer(1, 4)]


def convert(src: Path, dst: Path) -> None:
    doc = SimpleDocTemplate(str(dst), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title=src.stem, author="")
    width = doc.width
    lines = src.read_text(encoding="utf-8").splitlines()
    story, para, i = [], [], 0

    def flush():
        if para:
            text = " ".join(para)
            p = Paragraph(inline(text), STYLES["p"])
            # śródtytuł (cały akapit pogrubiony) nie zostaje sam na dole strony
            if re.fullmatch(r"\*\*[^*]+\*\*", text):
                story.append(CondPageBreak(2 * cm))
            story.append(p)
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            story.append(Preformatted("\n".join(lines[i + 1:j]), STYLES["code"]))
            i = j + 1
        elif m := re.match(r"(#{1,3}) (.*)", s):
            flush()
            story.append(Paragraph(inline(m.group(2)), STYLES[f"h{len(m.group(1))}"]))
            i += 1
        elif s.startswith("|"):
            flush()
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            story += table(lines[i:j], width)
            i = j
        elif m := re.match(r"!\[[^\]]*\]\(([^)]+)\)", s):
            flush()
            img = (src.parent / m.group(1)).resolve()
            pic = Image(str(img))
            scale = width / pic.imageWidth
            pic.drawWidth, pic.drawHeight = width, pic.imageHeight * scale
            story += [pic, Spacer(1, 8)]
            i += 1
        elif re.match(r"\s*[-*] ", ln):
            flush()
            items = []
            while i < len(lines) and (re.match(r"\s*[-*] ", lines[i]) or
                                      (lines[i].startswith("  ") and lines[i].strip() and items)):
                if m := re.match(r"(\s*)[-*] (.*)", lines[i]):
                    items.append((len(m.group(1)) // 2, m.group(2)))
                else:  # kontynuacja punktu w następnej linii
                    lvl, txt = items[-1]
                    items[-1] = (lvl, txt + " " + lines[i].strip())
                i += 1
            story += bullets(items)
        elif s == "---":
            flush()
            story.append(Spacer(1, 6))
            i += 1
        elif not s:
            flush()
            i += 1
        else:
            para.append(s)
            i += 1
    flush()

    def footer(canvas, doc_):
        canvas.setFont("DV", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, str(doc_.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Zapisano {dst}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        sys.exit("Użycie: python scripts/md_to_pdf.py WEJŚCIE.md WYJŚCIE.pdf")
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
