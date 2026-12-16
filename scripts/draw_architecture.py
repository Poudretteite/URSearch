"""Diagram architektury -> docs/architektura.png (python scripts/draw_architecture.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "architektura.png"
INK, MUTED, EDGE = "#1f2328", "#59636e", "#8c959f"
STEP, STORE, MODEL = "#ddeafb", "#f1f3f5", "#fde6d8"
W, H = 2.25, 1.0


def box(ax, x, y, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor=EDGE, linewidth=1))
    ax.text(x + W / 2, y + H * 0.68, title, ha="center", va="center", fontsize=10,
            fontweight="bold", color=INK)
    ax.text(x + W / 2, y + H * 0.30, sub, ha="center", va="center", fontsize=7.8, color=MUTED)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.2, shrinkA=2, shrinkB=2))


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.6))
    xs = [0.1 + i * 2.85 for i in range(5)]
    top, mid, low = 4.3, 2.35, 0.4

    ax.text(0.1, top + 1.2, "Indeksowanie (jednorazowo)", fontsize=11, color=INK, fontweight="bold")
    for x, (title, sub, color) in zip(xs, [
        ("Dokumenty UR", "23 pliki: PDF, HTML, DOCX", STORE),
        ("loader", "ekstrakcja i czyszczenie", STEP),
        ("chunker", "128 / 256 / 512 tokenów", STEP),
        ("indexer", "embeddingi e5, BM25", STEP),
        ("indexes/", "FAISS, bm25.pkl, chunks", STORE),
    ]):
        box(ax, x, top, title, sub, color)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + W, top + H / 2), (b, top + H / 2))

    ax.text(0.1, mid + 1.2, "Pytanie", fontsize=11, color=INK, fontweight="bold")
    # przepływ pytania: od lewej do prawej, indeks zasila retriever z góry
    for i, (title, sub, color) in zip((0, 1, 2, 3, 4), [
        ("CLI: ask", "pytanie użytkownika", STEP),
        ("retriever", "BM25 / e5 / hybryda RRF", STEP),
        ("generator", "prompt: top k fragmentów", STEP),
        ("LLMClient", "wspólny interfejs", STEP),
        ("Odpowiedź", "cytowania [n] lub odmowa", STORE),
    ]):
        box(ax, xs[i], mid, title, sub, color)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + W, mid + H / 2), (b, mid + H / 2))
    # indexes/ -> retriever, łamana w przerwie między wierszami
    y = top - 0.32
    ax.plot([xs[4] + W / 2, xs[4] + W / 2, xs[1] + W / 2], [top, y, y], color=INK, linewidth=1.2)
    arrow(ax, (xs[1] + W / 2, y), (xs[1] + W / 2, mid + H))

    box(ax, xs[2] + 1.4, low, "Ollama", "qwen2.5:7b, lokalnie", MODEL)
    box(ax, xs[3] + 1.4, low, "Gemini API", "gemini-3.8-flash", MODEL)
    for x in (xs[2] + 1.4, xs[3] + 1.4):
        ax.annotate("", xy=(x + W / 2, low + H), xytext=(xs[3] + W / 2, mid),
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, linewidth=1.2, shrinkA=2, shrinkB=2))
    box(ax, xs[0], low, "eval/", "E1-E4: metryki, wykresy", STEP)
    ax.text(xs[0] + W + 0.15, low + H / 2, "uruchamia retriever i generator\nna 30 pytaniach referencyjnych",
            fontsize=8.5, color=MUTED, va="center")

    ax.set_xlim(0, xs[4] + W + 0.1)
    ax.set_ylim(0.2, top + 1.6)
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"Zapisano {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
