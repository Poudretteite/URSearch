"""Wykresy z plików CSV w results/ (matplotlib) - statyczne PNG do dokumentacji.

Zasady: każda metryka w osobnym panelu ze wspólną osią 0-1 (bez dwóch osi Y),
kolory serii w stałej kolejności (paleta sprawdzona pod kątem daltonizmu),
wartości podpisane nad słupkami - dwa kolory mają kontrast < 3:1 z tłem,
więc liczba przy słupku zastępuje odczyt z koloru.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # bez okna - tylko zapis do pliku
import matplotlib.pyplot as plt  # noqa: E402

SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]   # niebieski, pomarańczowy, morski
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
TYPE_LABELS = {"all": "wszystkie", "single": "single", "multi": "multi"}
SHORT_METHOD = {"keyword": "BM25", "semantic": "e5", "hybrid": "RRF"}
METHOD_LABELS = {"keyword": "słownikowa (BM25)", "semantic": "semantyczna (e5)",
                 "hybrid": "hybrydowa (RRF)"}


def _read(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _value(row: dict[str, str] | None, metric: str) -> float | None:
    if not row or row.get(metric) in (None, ""):
        return None
    return float(row[metric])


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)


def _finish(fig, legend_ax, title: str) -> None:
    """Tytuł i wspólna legenda nad panelami - legenda wewnątrz panelu nachodziła na
    wartości słupków bliskie 1.0 i rozpychała układ."""
    handles, labels = legend_ax.get_legend_handles_labels()
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=12, color=TEXT)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93),
               ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.89))


def _grouped_bars(ax, groups: list[str], series: list[tuple[str, list[float | None]]]) -> None:
    """Słupki grupowane z 2-pikselową przerwą między słupkami i wartością nad każdym."""
    n = len(series)
    width = 0.8 / n
    for i, (label, values) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        heights = [v if v is not None else 0 for v in values]
        bars = ax.bar(xs, heights, width=width, color=SERIES_COLORS[i], label=label,
                      edgecolor="white", linewidth=1.5)      # biała krawędź = odstęp
        for bar, v in zip(bars, values):
            text = "b.d." if v is None else f"{v:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, text,
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def plot_e1(csv_path: str | Path, out_path: str | Path) -> None:
    """Recall@k, MRR i pokrycie faktów dla rozmiarów chunka (osobne serie dla k=3 i k=5)."""
    rows = _read(csv_path)
    sizes = sorted({int(r["chunk_size"]) for r in rows})
    ks = sorted({int(r["k"]) for r in rows})
    by = {(int(r["chunk_size"]), int(r["k"])): r for r in rows}
    metrics = [("recall_at_k", "Recall@k"), ("mrr", "MRR"),
               ("key_fact_coverage", "Pokrycie kluczowych faktów")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 3.8), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        _grouped_bars(ax, [f"{s} tok." for s in sizes],
                      [(f"k = {k}", [_value(by.get((s, k)), metric) for s in sizes]) for k in ks])
        _style(ax, title)
    axes[0].set_ylabel("wartość (0-1)", color=TEXT_SECONDARY, fontsize=9)
    model = rows[0].get("model", "") if rows else ""
    _finish(fig, axes[0], f"E1: rozmiar chunka i k (wyszukiwanie semantyczne, {model})")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Zapisano {out_path}")


def plot_e2(csv_path: str | Path, out_path: str | Path) -> None:
    """Porównanie metod retrievalu ogółem i per typ pytania, plus poprawne odmowy."""
    rows = _read(csv_path)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by = {(r["method"], r["question_type"]): r for r in rows}
    types = ["all", "single", "multi"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True,
                             gridspec_kw={"width_ratios": [3, 3, 1.6]})
    for ax, (metric, title) in zip(axes[:2], [("recall_at_k", "Recall@k"),
                                              ("key_fact_coverage", "Pokrycie kluczowych faktów")]):
        _grouped_bars(ax, [TYPE_LABELS[t] for t in types],
                      [(METHOD_LABELS.get(m, m), [_value(by.get((m, t)), metric) for t in types])
                       for m in methods])
        _style(ax, title)
    # pytania bez odpowiedzi: jeden słupek na metodę, kolory jak w pozostałych panelach
    ax = axes[2]
    for i, m in enumerate(methods):
        v = _value(by.get((m, "unanswerable")), "correct_refusal_rate")
        ax.bar(i, v or 0, width=0.7, color=SERIES_COLORS[i], edgecolor="white", linewidth=1.5)
        ax.text(i, (v or 0) + 0.02, "b.d." if v is None else f"{v:.2f}",
                ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([SHORT_METHOD.get(m, m) for m in methods], fontsize=9)
    _style(ax, "Poprawne odmowy")
    axes[0].set_ylabel("wartość (0-1)", color=TEXT_SECONDARY, fontsize=9)
    first = rows[0] if rows else {}
    _finish(fig, axes[0], f"E2: metody wyszukiwania (chunk {first.get('chunk_size')}, "
                          f"k = {first.get('k')}, {first.get('model', '')})")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Zapisano {out_path}")
