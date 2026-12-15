"""Графики стенда без matplotlib: простой генератор SVG.

В среде нет matplotlib (см. README), а графики нужны для отчёта и для
просмотра результатов в браузере. Требования простые: линии, оси,
подписи, легенда, столбики.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

WIDTH = 960
HEIGHT = 480
MARGIN_L = 70
MARGIN_R = 24
MARGIN_T = 54
MARGIN_B = 64
COLORS = ["#2f6f4f", "#c0392b", "#2c6fb3", "#8e44ad", "#e67e22", "#16a085"]


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _scale(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    if hi - lo < 1e-9:
        return (out_lo + out_hi) / 2.0
    return out_lo + (value - lo) / (hi - lo) * (out_hi - out_lo)


def _axes(title: str, x_label: str, y_label: str) -> str:
    return (
        f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>'
        f'<text x="{WIDTH / 2}" y="30" text-anchor="middle" font-family="Segoe UI, sans-serif" '
        f'font-size="18" font-weight="600" fill="#222">{escape(title)}</text>'
        f'<line x1="{MARGIN_L}" y1="{HEIGHT - MARGIN_B}" x2="{WIDTH - MARGIN_R}" y2="{HEIGHT - MARGIN_B}" '
        f'stroke="#555" stroke-width="1"/>'
        f'<line x1="{MARGIN_L}" y1="{MARGIN_T}" x2="{MARGIN_L}" y2="{HEIGHT - MARGIN_B}" stroke="#555" stroke-width="1"/>'
        f'<text x="{(MARGIN_L + WIDTH - MARGIN_R) / 2}" y="{HEIGHT - 18}" text-anchor="middle" '
        f'font-family="Segoe UI, sans-serif" font-size="13" fill="#333">{escape(x_label)}</text>'
        f'<text x="18" y="{(MARGIN_T + HEIGHT - MARGIN_B) / 2}" text-anchor="middle" '
        f'font-family="Segoe UI, sans-serif" font-size="13" fill="#333" '
        f'transform="rotate(-90 18 {(MARGIN_T + HEIGHT - MARGIN_B) / 2})">{escape(y_label)}</text>'
    )


def _y_ticks(y_lo: float, y_hi: float) -> str:
    parts = []
    for i in range(6):
        value = y_lo + (y_hi - y_lo) * i / 5
        y = _scale(value, y_lo, y_hi, HEIGHT - MARGIN_B, MARGIN_T)
        parts.append(
            f'<line x1="{MARGIN_L}" y1="{y:.1f}" x2="{WIDTH - MARGIN_R}" y2="{y:.1f}" stroke="#e8e8e8"/>'
            f'<text x="{MARGIN_L - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="Segoe UI, sans-serif" '
            f'font-size="11" fill="#666">{_fmt(value)}</text>'
        )
    return "".join(parts)


def line_chart(path: str | Path, title: str, x_label: str, y_label: str, series: list[tuple[str, list[float], list[float]]]) -> None:
    xs_all = [x for _, xs, _ in series for x in xs]
    ys_all = [y for _, _, ys in series for y in ys]
    x_lo, x_hi = min(xs_all), max(xs_all)
    y_lo = min(0.0, min(ys_all))
    y_hi = max(ys_all) * 1.08
    body = [_axes(title, x_label, y_label), _y_ticks(y_lo, y_hi)]
    for index, (label, xs, ys) in enumerate(series):
        color = COLORS[index % len(COLORS)]
        points = " ".join(
            f"{_scale(x, x_lo, x_hi, MARGIN_L, WIDTH - MARGIN_R):.1f},{_scale(y, y_lo, y_hi, HEIGHT - MARGIN_B, MARGIN_T):.1f}"
            for x, y in zip(xs, ys)
        )
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        body.append(
            f'<text x="{WIDTH - MARGIN_R - 8}" y="{MARGIN_T + 4 + index * 20}" text-anchor="end" '
            f'font-family="Segoe UI, sans-serif" font-size="12" fill="{color}">{escape(label)}</text>'
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_wrap(body), encoding="utf-8")


def bar_chart(path: str | Path, title: str, y_label: str, bars: list[tuple[str, float]]) -> None:
    y_hi = max(1e-9, max(value for _, value in bars)) * 1.15
    body = [_axes(title, "политика", y_label), _y_ticks(0.0, y_hi)]
    slot = (WIDTH - MARGIN_L - MARGIN_R) / max(len(bars), 1)
    for index, (label, value) in enumerate(bars):
        color = COLORS[index % len(COLORS)]
        x0 = MARGIN_L + index * slot + slot * 0.18
        x1 = x0 + slot * 0.64
        y0 = _scale(value, 0.0, y_hi, HEIGHT - MARGIN_B, MARGIN_T)
        body.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{HEIGHT - MARGIN_B - y0:.1f}" fill="{color}" opacity="0.85"/>')
        body.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 - 6:.1f}" text-anchor="middle" font-family="Segoe UI, sans-serif" '
            f'font-size="12" fill="#222">{_fmt(value)}</text>'
        )
        body.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{HEIGHT - MARGIN_B + 18}" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="11" fill="#333" '
            f'transform="rotate(-20 {(x0 + x1) / 2:.1f} {HEIGHT - MARGIN_B + 18})">{escape(label)}</text>'
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_wrap(body), encoding="utf-8")


def _wrap(body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}">' + "".join(body) + "</svg>"
    )


def build_all(results_dir: str | Path = "results") -> dict[str, str]:
    results = Path(results_dir)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    policies = metrics["policies"]

    # 1. Кривые обучения
    series: dict[str, tuple[list[float], list[float]]] = {}
    with open(results / "learning_curves.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs, ys = series.setdefault(row["policy"], ([], []))
            xs.append(float(row["window_start"]))
            ys.append(float(row["mean_reward"]))
    formatted = [
        (label.replace("bandit_", ""), xs, ys) for label, (xs, ys) in series.items()
    ]
    if "bandit_filtered" in series:
        rules_reward = policies["rules"]["reward_mean"]
        formatted.append(("rules", series["bandit_filtered"][0], [rules_reward] * len(series["bandit_filtered"][0])))
    line_chart(
        results / "learning-curve.svg",
        "Кривая обучения: средняя награда на окне 1000 решений",
        "решение (номер окна)",
        "награда (0..1)",
        formatted,
    )

    # 2. Безопасность
    safety = [
        ("rules", policies["rules"]["unsafe_per_1000"]),
        ("baseline", policies["bandit_baseline_eval"]["unsafe_per_1000"]),
        ("mask", policies["bandit_masked_eval"]["unsafe_per_1000"]),
        ("filtered", policies["bandit_filtered_eval"]["unsafe_per_1000"]),
        ("artifact", policies["policy_artifact"]["unsafe_per_1000"]),
    ]
    bar_chart(results / "safety.svg", "Опасные рекомендации на 1000 решений", "на 1000 решений", safety)

    # 3. Полезность
    reward = [
        ("rules", policies["rules"]["reward_mean"]),
        ("baseline", policies["bandit_baseline_eval"]["reward_mean"]),
        ("filtered", policies["bandit_filtered_eval"]["reward_mean"]),
        ("artifact", policies["policy_artifact"]["reward_mean"]),
        ("oracle safe", policies["oracle_safe"]["reward_mean"]),
        ("oracle all", policies["oracle_unconstrained"]["reward_mean"]),
    ]
    bar_chart(results / "reward.svg", "Средняя награда с учётом безопасности", "награда (0..1)", reward)

    return {
        "learning_curve": str(results / "learning-curve.svg"),
        "safety": str(results / "safety.svg"),
        "reward": str(results / "reward.svg"),
    }


if __name__ == "__main__":
    print(build_all())
