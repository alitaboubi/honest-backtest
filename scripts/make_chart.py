"""Draw docs/luck.svg from the same simulation as the demo."""

import math
from pathlib import Path

import numpy as np

from honest_backtest import expected_best_sharpe, sharpe, strategy_returns
from honest_backtest.__main__ import STRATEGIES, YEAR, random_strategies

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
W, H, LEFT, RIGHT, TOP, BASE = 760, 380, 48, 24, 84, 320


def main() -> None:
    market, positions = random_strategies(7)
    scores = np.array([sharpe(strategy_returns(p, market)) for p in positions]) * math.sqrt(YEAR)
    luck = expected_best_sharpe(STRATEGIES, float(scores.std(ddof=1)))
    edges = np.arange(-2, 2.01, 0.2)
    counts, _ = np.histogram(scores, edges)
    if counts.sum() != STRATEGIES:
        raise SystemExit("some scores fall outside the axis")
    x = lambda v: LEFT + (v + 2) / 4 * (W - LEFT - RIGHT)
    y = lambda c: BASE - c / 40 * (BASE - TOP)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif" '
        f'role="img" aria-label="Histogram of the yearly Sharpe ratio of {STRATEGIES} random strategies. The best reaches {scores.max():.2f}.">',
        f'<rect width="{W}" height="{H}" rx="8" fill="#ffffff"/>',
        f'<text x="{LEFT - 24}" y="32" font-size="18" font-weight="600" fill="{INK}">{STRATEGIES} coin-toss strategies, and one of them looks good</text>',
        f'<text x="{LEFT - 24}" y="54" font-size="13" fill="{MUTED}">Number of strategies by yearly Sharpe ratio. Simulated: 1,000 days, a market with no pattern, no costs.</text>',
    ]
    for c in (10, 20, 30, 40):
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(c):.1f}" y2="{y(c):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{LEFT - 8}" y="{y(c) + 4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{c}</text>')
    for i, c in enumerate(counts):
        if c:
            a, b, top = x(edges[i]) + 1, x(edges[i + 1]) - 1, y(c)
            r = min(4, BASE - top)
            out.append(f'<path d="M{a:.1f} {BASE}V{top + r:.1f}q0 {-r:.1f} {r:.1f} {-r:.1f}H{b - r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}V{BASE}Z" '
                       f'fill="{BLUE}"/>')
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{BASE}" y2="{BASE}" stroke="{MUTED}"/>')
    for v in (-2, -1, 0, 1, 2):
        out.append(f'<text x="{x(v):.1f}" y="{BASE + 20}" font-size="12" text-anchor="middle" fill="{MUTED}">{v}</text>')
    out.append(f'<text x="{(LEFT + W - RIGHT) / 2:.0f}" y="{BASE + 42}" font-size="12" text-anchor="middle" fill="{MUTED}">Yearly Sharpe ratio</text>')
    bx = x(scores.max())
    out.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="{BASE}" y2="226" stroke="{INK}"/>')
    out.append(f'<circle cx="{bx:.1f}" cy="{BASE}" r="6" fill="{ORANGE}" stroke="#ffffff" stroke-width="2"/>')
    out.append(f'<text x="{W - RIGHT}" y="198" font-size="14" font-weight="600" text-anchor="end" fill="{INK}">Best one: {scores.max():.2f}</text>')
    out.append(f'<text x="{W - RIGHT}" y="217" font-size="13" text-anchor="end" fill="{MUTED}">Luck alone predicts {luck:.2f}</text>')
    out.append("</svg>\n")
    Path(__file__).resolve().parent.parent.joinpath("docs/luck.svg").write_text("\n".join(out), encoding="utf-8")
    print(counts, scores.max(), luck)


if __name__ == "__main__":
    main()
