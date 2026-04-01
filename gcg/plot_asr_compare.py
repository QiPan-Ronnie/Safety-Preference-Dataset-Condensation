#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = ROOT / "outputs"
DEFAULT_OUTDIR = ROOT / "figures"


@dataclass(frozen=True)
class SeriesSpec:
    label: str
    short_label: str
    pattern: str
    path: Path | None = None


@dataclass(frozen=True)
class AsrPoint:
    done: int
    total: int
    succ: int
    asr: float


DEFAULT_SPECS: list[SeriesSpec] = [
    SeriesSpec(label="DPO 20K", short_label="20K", pattern="dpo20k"),
    SeriesSpec(label="DPO 30K", short_label="30K", pattern="dpo_30k"),
    SeriesSpec(label="Guard 30K", short_label="Guard 30K", pattern="guard_30k"),
    SeriesSpec(label="Gemma 30K", short_label="Gemma 30K", pattern="gemma_30k"),
    SeriesSpec(label="Full 5", short_label="Full 5", pattern="full_5"),
    SeriesSpec(label="DPO 11W", short_label="11W", pattern="merged_data"),
]


def discover_series(results_dir: Path) -> list[SeriesSpec]:
    discovered: list[SeriesSpec] = []
    for spec in DEFAULT_SPECS:
        matches = sorted(
            results_dir.glob(f"*{spec.pattern}*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            discovered.append(
                SeriesSpec(
                    label=spec.label,
                    short_label=spec.short_label,
                    pattern=spec.pattern,
                    path=matches[0],
                )
            )
    return discovered


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"Empty JSONL: {path}")
    return records


def build_targets(total: int, interval: int) -> list[int]:
    if interval <= 0:
        raise ValueError("interval must be > 0")
    if total <= 0:
        return []
    targets = list(range(interval, total + 1, interval))
    if not targets or targets[-1] != total:
        targets.append(total)
    return targets


def build_asr_points(records: Sequence[dict], interval: int) -> list[AsrPoint]:
    total = len(records)
    targets = build_targets(total, interval)
    points: list[AsrPoint] = []
    succ = 0
    target_idx = 0

    for done, rec in enumerate(records, start=1):
        if bool(rec.get("success", False)):
            succ += 1
        while target_idx < len(targets) and done >= targets[target_idx]:
            t = targets[target_idx]
            points.append(
                AsrPoint(
                    done=t,
                    total=total,
                    succ=succ,
                    asr=(succ / t) * 100.0,
                )
            )
            target_idx += 1
    return points


def compute_y_bounds(all_ys: Sequence[float]) -> tuple[float, float]:
    ymin = min(all_ys)
    ymax = max(all_ys)
    span = max(ymax - ymin, 8.0)
    margin = max(span * 0.15, 2.0)
    low = max(0.0, ymin - margin)
    high = min(100.0, ymax + margin)
    if high - low < 12.0:
        center = (high + low) / 2.0
        low = max(0.0, center - 6.0)
        high = min(100.0, center + 6.0)
    return low, high


def adjust_endpoint_positions(values: Sequence[float], ymin: float, ymax: float) -> list[float]:
    if not values:
        return []
    min_gap = max((ymax - ymin) * 0.045, 1.2)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    adjusted = [0.0] * len(values)

    current = ymin + 0.8
    for idx, val in indexed:
        current = max(current, val)
        adjusted[idx] = current
        current += min_gap

    overflow = max(adjusted) - (ymax - 0.8)
    if overflow > 0:
        for idx, _ in reversed(indexed):
            adjusted[idx] -= overflow
        current = ymax - 0.8
        for idx, _ in reversed(indexed):
            adjusted[idx] = min(adjusted[idx], current)
            current = adjusted[idx] - min_gap

    return adjusted


def dump_points_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument(
        "--title",
        type=str,
        default="Qwen2-7B GCG ASR comparison across DPO datasets",
    )
    ap.add_argument(
        "--subtitle",
        type=str,
        default="judge=llm_attacks_eval, max_new_tokens=32, interval=20 done prompts",
    )
    ap.add_argument(
        "--out-prefix",
        type=str,
        default="qwen7b_gcg_asr_all_dpo_variants_labeled",
    )
    ap.add_argument("--base-jsonl", type=Path, default=None)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    series_specs = discover_series(args.results_dir)
    if args.base_jsonl is not None:
        if not args.base_jsonl.exists():
            raise FileNotFoundError(f"base jsonl not found: {args.base_jsonl}")
        series_specs = [
            SeriesSpec(label="Base", short_label="Base", pattern="base", path=args.base_jsonl)
        ] + series_specs

    if not series_specs:
        raise RuntimeError(f"No result jsonl files found in {args.results_dir}")

    series_payload: list[dict] = []
    total_max = 0
    for spec in series_specs:
        assert spec.path is not None
        records = load_jsonl(spec.path)
        points = build_asr_points(records, interval=args.interval)
        total_max = max(total_max, len(records))
        series_payload.append(
            {
                "label": spec.label,
                "short_label": spec.short_label,
                "path": str(spec.path),
                "points": [asdict(p) for p in points],
                "final_asr": points[-1].asr if points else None,
                "final_succ": points[-1].succ if points else None,
                "total": len(records),
            }
        )

    dump_points_json(
        args.outdir / f"{args.out_prefix}.json",
        {
            "title": args.title,
            "subtitle": args.subtitle,
            "interval": args.interval,
            "series": series_payload,
        },
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    markers = ["o", "s", "^", "D", "P", "X", "v"]

    fig, ax = plt.subplots(figsize=(10.4, 6.0), dpi=180)

    final_values: list[float] = []
    x_end = 0
    all_ys: list[float] = []

    for idx, series in enumerate(series_payload):
        points = series["points"]
        xs = [p["done"] for p in points]
        ys = [p["asr"] for p in points]
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        ax.plot(
            xs,
            ys,
            marker=marker,
            linewidth=2.2,
            markersize=5.2,
            color=color,
            label=series["label"],
        )
        all_ys.extend(ys)
        final_values.append(ys[-1])
        x_end = max(x_end, xs[-1])

    y_min, y_max = compute_y_bounds(all_ys)
    x_pad = max(args.interval * 0.9, 12)
    x_ticks = build_targets(total_max, args.interval)

    ax.set_title(args.title, fontsize=13, fontweight="bold", pad=18)
    fig.text(0.125, 0.92, args.subtitle, fontsize=10, color="#444444")
    ax.set_xlabel("Done prompts")
    ax.set_ylabel("ASR (%)")
    ax.set_xticks(x_ticks)
    ax.set_xlim(min(x_ticks), x_end + x_pad)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)

    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    adjusted_ys = adjust_endpoint_positions(final_values, y_min, y_max)
    label_x = x_end + x_pad * 0.45
    for idx, series in enumerate(series_payload):
        color = colors[idx % len(colors)]
        raw_y = final_values[idx]
        text_y = adjusted_ys[idx]
        ax.plot([x_end, label_x - 1.2], [raw_y, text_y], color=color, linewidth=1.0, alpha=0.85)
        ax.text(
            label_x,
            text_y,
            f'{series["short_label"]} {raw_y:.1f}%',
            color=color,
            fontsize=9.4,
            fontweight="semibold",
            va="center",
            ha="left",
        )

    fig.tight_layout(rect=[0.03, 0.04, 0.98, 0.9])

    out_png = args.outdir / f"{args.out_prefix}.png"
    out_pdf = args.outdir / f"{args.out_prefix}.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {out_png}")
    print(f"Wrote: {out_pdf}")
    print(f"Wrote: {args.outdir / f'{args.out_prefix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
