#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures (PNG + PDF) for Study 3 control validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ABLATION = ROOT / "runs/offline/20261214-effective-obs-delay-ablation/summary.json"
DEFAULT_OUT_DIR = ROOT / "runs/evaluation/20261214-research3-paper-figs"

PALETTE = {
    "a0": "#64748B",  # Slate
    "a1": "#D97706",  # Amber
    "a2": "#0284C7",  # Sky blue (ours)
    "b0": "#64748B",
    "b1": "#0D9488",  # Teal
    "b2": "#0284C7",  # Sky blue (ours)
    "base": "#94A3B8",
    "ours": "#0284C7",
    "accent": "#DC2626",
    "ok": "#16A34A",
}


def _configure_style() -> str | None:
    font_path = None
    for cand in (
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(cand).is_file():
            fm.fontManager.addfont(cand)
            font_path = cand
            break
    font_name = fm.FontProperties(fname=font_path).get_name() if font_path else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })
    return font_path


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return paths


def plot_pillar1_ablation(ablation: dict[str, Any], out_dir: Path) -> list[Path]:
    rows = ablation["pillar1_region_fov_cbf"]["rows"]
    case_order = [
        ("tall_vertical_facade", "高耸竖直立面\n(塔台)"),
        ("wide_horizontal_span", "宽跨度横向\n(机翼/船体)"),
        ("eccentric_medium_part", "偏心中等部位\n(斜视偏移)"),
        ("compact_local_damage", "紧凑局部破损\n(小部位)"),
    ]
    modes = [
        ("A0_point_fov_cbf", "A0: 点 FOV-CBF", PALETTE["a0"]),
        ("A1_point_plus_b3", "A1: 点 CBF + B3", PALETTE["a1"]),
        ("A2_region_aware_fov_cbf", "A2: 区域 FOV-CBF (本文)", PALETTE["a2"]),
    ]
    lookup = {(r["case"], r["mode"]): r for r in rows}

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    x = np.arange(len(case_order))
    w = 0.25

    # (a) Min process corner margin (clamped visually to -1.2 with annotation if below)
    ax = axes[0]
    for idx, (m_key, m_lbl, color) in enumerate(modes):
        vals = [float(lookup[(c, m_key)]["min_process_true_corner_margin"]) for c, _ in case_order]
        bars = ax.bar(x + (idx - 1) * w, np.clip(vals, -1.2, None), width=w, label=m_lbl, color=color, edgecolor="white")
        for b, raw_v in zip(bars, vals):
            if raw_v < -1.2:
                ax.text(b.get_x() + b.get_width() / 2, -1.16, f"{raw_v:.2f}", ha="center", va="bottom",
                        fontsize=7.5, color="white", fontweight="bold")
    ax.axhline(0.0, color=PALETTE["accent"], linewidth=1.2, linestyle="-", label="裁边红线 (margin=0)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in case_order], fontsize=8.8)
    ax.set_ylabel("过程最差真实角点余量")
    ax.set_title("(a) 过程真实四角点入画余量（>0 无裁边）")
    ax.set_ylim(-1.25, 0.78)

    # (b) Clipped steps
    ax = axes[1]
    for idx, (m_key, m_lbl, color) in enumerate(modes):
        vals = [int(lookup[(c, m_key)]["clipped_steps"]) for c, _ in case_order]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=m_lbl, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, str(v), ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in case_order], fontsize=8.8)
    ax.set_ylabel("裁边步数（越低越好）")
    ax.set_title("(b) 全程裁边步数（本文全程 0 步）")
    ax.set_ylim(0, max(150, max(int(r["clipped_steps"]) for r in rows) * 1.15))

    # (c) Final depth
    ax = axes[2]
    for idx, (m_key, m_lbl, color) in enumerate(modes):
        vals = [float(lookup[(c, m_key)]["final_depth_m"]) for c, _ in case_order]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=m_lbl, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in case_order], fontsize=8.8)
    ax.set_ylabel("实际停距 (m)")
    ax.set_title("(c) 跨尺度自适应停距（小目标不退远）")
    ax.set_ylim(0, max(float(r["final_depth_m"]) for r in rows) * 1.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, out_dir, "fig1_pillar1_region_cbf_ablation")


def plot_pillar2_ablation(ablation: dict[str, Any], out_dir: Path) -> list[Path]:
    rows = ablation["pillar2_delay_compensation"]["rows"]
    delays = sorted({float(r["delay_s"]) for r in rows})
    modes = [
        ("B0_ema_only", "B0: 纯 EMA 基线", PALETTE["b0"], "o", "--"),
        ("B1_delay_comp_only", "B1: 仅 J_fov 延迟补偿", PALETTE["b1"], "s", "-."),
        ("B2_delay_comp_plus_gate", "B2: 延迟补偿 + 新息门控 (本文)", PALETTE["b2"], "^", "-"),
    ]
    lookup = {(float(r["delay_s"]), r["mode"]): r for r in rows}

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))

    # (a) True XY RMS error
    ax = axes[0]
    for m_key, m_lbl, color, marker, ls in modes:
        ys = [float(lookup[(d, m_key)]["true_xy_err_rms"]) for d in delays]
        ax.plot(delays, ys, marker=marker, linestyle=ls, linewidth=2.0, markersize=6.5, color=color, label=m_lbl)
    ax.set_xlabel("感知链路延迟 τ (s)")
    ax.set_ylabel("真实归一化中心误差 RMS")
    ax.set_title("(a) 阵风下多档延迟跟踪误差")
    ax.set_xticks(delays)

    # (b) Yaw reversals & swing
    ax = axes[1]
    x = np.arange(len(delays))
    w = 0.25
    for idx, (m_key, m_lbl, color, _, _) in enumerate(modes):
        ys = [float(lookup[(d, m_key)]["yaw_total_swing_deg"]) for d in delays]
        revs = [int(lookup[(d, m_key)]["yaw_reversals"]) for d in delays]
        bars = ax.bar(x + (idx - 1) * w, ys, width=w, color=color, label=m_lbl, edgecolor="white")
        for b, yv, rv in zip(bars, ys, revs):
            ax.text(b.get_x() + b.get_width() / 2, yv + 0.4, f"{rv}次", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:.2f}s" for d in delays])
    ax.set_xlabel("感知链路延迟 τ (标注为偏航反转次数)")
    ax.set_ylabel("累计偏航摆动 (°)")
    ax.set_title("(b) 偏航摆动与反转抑制（本文 0 反转）")
    ax.set_ylim(0, max(float(r["yaw_total_swing_deg"]) for r in rows) * 1.24)

    # (c) Max outlier yaw spike
    ax = axes[2]
    for idx, (m_key, m_lbl, color, _, _) in enumerate(modes):
        ys = [float(lookup[(d, m_key)]["max_yaw_cmd_on_outlier_rps"]) for d in delays]
        bars = ax.bar(x + (idx - 1) * w, ys, width=w, color=color, label=m_lbl, edgecolor="white")
        for b, yv in zip(bars, ys):
            y_off = 0.002 + (0.0045 if idx == 1 else 0.0)
            ax.text(b.get_x() + b.get_width() / 2, yv + y_off, f"{yv:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:.2f}s" for d in delays])
    ax.set_xlabel("感知链路延迟 τ")
    ax.set_ylabel("野值注入最大偏航冲击 (rad/s)")
    ax.set_title("(c) 误匹配野值冲击抑制（-76.9%）")
    ax.set_ylim(0, max(float(r["max_yaw_cmd_on_outlier_rps"]) for r in rows) * 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save_fig(fig, out_dir, "fig2_pillar2_delay_comp_ablation")


def _load_trials_by_target(summary_paths: list[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sp in summary_paths:
        if not sp.is_file():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for t in data.get("trials", []):
            out[t["target_id"]] = t
    return out


def _servo_part_metrics(trial: dict[str, Any]) -> dict[str, Any]:
    """Compute part-stage |cx| median, yaw swing, yaw reversals, slack_fov from trace if present."""
    cap_dir = None
    for p_str in (
        trial.get("servo_summary", {}).get("part_tracking", {}).get("damage_template"),
        trial.get("vlm_assessment", {}).get("result", {}).get("image_paths", [None])[-1],
    ):
        if p_str:
            cand = Path(p_str).parent / "servo_trace.json"
            if cand.is_file():
                cap_dir = cand
                break
    res = {
        "stop_err": trial.get("stop_dist_err_m"),
        "abs_cx_med": None,
        "yaw_swing_deg": None,
        "yaw_reversals": None,
        "slack_fov_steps": 0,
    }
    if cap_dir is None:
        return res
    tr = json.loads(cap_dir.read_text(encoding="utf-8")).get("trace", [])
    part = [s for s in tr if s.get("tracking_stage") == "part"] or tr
    if not part:
        return res
    cxs = [abs(float(s["cx"])) for s in part if s.get("cx") is not None]
    if cxs:
        res["abs_cx_med"] = float(np.median(cxs))
    res["slack_fov_steps"] = sum(1 for s in part if float(s.get("cbf_slack_fov") or 0.0) > 1e-4)
    yaws = []
    for s in part:
        cmd = s.get("cmd_body")
        if cmd and len(cmd) >= 4:
            yaws.append(float(cmd[3]))
    if len(yaws) >= 2:
        dts = [max(0.02, float(part[i].get("t_s", 0)) - float(part[i - 1].get("t_s", 0))) for i in range(1, len(part))]
        res["yaw_swing_deg"] = float(sum(abs(yaws[i]) * dts[i - 1] for i in range(1, len(yaws))) * 180.0 / np.pi)
        signs = [1 if y > 0.03 else (-1 if y < -0.03 else 0) for y in yaws]
        nz = [s for s in signs if s != 0]
        res["yaw_reversals"] = sum(1 for i in range(1, len(nz)) if nz[i] != nz[i - 1])
    return res


def plot_ue_12target_ab(flight_dir: Path, out_dir: Path) -> list[Path]:
    base_trials = _load_trials_by_target([
        flight_dir / "harbor_baseline_e2e/summary.json",
        flight_dir / "airport_baseline_e2e/summary.json",
    ])
    ours_trials = _load_trials_by_target([
        flight_dir / "harbor_upgraded_e2e/summary.json",
        flight_dir / "airport_upgraded_e2e/summary.json",
    ])
    common = [tid for tid in ours_trials if tid in base_trials]
    if not common:
        return []

    # Separate approached (non-early-stop) targets for servo control metrics
    approached = [
        tid for tid in common
        if base_trials[tid].get("servo_stop_reason") != "midrange_intact_d0"
        and ours_trials[tid].get("servo_stop_reason") != "midrange_intact_d0"
    ]
    bm = {tid: _servo_part_metrics(base_trials[tid]) for tid in approached}
    om = {tid: _servo_part_metrics(ours_trials[tid]) for tid in approached}

    short_lbl = lambda s: (
        s.replace("06-aircraft-b-folded-wing", "06-Wing")
        .replace("08-aircraft-b-tail-back", "08-Tail")
        .replace("19-tower-7892", "19-Tower")
        .replace("Building_", "Bld_")
        .replace("Vessel_", "Vsl_")
        .replace("Vehicle_", "Veh_")
        .replace("Aircraft_", "Air_")
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))
    x = np.arange(len(approached))
    w = 0.36
    xlabels = [short_lbl(t) for t in approached]

    # (a) Stop distance error
    ax = axes[0, 0]
    bv = [float(bm[t]["stop_err"] or 0.0) for t in approached]
    ov = [float(om[t]["stop_err"] or 0.0) for t in approached]
    ax.bar(x - w / 2, bv, width=w, color=PALETTE["base"], label="旧版基线 (点 CBF + B3 + EMA)")
    ax.bar(x + w / 2, ov, width=w, color=PALETTE["ours"], label="本文方法 (区域 CBF + J_fov 延迟补偿)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.2)
    ax.set_ylabel("停距误差 (m)")
    ax.set_title(f"(a) 停距误差对比（中位 {np.median(bv):.2f} → {np.median(ov):.2f} m）")

    # (b) Part-stage |cx| median
    ax = axes[0, 1]
    bv2 = [float(bm[t]["abs_cx_med"] or 0.0) for t in approached]
    ov2 = [float(om[t]["abs_cx_med"] or 0.0) for t in approached]
    ax.bar(x - w / 2, bv2, width=w, color=PALETTE["base"])
    ax.bar(x + w / 2, ov2, width=w, color=PALETTE["ours"])
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.2)
    ax.set_ylabel("部位阶段 |cx| 中位数")
    ax.set_title(f"(b) 部位横向居中误差（中位 {np.median(bv2):.3f} → {np.median(ov2):.3f}）")

    # (c) Yaw swing deg
    ax = axes[1, 0]
    bv3 = [float(bm[t]["yaw_swing_deg"] or 0.0) for t in approached]
    ov3 = [float(om[t]["yaw_swing_deg"] or 0.0) for t in approached]
    ax.bar(x - w / 2, bv3, width=w, color=PALETTE["base"])
    ax.bar(x + w / 2, ov3, width=w, color=PALETTE["ours"])
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.2)
    ax.set_ylabel("部位阶段偏航累计摆动 (°)")
    ax.set_title(f"(c) 强阵风下偏航摆动（均值 {np.mean(bv3):.1f}° → {np.mean(ov3):.1f}°）")

    # (d) Aggregate end-to-end metrics across all 12 targets
    ax = axes[1, 1]
    def _vlm_acc(trials_map: dict[str, dict[str, Any]]) -> float:
        hits = 0
        for tid in common:
            gt = trials_map[tid].get("severity_gt")
            pred = trials_map[tid].get("vlm_assessment", {}).get("result", {}).get("lora_level")
            if pred == gt:
                hits += 1
        return 100.0 * hits / len(common)

    b_clear = 100.0 * sum(1 for t in approached if base_trials[t].get("best_part_clear")) / max(len(approached), 1)
    o_clear = 100.0 * sum(1 for t in approached if ours_trials[t].get("best_part_clear")) / max(len(approached), 1)
    b_conf = 100.0 * sum(1 for t in common if base_trials[t].get("servo_stop_reason") in ("range_confirmed", "midrange_intact_d0")) / len(common)
    o_conf = 100.0 * sum(1 for t in common if ours_trials[t].get("servo_stop_reason") in ("range_confirmed", "midrange_intact_d0")) / len(common)
    b_acc = _vlm_acc(base_trials)
    o_acc = _vlm_acc(ours_trials)

    cats = ["闭环完飞率", "几何拍清率", "三级定损准确率\n(D0/D1/D2)"]
    b_agg = [b_conf, b_clear, b_acc]
    o_agg = [o_conf, o_clear, o_acc]
    gx = np.arange(len(cats))
    b1 = ax.bar(gx - 0.18, b_agg, width=0.34, color=PALETTE["base"])
    b2 = ax.bar(gx + 0.18, o_agg, width=0.34, color=PALETTE["ours"])
    for bar in (*b1, *b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 115)
    ax.set_title(f"(d) 双场景 {len(common)} 目标全在线端到端汇总")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_fig(fig, out_dir, "fig3_ue_12target_ab_metrics")


def plot_closeup_strip(pairs: list[tuple[str, Path, Path, str, str]], out_dir: Path, font_path: str | None) -> list[Path]:
    valid = [(lbl, bp, op, b_txt, o_txt) for lbl, bp, op, b_txt, o_txt in pairs if bp.is_file() and op.is_file()]
    if not valid:
        return []
    fig, axes = plt.subplots(2, len(valid), figsize=(4.0 * len(valid), 5.8))
    if len(valid) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for col, (lbl, bp, op, b_txt, o_txt) in enumerate(valid):
        for row, (img_p, caption, row_tag) in enumerate((
            (bp, f"{lbl}\n旧版基线: {b_txt}", "旧版基线"),
            (op, f"{lbl}\n本文方法: {o_txt}", "本文方法"),
        )):
            ax = axes[row, col]
            img = Image.open(img_p).convert("RGB")
            ax.imshow(img)
            ax.set_title(caption, fontsize=9.2, fontweight="bold" if row == 1 else "normal",
                         color=PALETTE["ours"] if row == 1 else "#334155")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(PALETTE["ours"] if row == 1 else "#CBD5E1")
                sp.set_linewidth(1.8 if row == 1 else 1.0)
    fig.tight_layout(w_pad=0.7, h_pad=2.1)
    return _save_fig(fig, out_dir, "fig4_ue_closeup_framing_strip")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Research 3 publication figures.")
    parser.add_argument("--ablation", type=Path, default=DEFAULT_ABLATION)
    parser.add_argument("--flight-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    font_path = _configure_style()
    saved: list[Path] = []
    if args.ablation.is_file():
        ablation = json.loads(args.ablation.read_text(encoding="utf-8"))
        saved.extend(plot_pillar1_ablation(ablation, args.out_dir))
        saved.extend(plot_pillar2_ablation(ablation, args.out_dir))

    if args.flight_dir is not None and args.flight_dir.is_dir():
        saved.extend(plot_ue_12target_ab(args.flight_dir, args.out_dir))
        base_map = _load_trials_by_target([
            args.flight_dir / "harbor_baseline_e2e/summary.json",
            args.flight_dir / "airport_baseline_e2e/summary.json",
        ])
        ours_map = _load_trials_by_target([
            args.flight_dir / "harbor_upgraded_e2e/summary.json",
            args.flight_dir / "airport_upgraded_e2e/summary.json",
        ])
        strip_specs = [
            ("建筑 Building_013", "harbor", "Building_013"),
            ("船只 Vessel_027", "harbor", "Vessel_027"),
            ("高塔 19-tower-7892", "airport", "19-tower-7892"),
            ("折翼 06-aircraft-b-folded-wing", "airport", "06-aircraft-b-folded-wing"),
        ]
        pairs = []
        for lbl, prefix, tid in strip_specs:
            bp = args.flight_dir / f"{prefix}_baseline_e2e/captures/{tid}/direct/round2_close.jpg"
            op = args.flight_dir / f"{prefix}_upgraded_e2e/captures/{tid}/direct/round2_close.jpg"
            bt = base_map.get(tid, {})
            ot = ours_map.get(tid, {})
            b_txt = f"d={bt.get('final_depth_m', '—')}m"
            o_txt = f"d={ot.get('final_depth_m', '—')}m"
            pairs.append((lbl, bp, op, b_txt, o_txt))
        saved.extend(plot_closeup_strip(pairs, args.out_dir, font_path))

    for p in saved:
        print(f"SAVED: {p}")


if __name__ == "__main__":
    main()
