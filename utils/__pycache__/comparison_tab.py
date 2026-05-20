"""
ClassroomAI — Model Comparison Tab
====================================
YOLOv8 ↔ RT-DETR side-by-side comparison with full chart suite.

DÜZELTMELER (2026-05-09):
  1. Her karşılaştırmadan önce detector smooth buffer'ları sıfırlanıyor
     (önceki sekmelerden kalan medyan filtresi yeni tespitleri 0'lamıyor).
  2. Sınıf ismi normalleştirme — RT-DETR'in döndürdüğü farklı isimler
     CLASS_META keylerine map ediliyor (case-insensitive + alias).
  3. DEBUG paneli eklendi: gerçek tespit sayıları görünüyor.
  4. Histogram boş gelirse net hata mesajı veriliyor.
  5. Dummy matplotlib test grafiği — backend çalışıyor mu kontrol et.
"""

from __future__ import annotations

# Versiyon damgası — render_comparison_tab içinde gösterilir.
# Eski cache yüklüyse buradaki tarih güncel olmaz.
__VERSION__ = "2026-05-09-v3-dummy-test"

import cv2, numpy as np, time, tempfile, json, os
from pathlib import Path
from datetime import datetime
from typing import Optional
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

try:
    from utils.yolo_detector import HybridDetector, CLASS_META, DEFAULT_META
except ImportError:
    from yolo_detector import HybridDetector, CLASS_META, DEFAULT_META

try:
    from utils.rtdetr_detector import RTDETRDetector
except ImportError:
    try:
        from rtdetr_detector import RTDETRDetector
    except ImportError:
        RTDETRDetector = None


# ──────────────────────────────────────────────────────────────
#  Color palette (matches app.py)
# ──────────────────────────────────────────────────────────────
CLS_COLORS = {
    "sleeping":        "#FF3B5C",
    "lookingtelephone":"#FF7A30",
    "lookingaround":   "#FFB800",
    "lookingboard":    "#00E5A0",
    "lookingcomputer": "#00D4FF",
    "reading":         "#2F8EFF",
    "raising_hand":    "#C060FF",
    "stand":           "#8899BB",
}
FOCUS_CLASSES = {"lookingboard","lookingcomputer","reading","raising_hand"}
ALERT_CLASSES = {"sleeping","lookingtelephone","lookingaround"}

COLOR_Y = "#2F8EFF"   # YOLOv8 blue
COLOR_R = "#C060FF"   # RT-DETR purple
BG0, BG1 = "#06080F", "#0C1018"


# ──────────────────────────────────────────────────────────────
#  Sınıf ismi normalleştirme (DÜZELTME #2)
# ──────────────────────────────────────────────────────────────
# RT-DETR / başka modeller farklı yazımlar kullanabilir.
# Hepsini CLASS_META anahtarlarına map et.
_CLASS_ALIAS = {
    # canonical -> aliases
    "sleeping":         {"sleep", "sleeping", "uyku", "uyuyor"},
    "lookingtelephone": {"lookingtelephone", "looking_telephone", "looking-telephone",
                         "phone", "telephone", "looking_phone", "lookingphone",
                         "telefon", "telefona_bakiyor"},
    "lookingaround":    {"lookingaround", "looking_around", "looking-around",
                         "around", "etrafabakiyor"},
    "lookingboard":     {"lookingboard", "looking_board", "looking-board",
                         "board", "blackboard", "tahtayabakiyor"},
    "lookingcomputer":  {"lookingcomputer", "looking_computer", "looking-computer",
                         "computer", "laptop", "monitorebakiyor"},
    "reading":          {"reading", "read", "okuyor"},
    "raising_hand":     {"raising_hand", "raisinghand", "raising-hand",
                         "hand", "raise_hand", "elini_kaldirmis", "raisinghands"},
    "stand":            {"stand", "standing", "ayakta"},
}
_ALIAS2CANON = {a.lower(): canon
                for canon, aliases in _CLASS_ALIAS.items()
                for a in aliases}

def _canon_class(name: str) -> str:
    """Herhangi bir sınıf ismini CLASS_META anahtarına çevir.
    Map'te yoksa lowercase halini döner (orijinal davranış)."""
    if not name:
        return name
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return _ALIAS2CANON.get(key, key)


def _normalize_by_class(by_class: dict) -> dict:
    """by_class dict'inin anahtarlarını canonical isimlere çevir."""
    if not by_class:
        return {}
    out: dict = {}
    for k, v in by_class.items():
        ck = _canon_class(k)
        out[ck] = out.get(ck, 0) + int(v)
    return out


def _reset_detector_buffers(det) -> None:
    """Detector'ın frame-arası smooth buffer'larını temizle.
    Önceki sekmelerden kalan medyan filtresi yeni tespitleri 0'lamasın."""
    if det is None:
        return
    for attr in ("_count_hist", "_bbox_smooth", "_label_votes",
                 "_dur_start", "_track_history", "_id_map"):
        if hasattr(det, attr):
            try:
                cur = getattr(det, attr)
                if isinstance(cur, list):
                    setattr(det, attr, [])
                elif isinstance(cur, dict):
                    setattr(det, attr, {})
            except Exception:
                pass


def _rgb(f): return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def _metric_row(label, yv, rv, unit="", higher_is_better=True):
    try:
        yf, rf = float(yv), float(rv)
        yc = "--green" if (yf >= rf) == higher_is_better else "--red"
        rc = "--green" if (rf >= yf) == higher_is_better else "--red"
    except Exception:
        yc = rc = "--muted"
    fmt = lambda v: f"{float(v):.2f}{unit}" if unit else str(v)
    return f"""<tr style="border-bottom:1px solid #1A2540;">
      <td style="padding:7px 10px;color:#8899BB;font-size:.78rem;">{label}</td>
      <td style="padding:7px 10px;text-align:center;">
        <span style="color:var({yc});font-family:'DM Mono',monospace;font-size:.82rem;">{fmt(yv)}</span>
      </td>
      <td style="padding:7px 10px;text-align:center;">
        <span style="color:var({rc});font-family:'DM Mono',monospace;font-size:.82rem;">{fmt(rv)}</span>
      </td></tr>"""


# ──────────────────────────────────────────────────────────────
#  Chart helpers — identical quality to Report tab
# ──────────────────────────────────────────────────────────────

def _make_donut(cnt_map: Counter, title=""):
    """Apple-style donut chart for class distribution."""
    labels, sizes, colors = [], [], []
    for cn, n in cnt_map.most_common():
        meta = CLASS_META.get(cn, DEFAULT_META)
        labels.append(meta['label'])
        sizes.append(n)
        colors.append(CLS_COLORS.get(cn, "#8899BB"))
    if not sizes:
        return None
    total = sum(sizes)
    fig, ax = plt.subplots(figsize=(4.6, 4.6), facecolor=BG0)
    ax.set_facecolor(BG0)
    wedges, _ = ax.pie(
        sizes, labels=None, colors=colors, startangle=90,
        wedgeprops=dict(linewidth=2.5, edgecolor=BG0, width=0.42),
    )
    ax.text(0,  0.08, str(total),       ha="center", va="center",
            color="white", fontsize=20, fontweight="bold", fontfamily="monospace")
    ax.text(0, -0.25, "observations",   ha="center", va="center",
            color="#5A6A88", fontsize=8)
    legend_labels = [f"{l}  {n}" for l, n in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc="lower center",
              bbox_to_anchor=(0.5, -0.22), ncol=2,
              fontsize=7, framealpha=0, labelcolor="white",
              handlelength=1.1, handleheight=0.8)
    if title:
        ax.set_title(title, color="white", fontsize=9, pad=10, fontweight="600")
    plt.tight_layout(pad=1.4)
    return fig


def _make_radar(cls_cols, df):
    """Spider chart — average person count per class."""
    cats, vals = [], []
    for cn in cls_cols:
        if cn in df.columns:
            meta = CLASS_META.get(cn, DEFAULT_META)
            cats.append(meta["cv_label"])
            vals.append(round(float(df[cn].mean()), 2))
    if len(cats) < 3:
        return None
    N = len(cats)
    angles  = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    vals_r  = vals + vals[:1]
    fig, ax = plt.subplots(figsize=(4.6, 4.6),
                           subplot_kw=dict(polar=True), facecolor=BG0)
    ax.set_facecolor(BG1)
    ax.plot(angles, vals_r, color=COLOR_Y, linewidth=2)
    ax.fill(angles, vals_r, color=COLOR_Y, alpha=0.18)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, color="white", size=7.5)
    ax.tick_params(colors="#5A6A88")
    ax.spines["polar"].set_color("#1A2540")
    ax.yaxis.set_tick_params(labelcolor="#5A6A88", labelsize=6)
    ax.grid(color="#1A2540", linewidth=0.7)
    ax.set_title("Radar — Avg. Persons", color="white", fontsize=9, pad=14)
    plt.tight_layout()
    return fig


def _make_radar_dual(cls_cols, dy, dr):
    """Dual-model radar — YOLO vs RT-DETR overlaid."""
    cats, vals_y, vals_r = [], [], []
    for cn in cls_cols:
        meta = CLASS_META.get(cn, DEFAULT_META)
        vy = float(dy[cn].mean()) if (dy is not None and cn in dy.columns) else 0.0
        vr = float(dr[cn].mean()) if (dr is not None and cn in dr.columns) else 0.0
        if vy > 0 or vr > 0:
            cats.append(meta["cv_label"])
            vals_y.append(round(vy, 2))
            vals_r.append(round(vr, 2))
    if len(cats) < 3:
        return None
    N = len(cats)
    angles    = [n / float(N) * 2 * np.pi for n in range(N)]
    angles   += angles[:1]
    vals_y_r  = vals_y + vals_y[:1]
    vals_r_r  = vals_r + vals_r[:1]
    fig, ax = plt.subplots(figsize=(5.0, 5.0),
                           subplot_kw=dict(polar=True), facecolor=BG0)
    ax.set_facecolor(BG1)
    ax.plot(angles, vals_y_r, color=COLOR_Y, linewidth=2, label="YOLOv8")
    ax.fill(angles, vals_y_r, color=COLOR_Y, alpha=0.15)
    ax.plot(angles, vals_r_r, color=COLOR_R, linewidth=2, label="RT-DETR")
    ax.fill(angles, vals_r_r, color=COLOR_R, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, color="white", size=7.5)
    ax.tick_params(colors="#5A6A88")
    ax.spines["polar"].set_color("#1A2540")
    ax.yaxis.set_tick_params(labelcolor="#5A6A88", labelsize=6)
    ax.grid(color="#1A2540", linewidth=0.7)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0, labelcolor="white")
    ax.set_title("Radar — Avg. Persons (Both Models)", color="white", fontsize=9, pad=14)
    plt.tight_layout()
    return fig


def _make_bar(cls_cols, dy, dr):
    """Grouped horizontal bar — avg per class, both models."""
    labels_b, vals_y, vals_r = [], [], []
    for cn in cls_cols:
        meta = CLASS_META.get(cn, DEFAULT_META)
        vy = float(dy[cn].mean()) if (dy is not None and cn in dy.columns) else 0.0
        vr = float(dr[cn].mean()) if (dr is not None and cn in dr.columns) else 0.0
        if vy > 0 or vr > 0:
            labels_b.append(meta["label"])
            vals_y.append(round(vy, 2))
            vals_r.append(round(vr, 2))
    if not labels_b:
        return None
    n = len(labels_b)
    y_pos = np.arange(n)
    fig, ax = plt.subplots(figsize=(6.5, max(3, n * 0.75)), facecolor=BG0)
    ax.set_facecolor(BG1)
    h = 0.35
    bars_y = ax.barh(y_pos + h/2, vals_y, height=h,
                     color=COLOR_Y, edgecolor=BG0, linewidth=0.5, label="YOLOv8")
    bars_r = ax.barh(y_pos - h/2, vals_r, height=h,
                     color=COLOR_R, edgecolor=BG0, linewidth=0.5, label="RT-DETR")
    ax.bar_label(bars_y, fmt="%.2f", color="white", fontsize=7.5, padding=4)
    ax.bar_label(bars_r, fmt="%.2f", color="white", fontsize=7.5, padding=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, color="white", fontsize=8.5)
    ax.tick_params(colors="white", labelsize=8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Average person count", color="#5A6A88", fontsize=8)
    ax.legend(fontsize=8, framealpha=0, labelcolor="white", loc="lower right")
    ax.set_title("Class-Level Average — Both Models", color="white", fontsize=9)
    plt.tight_layout()
    return fig


def _make_focus_pie_dual(dy, dr):
    """Two side-by-side focus pies (Focused / Distracted / Neutral)."""
    def _counts(df):
        fc = ac = nc = 0
        if df is None or df.empty:
            return fc, ac, nc
        for cn in FOCUS_CLASSES:
            if cn in df.columns: fc += int(df[cn].sum())
        for cn in ALERT_CLASSES:
            if cn in df.columns: ac += int(df[cn].sum())
        for cn in df.columns:
            if cn not in FOCUS_CLASSES and cn not in ALERT_CLASSES \
               and cn not in ("frame","time","total","fps"):
                nc += int(df[cn].sum())
        return fc, ac, nc

    fy, ay, ny = _counts(dy)
    fr, ar, nr = _counts(dr)
    total_y = fy + ay + ny
    total_r = fr + ar + nr
    if total_y == 0 and total_r == 0:
        return None

    labels  = ["Focused", "Distracted", "Neutral"]
    colors  = ["#00E5A0",  "#FF3B5C",    "#FFB800"]
    explode = [0.04, 0.04, 0.02]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), facecolor=BG0)
    for ax, (f, a, n, total, title) in zip(
        axes,
        [(fy, ay, ny, total_y, "YOLOv8 — Focus"),
         (fr, ar, nr, total_r, "RT-DETR — Focus")]
    ):
        ax.set_facecolor(BG0)
        sizes = [f, a, n]
        valid = [(l, s, c, e)
                 for l, s, c, e in zip(labels, sizes, colors, explode) if s > 0]
        if not valid or total == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    color="#5A6A88", fontsize=10, transform=ax.transAxes)
            ax.axis("off"); continue
        lbls_, szs_, clrs_, exps_ = zip(*valid)
        wedges, _, autotexts = ax.pie(
            szs_, labels=None, colors=clrs_, explode=exps_,
            autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
            pctdistance=0.72, startangle=90,
            wedgeprops=dict(linewidth=3, edgecolor=BG0, width=0.52),
        )
        for at in autotexts:
            at.set_color("white"); at.set_fontsize(10); at.set_fontweight("bold")
        ax.text(0, 0.10, str(total), ha="center", va="center",
                color="white", fontsize=20, fontweight="bold", fontfamily="monospace")
        ax.text(0, -0.18, "obs", ha="center", va="center",
                color="#5A6A88", fontsize=8)
        leg_lbl = [f"{l}  ({s/total*100:.1f}%)" for l, s in zip(lbls_, szs_)]
        ax.legend(wedges, leg_lbl, loc="lower center", bbox_to_anchor=(0.5, -0.22),
                  ncol=1, fontsize=7.5, framealpha=0, labelcolor="white")
        ax.set_title(title, color="white", fontsize=9.5, pad=10, fontweight="600")

    plt.tight_layout(pad=2.0)
    return fig


def _make_heatmap_dual(cls_cols, dy, dr):
    """Side-by-side heatmap: per-class avg normalised, YOLO vs RT-DETR."""
    from matplotlib.colors import LinearSegmentedColormap
    present = [cn for cn in cls_cols if
               (dy is not None and cn in dy.columns and dy[cn].sum() > 0) or
               (dr is not None and cn in dr.columns and dr[cn].sum() > 0)]
    if not present:
        return None

    vals_y = [float(dy[cn].mean()) if (dy is not None and cn in dy.columns) else 0.0
              for cn in present]
    vals_r = [float(dr[cn].mean()) if (dr is not None and cn in dr.columns) else 0.0
              for cn in present]
    mat    = np.array([vals_y, vals_r])   # shape (2, n_cls)
    vmax   = max(mat.max(), 1e-6)

    cls_labels = [CLASS_META.get(cn, DEFAULT_META)["label"] for cn in present]
    row_labels = ["YOLOv8", "RT-DETR"]

    cmap = LinearSegmentedColormap.from_list(
        "cmp", ["#0C1018", "#1A3060", "#2F8EFF", "#00E5A0"], N=256)

    fig_w = max(8, len(present) * 1.15 + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, 2.8), facecolor=BG0)
    ax.set_facecolor(BG1)
    im = ax.imshow(mat / vmax, aspect="auto", cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest")

    for i in range(2):
        for j, cn in enumerate(present):
            v = mat[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if (v/vmax) < 0.65 else "#06080F",
                        fontsize=8, fontweight="bold")

    # Top color strip: focus=green, alert=red, neutral=grey
    for j, cn in enumerate(present):
        bc = ("#00E5A0" if cn in FOCUS_CLASSES
              else ("#FF3B5C" if cn in ALERT_CLASSES else "#5A6A88"))
        ax.add_patch(plt.Rectangle(
            (j - 0.5, -0.5), 1.0, 0.15,
            color=bc, transform=ax.transData, clip_on=False, zorder=5
        ))

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(cls_labels, color="white", fontsize=7.5, linespacing=1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(row_labels, color="white", fontsize=9,
                       fontweight="bold")
    # row label colors
    ax.get_yticklabels()[0].set_color(COLOR_Y)
    ax.get_yticklabels()[1].set_color(COLOR_R)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Class Behavior Heatmap (avg. person count per frame)",
                 color="white", fontsize=9, pad=10)
    plt.tight_layout()
    return fig


def _make_timeline_overlay(cls_cols, dy, dr):
    """Stacked time-series: YOLO total detections vs RT-DETR total detections."""
    if dy is None and dr is None:
        return None
    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor=BG0)
    ax.set_facecolor(BG1)
    if dy is not None and "total" in dy.columns and "time" in dy.columns:
        ax.plot(dy["time"], dy["total"], color=COLOR_Y, linewidth=1.5,
                label="YOLOv8 — total detections", alpha=0.9)
    if dr is not None and "total" in dr.columns and "time" in dr.columns:
        ax.plot(dr["time"], dr["total"], color=COLOR_R, linewidth=1.5,
                label="RT-DETR — total detections", alpha=0.9)
    ax.tick_params(colors="white", labelsize=8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Time (s)", color="#5A6A88", fontsize=8)
    ax.set_ylabel("Persons", color="#5A6A88", fontsize=8)
    ax.legend(fontsize=8, framealpha=0, labelcolor="white")
    ax.grid(color="#1A2540", linewidth=0.5, alpha=0.6)
    ax.set_title("Total Detections Over Time", color="white", fontsize=9)
    plt.tight_layout()
    return fig


def _make_inference_violin(ft_y, ft_r):
    """Box-plot comparing per-frame inference times."""
    data  = []
    ticks = []
    if ft_y: data.append(ft_y); ticks.append("YOLOv8")
    if ft_r: data.append(ft_r); ticks.append("RT-DETR")
    if not data:
        return None
    palette = [COLOR_Y, COLOR_R][:len(data)]
    fig, ax = plt.subplots(figsize=(5, 3.5), facecolor=BG0)
    ax.set_facecolor(BG1)
    bp = ax.boxplot(data, patch_artist=True, widths=0.4,
                    medianprops=dict(color="white", linewidth=2),
                    whiskerprops=dict(color="#5A6A88"),
                    capprops=dict(color="#5A6A88"),
                    flierprops=dict(marker="o", color="#5A6A88",
                                   markersize=3, alpha=0.5))
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col + "44")
        patch.set_edgecolor(col)
    ax.set_xticks(range(1, len(ticks)+1))
    ax.set_xticklabels(ticks, color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=8)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Inference time (ms)", color="#5A6A88", fontsize=8)
    ax.set_title("Inference Time Distribution", color="white", fontsize=9)
    ax.grid(axis="y", color="#1A2540", linewidth=0.5)
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────
#  Main render entry
# ──────────────────────────────────────────────────────────────
def render_comparison_tab(output_dir: Path):
    st.markdown("""<style>
    .cmp-hdr{background:linear-gradient(135deg,#06080F,#0C1525);
      border:1px solid #243050;border-radius:12px;padding:18px 24px;
      margin-bottom:18px;position:relative;overflow:hidden;}
    .cmp-hdr::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
      background:linear-gradient(90deg,transparent,#2F8EFF,#C060FF,transparent);}
    .cmp-title{font-size:1.35rem;font-weight:700;
      background:linear-gradient(135deg,#2F8EFF,#C060FF);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
    .status-ok{background:rgba(0,229,160,.08);border:1px solid rgba(0,229,160,.25);
      border-radius:8px;padding:10px 14px;color:#00E5A0;font-size:.8rem;}
    .status-warn{background:rgba(255,184,0,.08);border:1px solid rgba(255,184,0,.25);
      border-radius:8px;padding:10px 14px;color:#FFB800;font-size:.8rem;}
    .cmp-table{width:100%;border-collapse:collapse;font-size:.8rem;}
    .cmp-table th{padding:8px 10px;color:#5A6A88;font-size:.65rem;text-transform:uppercase;
      letter-spacing:1px;border-bottom:1px solid #1A2540;text-align:center;}
    .cmp-table th:first-child{text-align:left;}
    </style>""", unsafe_allow_html=True)

    st.markdown("""<div class="cmp-hdr">
      <div class="cmp-title">⚔️ Model Comparison</div>
      <div style="color:#5A6A88;font-size:.80rem;margin-top:5px;">YOLOv8 ↔ RT-DETR — Side-by-Side Analysis</div>
    </div>""", unsafe_allow_html=True)
    st.caption(f"📦 comparison_tab modül versiyonu: **{__VERSION__}**")

    if RTDETRDetector is None:
        st.error("❌ `rtdetr_detector.py` not found. Copy it to the `utils/` folder.")
        return

    for k, v in [("cmp_rtdetr_det", None), ("cmp_last_result", None), ("cmp_rtdetr_path", None)]:
        if k not in st.session_state:
            st.session_state[k] = v

    col_y, col_r = st.columns(2)

    with col_y:
        st.markdown('<div style="font-size:.65rem;text-transform:uppercase;letter-spacing:1.5px;color:#2F8EFF;font-weight:600;margin-bottom:6px;">🟦 YOLOv8 MODEL</div>', unsafe_allow_html=True)
        sidebar_det = st.session_state.get("detector")
        if sidebar_det is None:
            custom_path = st.session_state.get("custom_model_path")
            if custom_path:
                try:
                    with st.spinner("🧠 Loading YOLO…"):
                        sidebar_det = HybridDetector(custom_model_path=custom_path, use_tracking=True)
                    st.session_state["detector"] = sidebar_det
                except Exception as e:
                    st.warning(f"YOLO could not be loaded: {e}")

        if sidebar_det is not None:
            names = list(getattr(sidebar_det, "_model_names", {}).values())
            cls_str = ", ".join(names[:4]) + ("…" if len(names) > 4 else "")
            st.markdown(f'<div class="status-ok">✅ <b>Active</b> — {sidebar_det.model_info}<br><span style="opacity:.7;font-size:.74rem;">{cls_str}</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-warn">⚠️ Upload <b>best.pt</b> (YOLOv8) from the left panel.</div>', unsafe_allow_html=True)

        yolo_conf = st.slider("YOLO Confidence Threshold", 0.10, 0.85, 0.35, 0.05, key="cmp_yconf")
        if sidebar_det:
            sidebar_det.YOLO_CONF = yolo_conf

    with col_r:
        st.markdown('<div style="font-size:.65rem;text-transform:uppercase;letter-spacing:1.5px;color:#C060FF;font-weight:600;margin-bottom:6px;">🟪 RT-DETR MODEL</div>', unsafe_allow_html=True)
        rtdetr_det = st.session_state.cmp_rtdetr_det

        if rtdetr_det is not None and rtdetr_det._mode != "none":
            st.markdown(f'<div class="status-ok">✅ <b>Active</b> — {rtdetr_det.model_info}</div>', unsafe_allow_html=True)
            # ── Sınıf isimleri uyumsuzluğu uyarısı (DÜZELTME #2) ──
            try:
                rt_names = list(getattr(rtdetr_det, "class_names", []) or [])
                if rt_names:
                    canon_names   = [_canon_class(n) for n in rt_names]
                    unmapped      = [n for n, c in zip(rt_names, canon_names)
                                     if c not in CLASS_META]
                    if unmapped:
                        st.markdown(
                            f'<div class="status-warn">⚠️ Bu RT-DETR sınıfları '
                            f'<code>CLASS_META</code> içinde yok, grafiklerde '
                            f'görünmeyecek: <b>{", ".join(unmapped)}</b>.<br>'
                            f'<span style="opacity:.75">Çözüm: '
                            f'<code>comparison_tab.py</code> içindeki '
                            f'<code>_CLASS_ALIAS</code> tablosuna ekleyin.</span></div>',
                            unsafe_allow_html=True)
                    else:
                        st.caption(f"RT-DETR sınıfları: {', '.join(rt_names)}")
            except Exception:
                pass
            if st.button("🔄 Load different model", key="cmp_rtdetr_reload"):
                st.session_state.cmp_rtdetr_det = None
                st.rerun()
        else:
            rtdetr_file = st.file_uploader("RT-DETR best.pt", type=["pt"], key="cmp_rtdetr_upload",
                help="best.pt trained with: yolo detect train model=rtdetr-l.pt")
            rtdetr_conf = st.slider("RT-DETR Confidence Threshold", 0.10, 0.85, 0.35, 0.05, key="cmp_rconf")
            if rtdetr_file:
                if st.button("🚀 Load RT-DETR", key="cmp_rtdetr_load_btn"):
                    save_path = output_dir / rtdetr_file.name
                    save_path.write_bytes(rtdetr_file.getbuffer())
                    with st.spinner("Loading RT-DETR…"):
                        det_r = RTDETRDetector(model_path=str(save_path), conf_thresh=rtdetr_conf)
                    st.session_state.cmp_rtdetr_det = det_r
                    st.session_state.cmp_rtdetr_path = str(save_path)
                    if det_r._mode != "none":
                        st.success(f"✅ {det_r.model_info}"); st.rerun()
                    else:
                        st.error("❌ Model could not be loaded.")
            else:
                st.info("⬆️ Upload your trained RT-DETR best.pt file.")

        if rtdetr_det and rtdetr_det._mode != "none":
            v = st.slider("RT-DETR Confidence Threshold", 0.10, 0.85, rtdetr_det.CONF_THRESH, 0.05, key="cmp_rconf_live")
            rtdetr_det.set_conf_thresh(v)

    st.markdown("---")
    det_y = st.session_state.get("detector")
    det_r = st.session_state.cmp_rtdetr_det

    if det_y is None and (det_r is None or det_r._mode == "none"):
        st.warning("⬆️ At least one model must be active.")
        return

    mode = st.radio("Comparison Mode", ["🖼️ Single Image", "🎬 Video"], horizontal=True, key="cmp_mode")

    if mode == "🖼️ Single Image":
        img_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png","webp","bmp"], key="cmp_img_upload")
        if not img_file:
            st.info("📤 Upload an image to compare."); return

        frame = cv2.imdecode(np.frombuffer(img_file.read(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("Could not read image."); return

        st.markdown("### 📸 Original")
        st.image(_rgb(frame), width='stretch')
        st.markdown("### 🔬 Model Comparison")

        col_y2, col_r2 = st.columns(2)
        yolo_ann = yolo_res = rcnn_ann = rcnn_res = None
        yolo_ms = rcnn_ms = 0.0

        if det_y:
            t0 = time.time()
            with st.spinner("🟦 YOLOv8 running…"):
                yolo_ann, yolo_res = det_y.analyze_frame(frame.copy())
            yolo_ms = (time.time()-t0)*1000

        if det_r and det_r._mode != "none":
            t0 = time.time()
            with st.spinner("🟪 RT-DETR running…"):
                rcnn_ann, rcnn_res = det_r.analyze_frame(frame.copy())
            rcnn_ms = (time.time()-t0)*1000

        with col_y2:
            st.markdown('<div style="color:#2F8EFF;font-size:.65rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;">🟦 YOLOv8</div>', unsafe_allow_html=True)
            if yolo_ann is not None:
                st.image(_rgb(yolo_ann), width='stretch', caption=f"YOLOv8 · {yolo_ms:.0f}ms")
            else:
                st.info("YOLO not loaded")

        with col_r2:
            st.markdown('<div style="color:#C060FF;font-size:.65rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;">🟪 RT-DETR</div>', unsafe_allow_html=True)
            if rcnn_ann is not None:
                st.image(_rgb(rcnn_ann), width='stretch', caption=f"RT-DETR · {rcnn_ms:.0f}ms")
            else:
                st.info("RT-DETR not loaded")

        if yolo_res and rcnn_res:
            st.markdown("### 📊 Comparison Summary")
            _render_comparison_table(yolo_res, rcnn_res, yolo_ms, rcnn_ms)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dl_c1, dl_c2 = st.columns(2)
        if yolo_ann is not None:
            out_y = output_dir / f"cmp_yolo_{ts}.jpg"
            cv2.imwrite(str(out_y), yolo_ann)
            with open(out_y,"rb") as f:
                dl_c1.download_button("⬇️ Download YOLO", f, file_name=out_y.name, mime="image/jpeg", key="cmp_dl_y_img")
        if rcnn_ann is not None:
            out_r = output_dir / f"cmp_rtdetr_{ts}.jpg"
            cv2.imwrite(str(out_r), rcnn_ann)
            with open(out_r,"rb") as f:
                dl_c2.download_button("⬇️ Download RT-DETR", f, file_name=out_r.name, mime="image/jpeg", key="cmp_dl_r_img")

    else:
        last = st.session_state.cmp_last_result
        if last:
            # Validate files still exist (stale after Streamlit restart)
            y_ok = Path(last.get("out_y_path","")).exists()
            r_ok = Path(last.get("out_r_path","")).exists()
            hist_ok = bool(last.get("hist_y") or last.get("hist_r"))
            if not (y_ok or r_ok or hist_ok):
                st.warning("⚠️ Previous session results are no longer available. Please upload a new video.")
                st.session_state.cmp_last_result = None
                st.rerun()
            _render_video_results(last, output_dir)
            st.markdown("---")
            if st.button("🗑️ Clear & Upload New Video", key="cmp_clear"):
                st.session_state.cmp_last_result = None; st.rerun()
            return

        col_vu, col_vs = st.columns([3,2])
        with col_vu:
            vid_file = st.file_uploader("Upload Video", type=["mp4","avi","mov","mkv","webm"], key="cmp_vid_upload")
        with col_vs:
            skip   = st.slider("Frame Skip", 1, 8, 2, 1, key="cmp_skip")
            prev_v = st.checkbox("Preview", value=True, key="cmp_prev")
            max_fr = st.number_input("Max Frames (0=all)", 0, 10000, 0, 100, key="cmp_maxfr")

        if vid_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(vid_file.read()); tmp_path = tmp.name
            cap_i = cv2.VideoCapture(tmp_path)
            fps_v = cap_i.get(cv2.CAP_PROP_FPS) or 25.0
            tot_v = int(cap_i.get(cv2.CAP_PROP_FRAME_COUNT))
            wv    = int(cap_i.get(cv2.CAP_PROP_FRAME_WIDTH))
            hv    = int(cap_i.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_i.release()
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("🎞️ FPS",f"{fps_v:.1f}"); c2.metric("📐 Size",f"{wv}×{hv}")
            c3.metric("🎬 Frames",tot_v);        c4.metric("⏱️ Duration",f"{tot_v/fps_v:.0f}s")
            if st.button("🚀 START COMPARATIVE ANALYSIS", width='stretch', key="cmp_start"):
                _run_video_comparison(tmp_path, fps_v, tot_v, wv, hv, det_y, det_r, skip, prev_v, max_fr, output_dir)
        else:
            st.info("📤 Upload a video to compare.")


def _render_comparison_table(yolo_res, rcnn_res, yolo_ms, rcnn_ms):
    all_cls = list(dict.fromkeys(list(yolo_res.by_class.keys()) + list(rcnn_res.by_class.keys())))
    rows = (_metric_row("Detected Persons", yolo_res.total, rcnn_res.total)
          + _metric_row("Inference Time (ms)", yolo_ms, rcnn_ms, unit="ms", higher_is_better=False)
          + _metric_row("Alert Count", len(yolo_res.alerts), len(rcnn_res.alerts)))
    for cn in all_cls:
        meta = CLASS_META.get(cn, DEFAULT_META)
        rows += _metric_row(f"{meta['emoji']} {meta['label']}", yolo_res.by_class.get(cn,0), rcnn_res.by_class.get(cn,0))
    speed_w = "YOLO" if yolo_ms < rcnn_ms else "RT-DETR"
    det_w   = "YOLO" if yolo_res.total >= rcnn_res.total else "RT-DETR"
    st.markdown(f"""<table class="cmp-table">
      <thead><tr><th style="text-align:left;">Metric</th>
      <th style="color:#2F8EFF;">🟦 YOLOv8</th>
      <th style="color:#C060FF;">🟪 RT-DETR</th></tr></thead>
      <tbody>{rows}</tbody></table>
      <div style="margin-top:12px;font-size:.78rem;color:#5A6A88;">
        ⚡ Speed: <b>{speed_w}</b> &nbsp;|&nbsp; 👥 Detections: <b>{det_w}</b></div>
    """, unsafe_allow_html=True)


def _run_video_comparison(tmp_path, fps_v, tot_v, wv, hv, det_y, det_r, skip, prev_v, max_fr, output_dir):
    # ─────────────────────────────────────────────────────────────
    # DÜZELTME #1: Detector smooth buffer'larını sıfırla
    # Önceki sekmelerden (Live Camera, Demo Video) kalan medyan
    # filtresi yeni tespitleri 0'a yumuşatmasın.
    # ─────────────────────────────────────────────────────────────
    _reset_detector_buffers(det_y)
    _reset_detector_buffers(det_r)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_y_p = str(output_dir / f"cmp_yolo_{ts}.mp4")
    out_r_p = str(output_dir / f"cmp_rtdetr_{ts}.mp4")
    wrt_y = cv2.VideoWriter(out_y_p, fourcc, fps_v, (wv,hv)) if det_y else None
    wrt_r = cv2.VideoWriter(out_r_p, fourcc, fps_v, (wv,hv)) if det_r else None

    cap = cv2.VideoCapture(tmp_path)
    prog = st.progress(0.0, "Starting…")
    limit = int(max_fr) if max_fr else tot_v
    col_py, col_pr = st.columns(2)
    ph_y = col_py.empty(); ph_r = col_pr.empty()
    hist_y,hist_r,fps_yl,fps_rl,det_yl,det_rl,ft_y,ft_r = [],[],[],[],[],[],[],[]
    fi=0; t0=time.time()

    while fi < limit:
        ok, frame = cap.read()
        if not ok: break
        if fi % skip != 0: fi+=1; continue
        t_sn = round(fi / fps_v, 2)
        ann_y = ann_r = frame.copy()

        # Pre-fill all known class keys with 0 so every row has the same columns
        _zero_cls = {cn: 0 for cn in CLASS_META}  # int 0, JSON-safe

        if det_y:
            ts2=time.time(); ann_y,res_y=det_y.analyze_frame(frame.copy()); ft_y.append((time.time()-ts2)*1000)
            if wrt_y: wrt_y.write(ann_y)
            # DÜZELTME #2: by_class anahtarlarını canonical isimlere çevir
            by_cls_y = _normalize_by_class(getattr(res_y, "by_class", {}) or {})
            r={**_zero_cls,"frame":int(fi),"time":float(t_sn),
               "total":int(res_y.total),"fps":float(res_y.fps)}
            r.update({k: int(v) for k, v in by_cls_y.items()})
            hist_y.append(r); fps_yl.append(float(res_y.fps)); det_yl.append(int(res_y.total))

        if det_r and det_r._mode != "none":
            ts2=time.time(); ann_r,res_r=det_r.analyze_frame(frame.copy()); ft_r.append((time.time()-ts2)*1000)
            if wrt_r: wrt_r.write(ann_r)
            # DÜZELTME #2: RT-DETR by_class'ı da normalize et
            by_cls_r = _normalize_by_class(getattr(res_r, "by_class", {}) or {})
            r={**_zero_cls,"frame":int(fi),"time":float(t_sn),
               "total":int(res_r.total),"fps":float(res_r.fps)}
            r.update({k: int(v) for k, v in by_cls_r.items()})
            hist_r.append(r); fps_rl.append(float(res_r.fps)); det_rl.append(int(res_r.total))

        step=max(1,min(tot_v,limit)//200)
        if fi%step==0:
            pct=fi/max(min(tot_v,limit),1); eta=(time.time()-t0)/max(fi,1)*(min(tot_v,limit)-fi)
            prog.progress(pct,f"{pct*100:.1f}%  ·  {fi} frames  ·  ETA:{eta:.0f}s")
            if prev_v and fi%(step*2)==0:
                ph_y.image(_rgb(ann_y),width='stretch',caption="YOLO")
                ph_r.image(_rgb(ann_r),width='stretch',caption="RT-DETR")
        fi+=1

    cap.release()
    if wrt_y: wrt_y.release()
    if wrt_r: wrt_r.release()
    prog.progress(1.0,"✅ Complete!")

    # ─────────────────────────────────────────────────────────────
    # DÜZELTME #3: DEBUG paneli — gerçekten ne tespit edildi?
    # Eğer toplam>0 ama sınıf sayıları=0 ise sorun belli olur.
    # ─────────────────────────────────────────────────────────────
    with st.expander("🔍 DEBUG — Tespit özet (grafiklerin neden boş olabileceğini görmek için)", expanded=False):
        cd1, cd2 = st.columns(2)
        with cd1:
            st.markdown("**🟦 YOLOv8**")
            total_y_sum = sum(r["total"] for r in hist_y)
            cls_y_sum   = {cn: sum(r.get(cn, 0) for r in hist_y) for cn in CLASS_META}
            cls_y_nz    = {k: v for k, v in cls_y_sum.items() if v > 0}
            st.write(f"İşlenen frame: **{len(hist_y)}**")
            st.write(f"`total` toplamı: **{total_y_sum}**")
            st.write(f"Sınıf bazında (>0): {cls_y_nz if cls_y_nz else '⚠️ HEPSI 0 — by_class boş geliyor!'}")
        with cd2:
            st.markdown("**🟪 RT-DETR**")
            total_r_sum = sum(r["total"] for r in hist_r)
            cls_r_sum   = {cn: sum(r.get(cn, 0) for r in hist_r) for cn in CLASS_META}
            cls_r_nz    = {k: v for k, v in cls_r_sum.items() if v > 0}
            st.write(f"İşlenen frame: **{len(hist_r)}**")
            st.write(f"`total` toplamı: **{total_r_sum}**")
            st.write(f"Sınıf bazında (>0): {cls_r_nz if cls_r_nz else '⚠️ HEPSI 0 — by_class boş geliyor!'}")

        # Genel teşhis
        any_y = bool(cls_y_nz)
        any_r = bool(cls_r_nz)
        if (hist_y and total_y_sum == 0) or (hist_r and total_r_sum == 0):
            st.error("❌ Bir model hiç tespit yapmadı. Confidence threshold'u düşürün (ör. 0.20) "
                     "veya yüklediğiniz modelin doğru `best.pt` olduğundan emin olun.")
        elif (hist_y and total_y_sum > 0 and not any_y) or (hist_r and total_r_sum > 0 and not any_r):
            st.warning("⚠️ Tespit yapıldı ama sınıf bazında 0 — büyük ihtimalle modelin sınıf isimleri "
                       "`CLASS_META` içinde yok. Yukarıdaki RT-DETR uyarısını kontrol edin.")
        elif not hist_y and not hist_r:
            st.error("❌ Hiç frame işlenmedi. Frame Skip'i 1'e indirin veya videonuzu kontrol edin.")
        else:
            st.success("✅ Veri normal görünüyor — grafikler dolmalı.")

    def avg(lst): return float(np.mean(lst)) if lst else 0.0
    report={"timestamp":ts,"total_frames":fi,
            "yolo":{"avg_fps":round(avg(fps_yl),2),"avg_inference_ms":round(avg(ft_y),2),"avg_detections":round(avg(det_yl),2)},
            "rtdetr":{"avg_fps":round(avg(fps_rl),2),"avg_inference_ms":round(avg(ft_r),2),"avg_detections":round(avg(det_rl),2)},
            "yolo_history":hist_y,"rtdetr_history":hist_r}
    jp=str(output_dir/f"cmp_report_{ts}.json")
    with open(jp,"w",encoding="utf-8") as jf: json.dump(report,jf,ensure_ascii=False,indent=2)
    # Store everything in JSON; session_state only keeps paths + scalars
    # This avoids numpy dtype issues and rerun memory loss
    st.session_state.cmp_last_result={
        "out_y_path":out_y_p,"out_r_path":out_r_p,"json_path":jp,
        "total_frames":fi,
        "avg_fps_y":avg(fps_yl),"avg_fps_r":avg(fps_rl),
        "avg_ms_y":avg(ft_y),"avg_ms_r":avg(ft_r),
        "avg_det_y":avg(det_yl),"avg_det_r":avg(det_rl),
        "frame_times_y":[float(x) for x in ft_y],
        "frame_times_r":[float(x) for x in ft_r]}
    st.rerun()


def _make_focus_score_bar_dual(dy, dr):
    """Comparative focus score bar — YOLO (blue) vs RT-DETR (purple) per class group."""
    def _scores(df, label, color):
        if df is None or df.empty:
            return None
        fc = sum(int(df[cn].sum()) for cn in FOCUS_CLASSES if cn in df.columns)
        ac = sum(int(df[cn].sum()) for cn in ALERT_CLASSES if cn in df.columns)
        sk = {"frame","time","total","fps"} | FOCUS_CLASSES | ALERT_CLASSES
        nc = sum(int(df[cn].sum()) for cn in df.columns if cn not in sk)
        total = max(fc + ac + nc, 1)
        return {
            "label": label, "color": color,
            "Focused":    round(fc / total * 100, 1),
            "Distracted": round(ac / total * 100, 1),
            "Neutral":    round(nc / total * 100, 1),
        }
    rows = [r for r in [_scores(dy,"YOLOv8",COLOR_Y),
                        _scores(dr,"RT-DETR",COLOR_R)] if r]
    if not rows:
        return None
    cats      = ["Focused", "Distracted", "Neutral"]
    cat_cols  = ["#00E5A0", "#FF3B5C",    "#FFB800"]
    x         = np.arange(len(rows))
    w         = 0.25
    fig, ax   = plt.subplots(figsize=(6.5, 3.8), facecolor=BG0)
    ax.set_facecolor(BG1)
    for i, (cat, cc) in enumerate(zip(cats, cat_cols)):
        vals  = [r[cat] for r in rows]
        bars  = ax.bar(x + i*w, vals, width=w, color=cc,
                       edgecolor=BG0, linewidth=0.5, label=cat)
        ax.bar_label(bars, fmt="%.1f%%", color="white", fontsize=7.5, padding=3)
    ax.set_xticks(x + w)
    ax.set_xticklabels([r["label"] for r in rows], color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=8)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Share (%)", color="#5A6A88", fontsize=8)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=8, framealpha=0, labelcolor="white", loc="upper right")
    ax.set_title("Focus / Distracted / Neutral — Both Models", color="white", fontsize=9)
    ax.grid(axis="y", color="#1A2540", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    return fig


def _make_class_timeline_dual(all_cls, dy, dr):
    """Stacked area / line per class, YOLO vs RT-DETR — one subplot each."""
    present = [cn for cn in all_cls if
               (dy is not None and cn in dy.columns and dy[cn].sum() > 0) or
               (dr is not None and cn in dr.columns and dr[cn].sum() > 0)]
    if not present:
        return None
    n   = len(present)
    fig, axes = plt.subplots(n, 2, figsize=(11, max(3, n * 1.3)),
                             sharex=False, facecolor=BG0)
    if n == 1:
        axes = [axes]
    for row_ax, cn in zip(axes, present):
        meta  = CLASS_META.get(cn, DEFAULT_META)
        cls_c = CLS_COLORS.get(cn, "#8899BB")
        for ax, df, mdl_lbl, mdl_col in [
            (row_ax[0], dy, "YOLOv8", COLOR_Y),
            (row_ax[1], dr, "RT-DETR", COLOR_R),
        ]:
            ax.set_facecolor(BG1)
            ax.spines[:].set_visible(False)
            ax.tick_params(colors="#5A6A88", labelsize=6)
            if df is not None and cn in df.columns and "time" in df.columns:
                ax.fill_between(df["time"], df[cn],
                                color=cls_c, alpha=0.25)
                ax.plot(df["time"], df[cn], color=cls_c, linewidth=1.3)
                ax.set_ylabel("Persons", color="#5A6A88", fontsize=6.5)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        color="#5A6A88", fontsize=8, transform=ax.transAxes)
            ax.set_title(
                f"{meta['label']}  ·  {mdl_lbl}",
                color="white", fontsize=7.5, pad=4,
                fontweight="600"
            )
            ax.grid(color="#1A2540", linewidth=0.4, alpha=0.6)
    plt.suptitle("Per-Class Behavior Timeline — Both Models",
                 color="white", fontsize=10, fontweight="700", y=1.01)
    plt.tight_layout(h_pad=1.2, w_pad=1.0)
    return fig


def _make_detection_density_dual(all_cls, dy, dr):
    """Normalised detection density heatmap per class × time bucket, side by side."""
    from matplotlib.colors import LinearSegmentedColormap
    present = [cn for cn in all_cls if
               (dy is not None and cn in dy.columns and dy[cn].sum() > 0) or
               (dr is not None and cn in dr.columns and dr[cn].sum() > 0)]
    if not present:
        return None
    BUCKETS = 20

    def _bucket_mat(df):
        if df is None or df.empty or "time" not in df.columns:
            return np.zeros((len(present), BUCKETS))
        t_min, t_max = df["time"].min(), df["time"].max()
        span  = max(t_max - t_min, 1e-6)
        mat   = np.zeros((len(present), BUCKETS))
        for j, cn in enumerate(present):
            if cn not in df.columns:
                continue
            for b in range(BUCKETS):
                t0_ = t_min + b / BUCKETS * span
                t1_ = t_min + (b + 1) / BUCKETS * span
                mask = (df["time"] >= t0_) & (df["time"] < t1_)
                mat[j, b] = float(df.loc[mask, cn].mean()) if mask.any() else 0.0
        return mat

    mat_y = _bucket_mat(dy)
    mat_r = _bucket_mat(dr)
    vmax  = max(mat_y.max(), mat_r.max(), 1e-6)
    cmap  = LinearSegmentedColormap.from_list(
        "dens", ["#0C1018", "#1A3060", "#2F8EFF", "#00E5A0"], N=256)
    cls_labels = [CLASS_META.get(cn, DEFAULT_META)["label"] for cn in present]

    fig, (ax_y, ax_r) = plt.subplots(1, 2, figsize=(12, max(3, len(present)*0.55 + 1.5)),
                                      facecolor=BG0, sharey=True)
    for ax, mat, title, tc in [(ax_y, mat_y, "YOLOv8", COLOR_Y),
                                (ax_r, mat_r, "RT-DETR", COLOR_R)]:
        ax.set_facecolor(BG1)
        ax.imshow(mat / vmax, aspect="auto", cmap=cmap, vmin=0, vmax=1,
                  interpolation="nearest", origin="upper")
        ax.set_xticks([0, BUCKETS//2, BUCKETS-1])
        ax.set_xticklabels(["Start", "Mid", "End"], color="#5A6A88", fontsize=7)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, color=tc, fontsize=9.5, pad=8, fontweight="700")
    ax_y.set_yticks(range(len(present)))
    ax_y.set_yticklabels(cls_labels, color="white", fontsize=8)
    plt.suptitle("Detection Density Over Time (per class)",
                 color="white", fontsize=10, fontweight="700")
    plt.tight_layout()
    return fig


def _render_video_results(res, output_dir):
    import pandas as pd
    # Force Agg backend (Windows-safe, no display needed)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": BG0,
        "axes.facecolor":   BG1,
        "text.color":       "white",
        "axes.labelcolor":  "#5A6A88",
        "xtick.color":      "white",
        "ytick.color":      "white",
        "font.family":      "DejaVu Sans",
    })
    st.success("✅ Comparison complete!")

    # ── Summary cards ────────────────────────────────────────────
    st.markdown("### 📊 Overall Summary")
    cy, cr = st.columns(2)

    def _card(col, title, color, avg_fps, avg_ms, avg_det):
        with col:
            st.markdown(f"""<div style="background:#0C1018;border:1px solid {color}33;
              border-radius:10px;padding:16px;">
              <div style="color:{color};font-weight:700;margin-bottom:12px;">{title}</div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;">
                <div style="text-align:center;">
                  <div style="font-size:.6rem;color:#5A6A88;">Avg. FPS</div>
                  <div style="font-size:1.3rem;font-weight:700;color:{color};">{avg_fps:.1f}</div></div>
                <div style="text-align:center;">
                  <div style="font-size:.6rem;color:#5A6A88;">ms/frame</div>
                  <div style="font-size:1.3rem;font-weight:700;color:{color};">{avg_ms:.0f}</div></div>
                <div style="text-align:center;">
                  <div style="font-size:.6rem;color:#5A6A88;">Avg. Det.</div>
                  <div style="font-size:1.3rem;font-weight:700;color:{color};">{avg_det:.1f}</div></div>
              </div></div>""", unsafe_allow_html=True)

    _card(cy, "YOLOv8",  COLOR_Y, res["avg_fps_y"], res["avg_ms_y"], res["avg_det_y"])
    _card(cr, "RT-DETR", COLOR_R, res["avg_fps_r"], res["avg_ms_r"], res["avg_det_r"])

    # ── Load history from JSON (avoids numpy dtype issues & rerun memory loss) ──
    skip_c = {"frame", "time", "total", "fps"}
    hy, hr = [], []
    jp = res.get("json_path", "")
    json_load_error = None
    json_exists = bool(jp) and Path(jp).exists()
    if json_exists:
        try:
            with open(jp, encoding="utf-8") as _jf:
                _report = json.load(_jf)
            hy = _report.get("yolo_history",   [])
            hr = _report.get("rtdetr_history", [])
        except Exception as _e:
            json_load_error = str(_e)
            st.warning(f"Could not load history from JSON: {_e}")

    # ─────────────────────────────────────────────────────────────
    # 🚨 ZORUNLU TEŞHİS PANELİ — HER ZAMAN GÖRÜNÜR
    # Grafiklerin neden boş olduğunu kullanıcıya net göstermek için.
    # ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🩺 Veri Teşhisi (Grafiklerden önce)")

    diag_cols = st.columns(4)
    diag_cols[0].metric("📁 JSON dosyası",
                         "✅ Var" if json_exists else "❌ Yok",
                         help=jp if jp else "(yok)")
    diag_cols[1].metric("🟦 YOLO satır",  len(hy))
    diag_cols[2].metric("🟪 RT-DETR satır", len(hr))
    total_classes_with_data = 0
    if hy:
        for cn in CLASS_META:
            if any(r.get(cn, 0) > 0 for r in hy):
                total_classes_with_data += 1
    if hr:
        for cn in CLASS_META:
            if any(r.get(cn, 0) > 0 for r in hr):
                total_classes_with_data += 1
    diag_cols[3].metric("🎯 Dolu sınıf kolonu", total_classes_with_data)

    # Detaylı teşhis
    if not hy and not hr:
        st.error(
            "❌ **JSON tarihçesi tamamen boş.**\n\n"
            "Bu, ya `_run_video_comparison` hiç çalışmadığı (eski cache'lenmiş "
            "sonucu görüyorsun) ya da analiz sırasında hiç frame işlenmediği anlamına gelir.\n\n"
            "**Çözüm:**\n"
            "1. Aşağıdaki `🗑️ Clear & Upload New Video` butonuna BAS\n"
            "2. Streamlit'i tamamen kapat (Ctrl+C) ve yeniden başlat: `streamlit run app.py`\n"
            "3. Yeni bir video yükleyip tekrar dene"
        )
    else:
        # Sınıf bazında gerçek toplamlar
        with st.expander("📋 Ham veri özeti (genişlet)", expanded=True):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**🟦 YOLOv8 sınıf toplamları (JSON'dan)**")
                if not hy:
                    st.write("⚠️ Tarihçe boş")
                else:
                    sums_y = {cn: sum(r.get(cn, 0) for r in hy) for cn in CLASS_META}
                    sums_y_nz = {k: v for k, v in sums_y.items() if v > 0}
                    total_persons = sum(r.get("total", 0) for r in hy)
                    st.write(f"`total` (kişi tespitleri toplamı): **{total_persons}**")
                    if sums_y_nz:
                        st.write(f"Dolu sınıflar: {sums_y_nz}")
                    else:
                        st.error("⚠️ Sınıf kolonları HEPSI 0 — by_class normalleştirme tutmadı veya hiç tespit yok")
                    # İlk satırın yapısı
                    st.caption(f"İlk satırın anahtarları: `{list(hy[0].keys())[:15]}`")
            with d2:
                st.markdown("**🟪 RT-DETR sınıf toplamları (JSON'dan)**")
                if not hr:
                    st.write("⚠️ Tarihçe boş")
                else:
                    sums_r = {cn: sum(r.get(cn, 0) for r in hr) for cn in CLASS_META}
                    sums_r_nz = {k: v for k, v in sums_r.items() if v > 0}
                    total_persons = sum(r.get("total", 0) for r in hr)
                    st.write(f"`total` (kişi tespitleri toplamı): **{total_persons}**")
                    if sums_r_nz:
                        st.write(f"Dolu sınıflar: {sums_r_nz}")
                    else:
                        st.error("⚠️ Sınıf kolonları HEPSI 0")
                    st.caption(f"İlk satırın anahtarları: `{list(hr[0].keys())[:15]}`")

    # Force re-analyze butonu — eski cache'lenmiş sonucu temizler
    if st.button("🔄 Eski sonucu temizle ve yeni video yükle",
                 key="cmp_force_clear", type="primary"):
        st.session_state.cmp_last_result = None
        st.rerun()
    st.markdown("---")

    def _build_df(hist):
        """Build normalised DataFrame: ensure all CLASS_META keys exist as columns."""
        if not hist:
            return None
        df = pd.DataFrame(hist).fillna(0)
        for cn in CLASS_META:
            if cn not in df.columns:
                df[cn] = 0
        if "time" not in df.columns and "frame" in df.columns:
            df["time"] = df["frame"]
        # Cast all class cols to float (guards against mixed numpy/int types)
        for cn in CLASS_META:
            if cn in df.columns:
                df[cn] = df[cn].astype(float)
        return df

    dy = _build_df(hy)
    dr = _build_df(hr)

    # ─────────────────────────────────────────────────────────────
    # DÜZELTME #4: Erken teşhis — DataFrame yüklendi mi, dolu mu?
    # ─────────────────────────────────────────────────────────────
    diag_msgs = []
    if dy is None and dr is None:
        st.error("❌ Hiç tarihçe verisi yüklenemedi. JSON dosyası boş veya bozuk olabilir. "
                 "Yeni bir karşılaştırma çalıştırın.")
        return

    for name, df in [("YOLO", dy), ("RT-DETR", dr)]:
        if df is None:
            continue
        cls_sums = {cn: float(df[cn].sum()) for cn in CLASS_META if cn in df.columns}
        nz = sum(1 for v in cls_sums.values() if v > 0)
        if nz == 0 and df.get("total", pd.Series([0])).sum() > 0:
            diag_msgs.append(
                f"⚠️ **{name}**: `total` toplamı pozitif ama sınıf kolonları hep 0. "
                f"Model sınıf isimleri `CLASS_META` ile eşleşmiyor olabilir.")
        elif nz == 0:
            diag_msgs.append(
                f"❌ **{name}**: hiç tespit yapılmadı (tüm satırlar 0). "
                f"Confidence threshold'u düşürün.")

    if diag_msgs:
        for m in diag_msgs:
            st.warning(m)

    # all_cls: union of actually-active classes from both models
    # Fall back to full CLASS_META key list if both DataFrames are empty
    detected_cls = list(dict.fromkeys(
        [c for c in (dy.columns if dy is not None else []) if c not in skip_c] +
        [c for c in (dr.columns if dr is not None else []) if c not in skip_c]
    ))
    # Keep only classes that had at least one detection in either model
    all_cls = [c for c in detected_cls if (
        (dy is not None and c in dy.columns and dy[c].sum() > 0) or
        (dr is not None and c in dr.columns and dr[c].sum() > 0)
    )]
    # If nothing detected at all, show all known classes
    if not all_cls:
        all_cls = list(CLASS_META.keys())

    # ══════════════════════════════════════════════════════════════
    #  SECTION 1 — Time-Series
    # ══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("## 📈 Time-Series Analysis")

    tab_fps, tab_det, tab_ms_ts = st.tabs(["⚡ FPS", "👥 Detections", "⏱️ ms/frame"])
    with tab_fps:
        data = {}
        if hy: data["YOLO FPS"]   = dy.set_index("time")["fps"]
        if hr: data["RTDETR FPS"] = dr.set_index("time")["fps"]
        if data: st.line_chart(pd.DataFrame(data))
    with tab_det:
        data = {}
        if hy: data["YOLO Detections"]   = dy.set_index("time")["total"]
        if hr: data["RTDETR Detections"]  = dr.set_index("time")["total"]
        if data: st.line_chart(pd.DataFrame(data))
    with tab_ms_ts:
        data = {}
        if res.get("frame_times_y"): data["YOLO ms"]   = res["frame_times_y"]
        if res.get("frame_times_r"): data["RTDETR ms"]  = res["frame_times_r"]
        if data: st.line_chart(pd.DataFrame(data))

    # ══════════════════════════════════════════════════════════════
    #  SECTION 2 — Visual Analysis (matches Reports tab quality)
    # ══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("## 📊 Visual Analysis")

    # ─────────────────────────────────────────────────────────────
    # 🧪 DUMMY GRAFİK TESTİ — matplotlib + streamlit çalışıyor mu?
    # Eğer aşağıdaki sarı bar görünüyor ama "Hello chart" görünmüyorsa,
    # matplotlib backend'i bu kurulumda bozuk demektir.
    # Bu blok her şeyden önce gelmeli ki diğer hatalardan etkilenmesin.
    # ─────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="background:rgba(255,184,0,.08);border:1px solid rgba(255,184,0,.3);'
        'border-radius:8px;padding:12px;margin:12px 0;color:#FFB800;font-size:.85rem;">'
        '🧪 <b>Tanı testi:</b> Aşağıdaki test grafiği (kırmızı çizgi + 4 nokta) görünmüyorsa, '
        '<u>matplotlib bu kurulumda Streamlit\'e figür gönderemiyor</u> demektir. '
        'Bu durumda diğer grafiklerin de görünmemesi normaldir.'
        '</div>',
        unsafe_allow_html=True,
    )
    try:
        import sys
        import matplotlib as _mpl_mod
        # Versiyon ve modül yolu — yeni dosyanın yüklü olduğunu doğrulamak için
        st.caption(
            f"🔧 matplotlib={_mpl_mod.__version__} · "
            f"backend={_mpl_mod.get_backend()} · "
            f"comparison_tab modülü: {__file__ if '__file__' in globals() else 'bilinmiyor'}"
        )
        _test_fig, _test_ax = plt.subplots(figsize=(6, 2), facecolor=BG0)
        _test_ax.set_facecolor(BG1)
        _test_ax.plot([1, 2, 3, 4], [1, 4, 2, 3],
                      color="#FF3B5C", marker="o", markersize=10, linewidth=2)
        _test_ax.set_title("matplotlib test çizimi — bunu görüyorsanız diğer grafikler de gelmeli",
                           color="white", fontsize=9)
        _test_ax.tick_params(colors="white")
        for s in _test_ax.spines.values():
            s.set_visible(False)
        st.pyplot(_test_fig, width='stretch')
        plt.close(_test_fig)
        st.success("✅ matplotlib testi BAŞARILI — yukarıdaki kırmızı çizgi göründüyse diğer grafikler de gelmeli.")
    except Exception as _e:
        st.error(f"❌ matplotlib testi BAŞARISIZ: `{type(_e).__name__}: {_e}`")
        import traceback
        st.code(traceback.format_exc(), language="python")

    # Grafik render yardımcısı — hatayı gizleme, ekrana yaz
    def _safe_render(fn_name, fn, *args, info_msg="No data."):
        try:
            fig = fn(*args)
        except Exception as e:
            import traceback
            st.error(f"❌ `{fn_name}` çöktü: `{type(e).__name__}: {e}`")
            with st.expander(f"📜 {fn_name} traceback"):
                st.code(traceback.format_exc(), language="python")
            return False
        if fig is None:
            st.info(f"ℹ️ `{fn_name}` veri yok döndü ({info_msg})")
            return False
        try:
            st.pyplot(fig, width='stretch')
            plt.close(fig)
            return True
        except Exception as e:
            st.error(f"❌ `{fn_name}` çizilemedi: `{type(e).__name__}: {e}`")
            return False

    # ── Row A: Detection timeline overlay + Inference box-plot ───
    col_tl, col_vio = st.columns([2, 1])
    with col_tl:
        st.markdown("**📉 Total Detections Over Time**")
        _safe_render("_make_timeline_overlay", _make_timeline_overlay,
                     all_cls, dy, dr,
                     info_msg="dy ve dr ikisi de None")
    with col_vio:
        st.markdown("**⏱️ Inference Time Distribution**")
        _safe_render("_make_inference_violin", _make_inference_violin,
                     res.get("frame_times_y", []), res.get("frame_times_r", []),
                     info_msg="frame_times listeleri boş")

    # ── Row B: Focus pie dual ────────────────────────────────────
    st.markdown("**🎯 Focus Distribution — Both Models**")
    _safe_render("_make_focus_pie_dual", _make_focus_pie_dual, dy, dr,
                 info_msg="hiçbir focus/alert/neutral sınıfta tespit yok")

    # ── Row C: Focus score grouped bar ──────────────────────────
    st.markdown("**📊 Focus / Distracted / Neutral Share — Both Models**")
    _safe_render("_make_focus_score_bar_dual", _make_focus_score_bar_dual, dy, dr,
                 info_msg="DataFrame boş")

    # ── Row D: Dual radar + grouped class bar ───────────────────
    col_rad, col_gbar = st.columns([1, 1.3])
    with col_rad:
        st.markdown("**🕸️ Radar — Avg. Persons per Class**")
        _safe_render("_make_radar_dual", _make_radar_dual, all_cls, dy, dr,
                     info_msg="3'ten az aktif sınıf var")
    with col_gbar:
        st.markdown("**📊 Class Average — Both Models**")
        _safe_render("_make_bar", _make_bar, all_cls, dy, dr,
                     info_msg="hiçbir sınıfta tespit yok")

    # ── Row E: Behavior heatmap (full width) ─────────────────────
    st.markdown("**🌡️ Class Behavior Heatmap — Both Models**")
    _safe_render("_make_heatmap_dual", _make_heatmap_dual, all_cls, dy, dr,
                 info_msg="hiçbir sınıf > 0 toplam değil")

    # ── Row F: Detection density heatmap (per class × time) ──────
    st.markdown("**🔥 Detection Density Map — Both Models**")
    _safe_render("_make_detection_density_dual", _make_detection_density_dual,
                 all_cls, dy, dr,
                 info_msg="hiçbir sınıf > 0 toplam değil")

    # ── Row G: Per-class behavior timeline (all classes) ─────────
    st.markdown("**📈 Per-Class Timeline — Both Models**")
    _safe_render("_make_class_timeline_dual", _make_class_timeline_dual,
                 all_cls, dy, dr,
                 info_msg="hiçbir sınıf > 0 toplam değil")

    # ── Row H: Donut charts (per model) ──────────────────────────
    st.markdown("**🍩 Class Distribution Donuts**")
    col_dy, col_dr = st.columns(2)
    with col_dy:
        if dy is not None:
            cnt_y = Counter({cn: int(dy[cn].sum())
                             for cn in all_cls if cn in dy.columns})
            cnt_y = Counter({k: v for k, v in cnt_y.items() if v > 0})
            if cnt_y:
                _safe_render("_make_donut(YOLO)", _make_donut, cnt_y, "YOLOv8",
                             info_msg="YOLO Counter boş")
            else:
                st.info("ℹ️ YOLO donut: tespit yok")
    with col_dr:
        if dr is not None:
            cnt_r = Counter({cn: int(dr[cn].sum())
                             for cn in all_cls if cn in dr.columns})
            cnt_r = Counter({k: v for k, v in cnt_r.items() if v > 0})
            if cnt_r:
                _safe_render("_make_donut(RT-DETR)", _make_donut, cnt_r, "RT-DETR",
                             info_msg="RT-DETR Counter boş")
            else:
                st.info("ℹ️ RT-DETR donut: tespit yok")

    # ══════════════════════════════════════════════════════════════
    #  SECTION 3 — Class-Level Table
    # ══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("## 🏷️ Class-Level Averages")
    rows_html = ""
    for cn in all_cls:
        meta = CLASS_META.get(cn, DEFAULT_META)
        ya = float(dy[cn].mean()) if (dy is not None and cn in dy) else 0.0
        ra = float(dr[cn].mean()) if (dr is not None and cn in dr) else 0.0
        ym = int(dy[cn].max())    if (dy is not None and cn in dy) else 0
        rm = int(dr[cn].max())    if (dr is not None and cn in dr) else 0
        w  = "🟦" if ya > ra else ("🟪" if ra > ya else "🤝")
        rows_html += f"""<tr style="border-bottom:1px solid #1A2540;">
          <td style="padding:8px 10px;font-size:.78rem;">{meta['emoji']} {meta['label']}</td>
          <td style="padding:8px 10px;text-align:center;color:#2F8EFF;
              font-family:'DM Mono',monospace;font-size:.8rem;">{ya:.2f} (max {ym})</td>
          <td style="padding:8px 10px;text-align:center;color:#C060FF;
              font-family:'DM Mono',monospace;font-size:.8rem;">{ra:.2f} (max {rm})</td>
          <td style="padding:8px 10px;text-align:center;">{w}</td></tr>"""
    st.markdown(f"""<table class="cmp-table"><thead><tr>
      <th style="text-align:left;">Class</th>
      <th style="color:#2F8EFF;">🟦 YOLO Avg.</th>
      <th style="color:#C060FF;">🟪 RT-DETR Avg.</th>
      <th>Winner</th></tr></thead><tbody>{rows_html}</tbody></table>""",
      unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  SECTION 4 — Analyzed Videos & Downloads
    # ══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 🎬 Analyzed Videos")
    vc_y, vc_r = st.columns(2)
    for path, col, lbl, key in [
        (res["out_y_path"], vc_y, "YOLO",    "cmp_dl_vy"),
        (res["out_r_path"], vc_r, "RT-DETR", "cmp_dl_vr"),
    ]:
        with col:
            st.markdown(f"**{lbl}**")
            if Path(path).exists():
                h264 = path.replace(".mp4", "_h264.mp4")
                if not Path(h264).exists():
                    os.system(
                        f'ffmpeg -y -i "{path}" -vcodec libx264 -crf 23 '
                        f'-preset fast "{h264}" -loglevel quiet'
                    )
                play = h264 if Path(h264).exists() else path
                try:
                    st.video(play)
                except Exception:
                    st.warning("Video player unavailable.")
                with open(path, "rb") as f:
                    st.download_button(f"⬇️ {lbl}", f,
                                       file_name=Path(path).name,
                                       mime="video/mp4", key=key)
    jp = res.get("json_path", "")
    if jp and Path(jp).exists():
        with open(jp, "rb") as jf:
            st.download_button("⬇️ JSON Report", jf,
                               file_name=Path(jp).name,
                               mime="application/json",
                               key="cmp_dl_json")
