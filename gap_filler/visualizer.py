"""
visualizer.py — Grafik çıktıları + interaktif yöntem seçimi.

Yeni akış:
    1. plot_gaps_gallery()  → galeri: her boşluk için yöntem butonları
    2. Kullanıcı her boşluk için istediği yöntemi seçer (varsayılan: önerilen)
    3. "Önizleme" → final birleşik seriyi yeni pencerede gösterir
    4. "Onayla & Kaydet" → gerçek CSV'ye yazar
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, RadioButtons
from pathlib import Path

COLORS = {
    "ffill":          "#E24B4A",
    "bfill":          "#BA7517",
    "mean":           "#888780",
    "median":         "#B4B2A9",
    "linear":         "#378ADD",
    "spline":         "#7F77DD",
    "polynomial":     "#D4537E",
    "rolling_mean":   "#D85A30",
    "seasonal":       "#1D9E75",
    "hourly_profile": "#0F6E56",
    "weekly_profile": "#085041",
}
DEFAULT_COLOR = "#444441"

STYLE = {
    "facecolor":   "#fafaf8",
    "grid_color":  "#d3d1c7",
    "text_color":  "#3d3d3a",
    "muted_color": "#73726c",
    "accent":      "#378ADD",
    "ok_color":    "#1D9E75",
    "warn_color":  "#E24B4A",
}


def plot_gaps_gallery(
    original: pd.Series,
    masked: pd.Series,
    results: dict,
    gaps,
    suggested: dict = None,
    buffer: int = 20,
    figsize: tuple = (16, 7),
    save_dir=None,
    csv_path=None,
) -> dict:
    """
    Tüm bosluklari galeri olarak gosterir.
    Her bosluk icin yaninda RadioButtons ile yontem secimi saglar.
    Onizleme + Onayla & Kaydet butonlari icerir.

    Returns
    -------
    selections : {gap_index: method_name}
    """
    if not gaps:
        print("  Bosluk bulunamadi, galeri acilmiyor.")
        return {}

    method_names = list(results.keys())
    n = len(gaps)

    selections = {}
    for i in range(n):
        if suggested and i in suggested and suggested[i] in method_names:
            selections[i] = suggested[i]
        else:
            selections[i] = method_names[0]

    state = {"idx": 0, "drawing": False}  # 'drawing' flag: matplotlib 3.7+ set_active() callback guard

    fig = plt.figure(figsize=figsize, facecolor=STYLE["facecolor"])
    fig.subplots_adjust(left=0.05, right=0.72, top=0.92, bottom=0.14)

    ax = fig.add_subplot(111)
    ax.set_facecolor(STYLE["facecolor"])

    radio_height = min(0.55, len(method_names) * 0.058 + 0.04)
    radio_top = 0.88
    ax_radio = fig.add_axes(
        [0.74, radio_top - radio_height, 0.24, radio_height],
        facecolor="#f0f0ec",
    )
    radio = RadioButtons(ax_radio, method_names, active=0, activecolor=STYLE["accent"])
    for label in radio.labels:
        label.set_fontsize(9)
        label.set_color(STYLE["text_color"])
    ax_radio.set_title("Yontem Sec", fontsize=9, fontweight="bold",
                       color=STYLE["text_color"], pad=6)

    ax_info = fig.add_axes([0.74, 0.38, 0.24, 0.12], facecolor="#f0f0ec")
    ax_info.set_axis_off()
    info_text = ax_info.text(0.5, 0.5, "", ha="center", va="center",
                             fontsize=8, color=STYLE["muted_color"],
                             transform=ax_info.transAxes)

    ax_summary = fig.add_axes([0.74, 0.22, 0.24, 0.14], facecolor="#f0f0ec")
    ax_summary.set_axis_off()
    summary_text = ax_summary.text(0.5, 0.5, "", ha="center", va="center",
                                   fontsize=8, color=STYLE["text_color"],
                                   transform=ax_summary.transAxes,
                                   family="monospace")

    ax_prev    = fig.add_axes([0.28, 0.03, 0.10, 0.055])
    ax_counter = fig.add_axes([0.38, 0.03, 0.07, 0.055])
    ax_next    = fig.add_axes([0.45, 0.03, 0.10, 0.055])

    btn_prev = Button(ax_prev, "◀  Önceki", color=STYLE["facecolor"], hovercolor="#e8e8e4")
    btn_next = Button(ax_next, "Sonraki  ▶", color=STYLE["facecolor"], hovercolor="#e8e8e4")
    for btn in (btn_prev, btn_next):
        btn.label.set_fontsize(9)
        btn.label.set_color(STYLE["text_color"])

    ax_counter.set_axis_off()
    counter_text = ax_counter.text(0.5, 0.5, f"1 / {n}", ha="center", va="center",
                                   fontsize=10, color=STYLE["muted_color"],
                                   transform=ax_counter.transAxes)

    ax_preview = fig.add_axes([0.74, 0.10, 0.24, 0.055])
    ax_save    = fig.add_axes([0.74, 0.03, 0.24, 0.055])
    btn_preview = Button(ax_preview, "Onizleme",       color="#dff0da", hovercolor="#c8e8c1")
    btn_save    = Button(ax_save,    "Onayla & Kaydet", color="#d0e8f8", hovercolor="#b8d8f0")
    btn_preview.label.set_fontsize(9)
    btn_save.label.set_fontsize(9)

    def _update_summary():
        lines = ["Bosluk → Yontem", "-" * 18]
        for i in range(n):
            marker = "►" if i == state["idx"] else " "
            lines.append(f"{marker} {i+1:2d}. {selections[i]}")
        summary_text.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def draw(idx):
        if state["drawing"]:   # matplotlib 3.7+: set_active() callback'i tekrar draw()'ı tetiklemesin
            return
        state["drawing"] = True
        ax.clear()
        gap = gaps[idx]
        s_pos = original.index.get_loc(gap.start)
        e_pos = original.index.get_loc(gap.end)
        s = max(0, s_pos - buffer)
        e = min(len(original), e_pos + buffer + 1)
        sub_orig = original.iloc[s:e]

        ax.axvspan(gap.start, gap.end, alpha=0.08, color=STYLE["warn_color"])

        selected_name = selections[idx]
        for name, filled in results.items():
            color  = COLORS.get(name, DEFAULT_COLOR)
            is_sel = (name == selected_name)
            lw     = 2.0 if is_sel else 0.8
            alpha  = 0.95 if is_sel else 0.28
            ls     = "-"  if is_sel else "--"
            zorder = 5    if is_sel else 2
            ax.plot(sub_orig.index, filled.iloc[s:e],
                    color=color, linewidth=lw, linestyle=ls,
                    alpha=alpha, label=name, zorder=zorder)

        ax.plot(sub_orig.index, sub_orig,
                color="#2c2c2a", linewidth=2.4, label="Gerçek", zorder=6)

        gap_mask = sub_orig.isna()
        if gap_mask.any() and selected_name in results:
            sel_filled = results[selected_name].iloc[s:e]
            ax.scatter(sub_orig.index[gap_mask], sel_filled[gap_mask],
                       color=COLORS.get(selected_name, DEFAULT_COLOR),
                       s=28, zorder=7, label=f"{selected_name} (dolduruldu)")

        ax.set_facecolor(STYLE["facecolor"])
        ax.set_title(f"Boşluk {idx+1}/{n}  —  {gap}  |  Seçili: {selected_name}",
                     fontsize=10, fontweight="bold", color=STYLE["text_color"])
        ax.set_ylabel("Değer", fontsize=9, color=STYLE["muted_color"])
        ax.tick_params(colors=STYLE["muted_color"], labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(STYLE["grid_color"])
        ax.grid(axis="y", color=STYLE["grid_color"], linewidth=0.5, alpha=0.7)
        ax.legend(fontsize=8, ncol=min(len(results)+1, 4),
                  loc="best", framealpha=0.8, edgecolor=STYLE["grid_color"])

        info_text.set_text(
            f"Boşluk {idx+1}\n{gap.n_points} nokta\n{gap.size_label}\n"
            f"{gap.start.strftime('%Y-%m-%d %H:%M')}\n"
            f"→ {gap.end.strftime('%Y-%m-%d %H:%M')}"
        )
        counter_text.set_text(f"{idx+1} / {n}")
        btn_prev.ax.set_visible(idx > 0)
        btn_next.ax.set_visible(idx < n - 1)

        cur_method = selections[idx]
        if cur_method in method_names:
            radio.set_active(method_names.index(cur_method))

        _update_summary()
        state["drawing"] = False   # guard'ı serbest bırak
        fig.canvas.draw_idle()

        if save_dir:
            sp = Path(save_dir) / f"gap_{idx}.png"
            fig.savefig(sp, dpi=130, bbox_inches="tight", facecolor=STYLE["facecolor"])

    def on_radio(label):
        selections[state["idx"]] = label
        draw(state["idx"])

    radio.on_clicked(on_radio)

    def on_prev(_):
        if state["idx"] > 0:
            state["idx"] -= 1
            draw(state["idx"])

    def on_next(_):
        if state["idx"] < n - 1:
            state["idx"] += 1
            draw(state["idx"])

    def on_key(event):
        if event.key == "right":  on_next(None)
        elif event.key == "left": on_prev(None)

    btn_prev.on_clicked(on_prev)
    btn_next.on_clicked(on_next)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def on_preview(_):
        merged = _merge_selections(original, results, gaps, selections)
        _plot_preview(original, merged, gaps, selections)

    btn_preview.on_clicked(on_preview)

    def on_save(_):
        merged = _merge_selections(original, results, gaps, selections)
        if csv_path:
            base = Path(csv_path)
            out  = base.parent / f"{base.stem}_filled{base.suffix}"
        elif save_dir:
            out  = Path(save_dir) / "filled_final.csv"
        else:
            out  = Path("filled_final.csv")

        merged.to_csv(out, header=True)

        sel_path = out.parent / f"{out.stem}_selections.txt"
        with open(sel_path, "w", encoding="utf-8") as f:
            f.write("Bosluk Bazinda Yontem Secimleri\n")
            f.write("=" * 40 + "\n")
            for i, gap in enumerate(gaps):
                f.write(f"Bosluk {i+1:2d}: {gap}  ->  {selections[i]}\n")

        fig.suptitle(f"✔  Kaydedildi: {out}",
                     fontsize=9, color=STYLE["ok_color"], y=0.99)
        fig.canvas.draw_idle()
        print(f"\n  ✔  Kaydedildi  : {out}")
        print(f"  ✔  Secimler    : {sel_path}")
        _print_selection_summary(gaps, selections)

    btn_save.on_clicked(on_save)

    draw(0)
    plt.show()
    return selections


def _merge_selections(original, results, gaps, selections):
    """Her bosluk icin secilen yontemin degerlerini birlestir."""
    merged = original.copy()
    for i, gap in enumerate(gaps):
        method = selections.get(i, list(results.keys())[0])
        if method not in results:
            method = list(results.keys())[0]
        filled_series = results[method]
        gap_mask = merged.loc[gap.start:gap.end].isna()
        gap_idx  = gap_mask[gap_mask].index
        merged.loc[gap_idx] = filled_series.loc[gap_idx]
    if merged.isna().any():
        merged = merged.ffill().bfill()
    return merged


def _plot_preview(original, merged, gaps, selections):
    """Final seriyi onizle — her bosluk hangi yontemle dolduruldugunu goster."""
    fig, ax = plt.subplots(figsize=(15, 5), facecolor=STYLE["facecolor"])
    fig.suptitle("Önizleme — Final Doldurulmuş Seri",
                 fontsize=11, fontweight="bold", color=STYLE["text_color"], y=0.98)
    ax.set_facecolor(STYLE["facecolor"])

    ax.plot(merged.index, merged, color=STYLE["accent"],
            linewidth=1.4, alpha=0.85, label="Doldurulmuş (final)", zorder=3)
    ax.plot(original.index, original, color="#2c2c2a",
            linewidth=2.0, label="Orijinal", zorder=5)

    for i, gap in enumerate(gaps):
        method = selections.get(i, "?")
        color  = COLORS.get(method, DEFAULT_COLOR)
        ax.axvspan(gap.start, gap.end, alpha=0.12, color=color)
        mid   = gap.start + (gap.end - gap.start) / 2
        y_pos = merged.loc[gap.start:gap.end].mean()
        ax.annotate(f"{i+1}:{method}", xy=(mid, y_pos),
                    fontsize=7, color=color, ha="center", va="bottom", fontweight="bold")

    patches = []
    seen = set()
    for i in range(len(gaps)):
        m = selections.get(i, "?")
        if m not in seen:
            seen.add(m)
            patches.append(mpatches.Patch(color=COLORS.get(m, DEFAULT_COLOR), label=m, alpha=0.5))

    ax.legend(
        handles=patches + [
            plt.Line2D([0], [0], color="#2c2c2a", linewidth=2, label="Orijinal"),
            plt.Line2D([0], [0], color=STYLE["accent"], linewidth=1.5, label="Doldurulmuş"),
        ],
        fontsize=8, loc="best", framealpha=0.85,
    )
    ax.set_ylabel("Değer", fontsize=9, color=STYLE["muted_color"])
    ax.tick_params(colors=STYLE["muted_color"], labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(STYLE["grid_color"])
    ax.grid(axis="y", color=STYLE["grid_color"], linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    plt.show()


def _print_selection_summary(gaps, selections):
    print("\n  ── Bosluk Bazinda Secimler ─────────────────────")
    for i, gap in enumerate(gaps):
        print(f"    Bosluk {i+1:2d}: {gap}  →  {selections[i]}")
    print("  ─────────────────────────────────────────────────\n")


def plot_mae_bars(summary_df, title="MAE — Yönteme Göre", figsize=(8, 5), save_path=None):
    df = summary_df[["method", "mae"]].dropna().sort_values("mae")
    colors = [COLORS.get(m, DEFAULT_COLOR) for m in df["method"]]
    fig, ax = plt.subplots(figsize=figsize, facecolor=STYLE["facecolor"])
    ax.set_facecolor(STYLE["facecolor"])
    bars = ax.barh(range(len(df)), df["mae"], color=colors, height=0.6, edgecolor="none")
    for bar, val in zip(bars, df["mae"]):
        ax.text(val + df["mae"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9, color=STYLE["text_color"])
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["method"], fontsize=9, color=STYLE["text_color"])
    ax.set_xlabel("MAE (düşük = iyi)", fontsize=9, color=STYLE["muted_color"])
    ax.set_title(title, fontsize=11, fontweight="bold", color=STYLE["text_color"])
    ax.tick_params(colors=STYLE["muted_color"], labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(STYLE["grid_color"])
    ax.grid(axis="x", color=STYLE["grid_color"], linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor=STYLE["facecolor"])
    plt.show()


def plot_heatmap(pivot_df, title="MAE Isı Haritası", figsize=(10, 5), save_path=None):
    fig, ax = plt.subplots(figsize=figsize, facecolor=STYLE["facecolor"])
    ax.set_facecolor(STYLE["facecolor"])
    data = pivot_df.values.astype(float)
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(pivot_df.columns)))
    ax.set_xticklabels(pivot_df.columns, fontsize=9, color=STYLE["text_color"])
    ax.set_yticks(range(len(pivot_df.index)))
    ax.set_yticklabels(pivot_df.index, fontsize=9, color=STYLE["text_color"])
    ax.set_title(title, fontsize=11, fontweight="bold", color=STYLE["text_color"])
    for i in range(len(pivot_df.index)):
        for j in range(len(pivot_df.columns)):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color=STYLE["text_color"])
    plt.colorbar(im, ax=ax, label="MAE")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor=STYLE["facecolor"])
    plt.show()


def plot_gap(original, masked, results, gap_index, title="",
             buffer=20, figsize=(14, 5), save_path=None):
    """Geriye donuk uyumluluk."""
    s_pos = original.index.get_loc(gap_index[0])
    e_pos = original.index.get_loc(gap_index[-1])
    s = max(0, s_pos - buffer)
    e = min(len(original), e_pos + buffer + 1)
    fig, ax = plt.subplots(figsize=figsize, facecolor=STYLE["facecolor"])
    ax.set_facecolor(STYLE["facecolor"])
    ax.axvspan(gap_index[0], gap_index[-1], alpha=0.07, color=STYLE["warn_color"])
    sub_orig = original.iloc[s:e]
    for name, filled in results.items():
        color = COLORS.get(name, DEFAULT_COLOR)
        ax.plot(sub_orig.index, filled.iloc[s:e],
                color=color, linewidth=1.1, linestyle="--", alpha=0.85, label=name)
    ax.plot(sub_orig.index, sub_orig, color="#2c2c2a", linewidth=2.2, label="Gerçek", zorder=6)
    ax.set_title(title or f"Bosluk: {gap_index[0]} → {gap_index[-1]}",
                 fontsize=10, fontweight="bold", color=STYLE["text_color"])
    ax.set_ylabel("Değer", fontsize=9, color=STYLE["muted_color"])
    ax.tick_params(colors=STYLE["muted_color"], labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(STYLE["grid_color"])
    ax.grid(axis="y", color=STYLE["grid_color"], linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=8, ncol=min(len(results)+1, 5), loc="best",
              framealpha=0.8, edgecolor=STYLE["grid_color"])
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor=STYLE["facecolor"])
    plt.show()
