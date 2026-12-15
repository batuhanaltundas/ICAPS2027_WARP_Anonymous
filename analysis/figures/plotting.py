"""Shared layouts and figure families built from prepared evaluation data."""

import os
from pathlib import Path
import string
import tempfile
import textwrap

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import (
    LogLocator,
    NullFormatter,
    MultipleLocator,
    PercentFormatter,
    MaxNLocator,
)
import numpy as np
import pandas as pd

from .config import (
    ABLATIONS,
    BAND_ALPHA,
    COMBINED_FONT_SIZE,
    COMBINED_BLOCK_HEIGHT,
    COMBINED_HEIGHT_SCALE,
    COMBINED_PLOT_HEIGHT_SCALE,
    COMBINED_TICK_SIZE,
    COMBINED_WIDTH,
    FIGURE_WIDTH,
    INCUMBENT_Y_MAX,
    MAIN_LEGEND_LABELS,
    MAX_FIGURE_HEIGHT,
    PANEL_COLUMNS,
    PAPER_SCALES,
    PARTIAL_640_WIDTH,
    PNG_DPI,
    SCALE_SPECS,
    SEEDS,
    STYLES,
    TIME_LEFT,
    TIME_RIGHT,
)
from .metrics import empirical_cdf, summarize_curves


def scale_unit(unit, x_scale):
    return f"{unit}; log scale" if x_scale == "log" else unit


def variant_stem(family, mode, x_scale):
    return f"{family}_{mode}" + ("_log" if x_scale == "log" else "")


def gap_grid(environment, x_scale):
    """Use the same sampled time grid for main and 640-task gap panels."""
    budget = TIME_RIGHT[environment]
    grid = np.unique(
        np.r_[
            0,
            np.geomspace(TIME_LEFT[environment], budget, 500),
            np.linspace(0, budget, 500),
        ]
    )
    if x_scale == "log":
        grid = grid[grid >= TIME_LEFT[environment]]
    return grid


class FigurePlotter:
    """Own one rendering session, including coordinates and layout checks.

    A separate instance can render the 640-task panels without changing the
    main scale list or any module globals. Pass show=True for notebook display.
    """

    def __init__(self, data, output_dir, *, scales=None, show=False):
        self.data = data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scales = list(PAPER_SCALES if scales is None else scales)
        self.show = show
        self.validation = {}
        self.coordinates = []
        self.saved_files = []

    def subset(self, environment, method):
        return self.data.runs.loc[
            self.data.runs["Environment"].eq(environment) & self.data.runs["Method"].eq(method)
        ]

    def legend_handles(self, methods, legend_labels=None):
        legend_labels = legend_labels or {}
        return [
            Line2D(
                [],
                [],
                **{**STYLES[m], "label": legend_labels.get(m, STYLES[m]["label"])},
                linewidth=1.5,
                markerfacecolor="white",
                markersize=4,
            )
            for m in methods
        ]

    def common_axis(self, ax, percent_y=True):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E1E4E8", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        if percent_y:
            ax.set_ylim(-15, 115)
            ax.yaxis.set_major_locator(MultipleLocator(25))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0, symbol=""))

    def incumbent_axis(self, ax):
        self.common_axis(ax, percent_y=False)
        ax.set_ylim(-15, INCUMBENT_Y_MAX)
        ax.yaxis.set_major_locator(MultipleLocator(20))

    def time_axis(self, ax, environment, x_scale):
        budget = TIME_RIGHT[environment]
        ax.set_xscale(x_scale)
        self.validation.setdefault("time_display_limits", {})[environment] = budget
        if x_scale == "linear":
            ax.set_xlim(0, budget)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            return
        ax.set_xlim(TIME_LEFT[environment], budget)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5], numticks=15))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ticks = [
            x for x in (0.01, 0.1, 1, 10, 100, 1000) if TIME_LEFT[environment] <= x < budget
        ] + [budget]
        labels = [f"{x/1000:g}k" if x >= 1000 else f"{x:g}" for x in ticks]
        ax.set_xticks(ticks, labels)
        ax.get_xticklabels()[-1].set_horizontalalignment("right")
        ax.tick_params(axis="x", pad=3)

    def record_curve(self, figure, environment, method, metric, x, curves, mode, x_scale):
        center, lower, upper = summarize_curves(curves, mode)
        assert np.all(lower <= center) and np.all(center <= upper)
        self.coordinates.append(
            pd.DataFrame(
                dict(
                    Figure=figure,
                    Environment=environment,
                    Method=method,
                    Metric=metric,
                    Summary=mode,
                    XScale=x_scale,
                    X=x,
                    Y=center,
                    Lower=lower,
                    Upper=upper,
                )
            )
        )
        return center, lower, upper

    def panel_label(self, ax, environment, index, *, fontsize=6.8, offset=17):
        agents, tasks, _ = SCALE_SPECS[environment]
        ax.annotate(
            f"({string.ascii_lowercase[index]}) {agents} A × {tasks} T",
            xy=(0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -offset),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=fontsize,
        )

    def save_figure(
        self,
        fig,
        stem,
        family_label,
        mode,
        x_scale,
        *,
        layout="2 rows x 3 columns",
        incumbent_axes=(),
        max_height=MAX_FIGURE_HEIGHT,
    ):
        incumbent_axes = set(incumbent_axes)
        seen = set()
        for ax in fig.axes:
            if not ax.get_visible() or ax in seen:
                continue
            group = ax.get_shared_y_axes().get_siblings(ax)
            seen.update(group)
            visible = [sibling for sibling in group if sibling.get_visible()]
            low = min(sibling.dataLim.ymin for sibling in visible)
            y0, y1 = ax.get_ylim()
            # Keep the lower band in view and respect the fixed incumbent ceiling.
            if ax not in incumbent_axes:
                high = max(sibling.dataLim.ymax for sibling in visible)
                y1 = max(y1, high + 2)
            ax.set_ylim(min(y0, low - 2), y1)
        fig.canvas.draw()
        if max_height is not None:
            assert fig.get_figheight() <= max_height + 1e-10
        assert not any(ax.get_title() for ax in fig.axes), "Figure titles must stay in LaTeX."
        renderer = fig.canvas.get_renderer()
        tick_gap = fig.dpi * 0.08 if stem.startswith("main_results_") else 3
        for ax in fig.axes:
            ticks = list(ax.get_xticks())
            lo, hi = ax.get_xlim()
            visible = [
                (value, label)
                for value, label in zip(ticks, ax.get_xticklabels())
                if lo <= value <= hi and label.get_visible()
            ]
            remove = set()
            for (a, left_label), (b, right_label) in zip(visible, visible[1:]):
                if (
                    left_label.get_window_extent(renderer).x1 + tick_gap
                    > right_label.get_window_extent(renderer).x0
                ):
                    remove.add(a if b == visible[-1][0] else b)
            if remove:
                kept = [
                    (value, label.get_text())
                    for value, label in zip(ticks, ax.get_xticklabels())
                    if value not in remove
                ]
                ax.set_xticks([value for value, _ in kept], [label for _, label in kept])
                # Shared axes receive new tick labels together; align the
                # endpoint on every sibling before measuring another panel.
                for sibling in ax.get_shared_x_axes().get_siblings(ax):
                    sibling.get_xticklabels()[-1].set_horizontalalignment("right")
                fig.canvas.draw()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Only ticks within the view interval are drawn. Locator objects also own
        # off-axis tick labels, which must not be mistaken for clipped page text.
        texts = list(fig.texts)
        for legend in fig.legends:
            texts.extend(legend.get_texts())
        for ax in fig.axes:
            texts.extend([ax.xaxis.label, ax.yaxis.label, *ax.texts])
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(axis.get_view_interval())
                for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                    if lo <= tick.get_loc() <= hi:
                        texts.extend([tick.label1, tick.label2])
        text_boxes = [
            t.get_window_extent(renderer) for t in texts if t.get_visible() and t.get_text()
        ]
        for box in text_boxes:
            assert box.x0 >= -1 and box.y0 >= -1, f"Clipped text in {stem}."
            assert (
                box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1
            ), f"Clipped text in {stem}."
        self.validation.setdefault("figure_layout_checks", {})[stem] = dict(
            all_text_inside_page=True,
            checked_text_elements=len(text_boxes),
            font_sizes_pt=sorted({t.get_fontsize() for t in texts if t.get_visible() and t.get_text()}),
            width_inches=float(fig.get_figwidth()),
            height_inches=float(fig.get_figheight()),
            width_mm=float(fig.get_figwidth() * 25.4),
            max_height_mm=max_height * 25.4 if max_height is not None else None,
            layout=layout + "; measured compact footer",
        )
        if hasattr(fig, "_metric_block_heights"):
            self.validation["figure_layout_checks"][stem]["metric_block_heights_mm"] = [
                height * 25.4 for height in fig._metric_block_heights
            ]
            self.validation["figure_layout_checks"][stem].update(
                reference_height_mm=fig._reference_height * 25.4,
                height_scale=COMBINED_HEIGHT_SCALE,
                plot_height_scale=COMBINED_PLOT_HEIGHT_SCALE,
                plot_area_height_mm=fig._plot_area_height * 25.4,
                footer_height_mm=fig._footer_height * 25.4,
                tick_font_size_pt=COMBINED_TICK_SIZE,
            )
        # Keep the exact figure page box, including every footer element.
        for extension in ("pdf", "png"):
            path = self.output_dir / f"{stem}.{extension}"
            # Write a new temporary file, then replace the export atomically.
            # This also avoids opening an existing preview/indexer handle.
            with tempfile.NamedTemporaryFile(
                dir=self.output_dir, suffix="." + extension, delete=False
            ) as handle:
                temporary = Path(handle.name)
            try:
                fig.savefig(
                    temporary,
                    dpi=PNG_DPI,
                    metadata={"Creator": "Matplotlib", "CreationDate": None} if extension == "pdf" else None,
                )
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            self.saved_files.append(path.name)
        description = (
            "1: Mean ± standard deviation" if mode == "mean_std" else "2: Median with Q1–Q3"
        )
        scale_label = " (log x scale)" if x_scale == "log" else ""
        print(f"{family_label} — {description}{scale_label}")
        if self.show:
            plt.show()
        plt.close(fig)

    def add_cdf(self, ax, environment, method, mode, x_scale, metric="HitTime", figure=""):
        block = self.subset(environment, method)
        values = block[metric].to_numpy(float)
        finite = np.sort(np.unique(values[np.isfinite(values)]))
        left = TIME_LEFT[environment] if x_scale == "log" else 0.0
        right = TIME_RIGHT[environment]
        # Hits before the positive log boundary contribute at that boundary.
        assert np.all(values[np.isfinite(values)] >= 0)
        finite = finite[(finite >= left) & (finite <= right)]
        x = np.unique(np.r_[left, finite, right])
        present_seeds = [seed for seed in SEEDS if block["Seed"].eq(seed).any()]
        seed_y = np.asarray(
            [empirical_cdf(block.loc[block["Seed"].eq(seed), metric], x) for seed in present_seeds]
        )
        y, lower, upper = self.record_curve(
            figure, environment, method, metric, x, seed_y, mode, x_scale
        )
        style = STYLES[method]
        ax.step(
            x,
            y,
            where="post",
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.4,
            zorder=3,
        )
        ax.fill_between(
            x,
            lower,
            upper,
            step="post",
            color=style["color"],
            alpha=BAND_ALPHA,
            linewidth=0,
            zorder=2,
        )
        if len(finite):
            event_y = y[np.searchsorted(x, finite)]
            desired_y = np.linspace(event_y[0], event_y[-1], 9)
            pick = np.unique(np.searchsorted(event_y, desired_y).clip(0, len(finite) - 1))
            ax.plot(
                finite[pick],
                event_y[pick],
                linestyle="none",
                marker=style["marker"],
                color=style["color"],
                markerfacecolor="white",
                zorder=4,
            )
        assert np.all(np.diff(y) >= -1e-10)
        if mode == "mean_std" and block.groupby("Seed").size().nunique() == 1:
            np.testing.assert_allclose(y, empirical_cdf(values, x))
        expected = np.asarray(
            [
                (
                    100 * (block.loc[block["Seed"].eq(seed), metric] <= right).mean()
                    if metric == "HitTime"
                    else 100.0
                )
                for seed in present_seeds
            ]
        )
        np.testing.assert_allclose(y[-1], summarize_curves(expected[:, None], mode)[0][0])

    def scale_canvas(self, methods, legend_labels=None, *, combined_metrics=False):
        # Size footer elements in physical inches so there is no proportional
        # whitespace between the shared x label and the bottom legend.
        ncols = min(PANEL_COLUMNS, len(self.scales))
        nrows = int(np.ceil(len(self.scales) / ncols))
        if combined_metrics:
            nrows *= 2
        max_height = 2 * COMBINED_BLOCK_HEIGHT if combined_metrics else MAX_FIGURE_HEIGHT
        figure_width = COMBINED_WIDTH if combined_metrics else FIGURE_WIDTH
        legend_methods = list(methods)
        legend_columns = len(legend_methods) if combined_metrics else (
            4 if len(methods) > 6 else min(3, len(methods))
        )
        font_size = COMBINED_FONT_SIZE if combined_metrics else None
        left_margin = 0.095 if combined_metrics else 0.065
        partial_notes = []
        for env in self.scales:
            block = self.data.coverage.loc[
                self.data.coverage["Environment"].eq(env)
                & self.data.coverage["Method"].isin(methods)
                & ~self.data.coverage["Balanced"]
            ]
            if not block.empty:
                agents, tasks, _ = SCALE_SPECS[env]
                pieces = []
                for row in block.itertuples():
                    label = (legend_labels or {}).get(row.Method, STYLES[row.Method]["label"])
                    pieces.append(
                        f"{label} n={row.ObservedRuns}"
                        if row.ObservedRuns
                        else f"{label} unavailable"
                    )
                partial_notes.append(f"{agents} A × {tasks} T: " + "; ".join(pieces))
        footnote = (
            textwrap.fill(("Partial data: " if combined_metrics else "Partial data (observed runs): ")
                          + " | ".join(partial_notes),
                          width=78 if combined_metrics else 166)
            if partial_notes
            else ""
        )
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(figure_width, max_height), squeeze=False,
            sharey="row" if combined_metrics else "all",
        )
        if combined_metrics:
            for block in np.split(axes, 2):
                for ax in block[1:, 0]:
                    ax.sharey(block[0, 0])
        note = (
            fig.text(
                left_margin,
                0,
                footnote,
                fontsize=font_size or 5.7,
                ha="left",
                va="bottom",
                color="#444444",
                linespacing=1.1,
            )
            if footnote
            else None
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        note_height = note.get_window_extent(renderer).height / fig.dpi if note else 0.0
        note_bottom = 0.025
        legend_bottom = note_bottom + note_height + (0.025 if note else 0)
        handles = self.legend_handles(legend_methods, legend_labels)
        handles = [
            handles[i]
            for col in range(legend_columns)
            for i in range(col, len(handles), legend_columns)
        ]
        legend = fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.52, legend_bottom / max_height),
            ncol=legend_columns,
            frameon=False,
            borderaxespad=0,
            columnspacing=0.85,
            handlelength=1.75,
            handletextpad=0.4,
            labelspacing=0.3,
            fontsize=font_size or 6.6,
        )
        fig.canvas.draw()
        legend_height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
        xlabel_bottom = legend_bottom + legend_height + 0.035
        # Tick labels, panel identifier, and shared xlabel occupy a fixed compact strip.
        axes_bottom = xlabel_bottom + (0.72 if combined_metrics else 0.46)
        axes_top_margin = 0.065
        row_gap = 0.50 if combined_metrics else 0.35
        if combined_metrics:
            scale_rows = nrows // 2
            # Reduce the full export, including its measured footer, by 25%.
            # Keep text sizes fixed and fit the plotting grids above the footer.
            reference_height = xlabel_bottom + 0.78 + 2 * COMBINED_BLOCK_HEIGHT + 0.60 + axes_top_margin
            compact_height = COMBINED_HEIGHT_SCALE * reference_height
            plot_area_height = (compact_height - axes_bottom - axes_top_margin) * COMBINED_PLOT_HEIGHT_SCALE
            height = axes_bottom + plot_area_height + axes_top_margin
            block_height = (plot_area_height - row_gap) / 2
            axes_height = (block_height - (scale_rows - 1) * row_gap) / scale_rows
            fig._reference_height = reference_height
            fig._metric_block_target_height = block_height
            fig._plot_area_height = plot_area_height
            fig._footer_height = axes_bottom
        else:
            axes_height = 0.80 if nrows > 1 else 1.50
            height = min(
                max_height,
                axes_bottom + nrows * axes_height + (nrows - 1) * row_gap + axes_top_margin,
            )
        fig.set_size_inches(figure_width, height)
        fig.subplots_adjust(
            left=left_margin,
            right=0.990,
            bottom=axes_bottom / height,
            top=1 - axes_top_margin / height,
            hspace=row_gap / axes_height,
            wspace=0.14,
        )
        legend.set_bbox_to_anchor((0.52, legend_bottom / height))
        if note:
            note.set_position((left_margin, note_bottom / height))
        fig._xlabel_y = xlabel_bottom / height
        fig._legend = legend
        if combined_metrics:
            for index in range(len(self.scales), (nrows // 2) * ncols):
                row, col = divmod(index, ncols)
                axes[row, col].set_visible(False)
                axes[row + nrows // 2, col].set_visible(False)
        else:
            for ax in axes.flat[len(self.scales) :]:
                ax.set_visible(False)
        return fig, axes

    def panel_methods(self, environment, methods):
        available = [m for m in methods if m in self.data.available_methods[environment]]
        assert available, f"No observed methods for {environment}"
        return available

    def plot_time_to_optimum(
        self,
        mode,
        x_scale,
        methods=None,
        family="main_time_to_optimum_cdf",
        family_label="Time to known optimum",
        legend_labels=None,
    ):
        """Plot seed-level attainment CDFs, including failures in each denominator."""
        methods = self.data.main_methods if methods is None else methods
        if legend_labels is None and set(methods) <= set(self.data.main_methods):
            legend_labels = MAIN_LEGEND_LABELS
        stem = variant_stem(family, mode, x_scale)
        fig, axes = self.scale_canvas(methods, legend_labels)
        for index, (ax, environment) in enumerate(zip(axes.flat, self.scales)):
            for method in self.panel_methods(environment, methods):
                self.add_cdf(ax, environment, method, mode, x_scale, figure=stem)
            self.common_axis(ax)
            self.time_axis(ax, environment, x_scale)
            self.panel_label(ax, environment, index)
        fig.supylabel(
            "Runs reaching optimum (%) ↑",
            x=0.008,
            fontsize=7.4,
            y=(
                min(ax.get_position().y0 for ax in axes.flat)
                + max(ax.get_position().y1 for ax in axes.flat)
            )
            / 2,
        )
        fig.supxlabel(
            f'Time to known optimum ({scale_unit("s", x_scale)}); lower is better',
            y=fig._xlabel_y,
            fontsize=7.4,
        )
        self.save_figure(fig, stem, family_label, mode, x_scale)

    def add_incumbent_gap(
        self, ax, environment, method, mode, x_scale, grid, *, figure, panel_index=0
    ):
        """Draw one method's seed-summary gap curve and record its coordinates."""
        block = self.subset(environment, method)
        by_run = np.asarray(
            [
                row.GapValues[np.searchsorted(row.EventTimes, grid, side="right") - 1]
                for row in block.itertuples()
            ]
        )
        seed_curves = np.asarray(
            [
                by_run[block["Seed"].to_numpy() == seed].mean(axis=0)
                for seed in SEEDS
                if block["Seed"].eq(seed).any()
            ]
        )
        center, lower, upper = self.record_curve(
            figure, environment, method, "RelativePrimalGap", grid, seed_curves, mode, x_scale
        )
        style = STYLES[method]
        ax.plot(
            grid,
            center,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markerfacecolor="white",
            markevery=(panel_index * 3, 62),
            linewidth=1.4,
            zorder=3,
        )
        ax.fill_between(
            grid,
            lower,
            upper,
            alpha=BAND_ALPHA,
            color=style["color"],
            linewidth=0,
            zorder=2,
        )

    def plot_incumbent_gap(
        self,
        mode,
        x_scale,
        methods=None,
        family="main_incumbent_gap",
        family_label="Incumbent quality over time",
        legend_labels=None,
    ):
        """Plot seed means of per-run gaps, with variation across seed curves."""
        methods = self.data.main_methods if methods is None else methods
        if legend_labels is None and set(methods) <= set(self.data.main_methods):
            legend_labels = MAIN_LEGEND_LABELS
        stem = variant_stem(family, mode, x_scale)
        fig, axes = self.scale_canvas(methods, legend_labels)
        for index, (ax, environment) in enumerate(zip(axes.flat, self.scales)):
            grid = gap_grid(environment, x_scale)
            for method in self.panel_methods(environment, methods):
                self.add_incumbent_gap(
                    ax,
                    environment,
                    method,
                    mode,
                    x_scale,
                    grid,
                    figure=stem,
                    panel_index=index,
                )
            self.incumbent_axis(ax)
            self.time_axis(ax, environment, x_scale)
            self.panel_label(ax, environment, index)
        fig.supylabel(
            f'{"Mean" if mode == "mean_std" else "Median"} incumbent gap (%) ↓',
            x=0.008,
            fontsize=7.4,
            y=(
                min(ax.get_position().y0 for ax in axes.flat)
                + max(ax.get_position().y1 for ax in axes.flat)
            )
            / 2,
        )
        fig.supxlabel(
            f'Elapsed time including generation and overhead ({scale_unit("s", x_scale)})',
            y=fig._xlabel_y,
            fontsize=7.4,
        )
        self.save_figure(fig, stem, family_label, mode, x_scale, incumbent_axes=axes.flat)

    def plot_combined(self, mode, x_scale):
        """Stack the full gap grid above the attainment grid with one legend."""
        methods = self.data.main_methods
        stem = variant_stem("main_results", mode, x_scale)
        fig, axes = self.scale_canvas(methods, MAIN_LEGEND_LABELS, combined_metrics=True)
        ncols = axes.shape[1]
        scale_rows = axes.shape[0] // 2
        for index, environment in enumerate(self.scales):
            row, col = divmod(index, ncols)
            gap_ax, cdf_ax = axes[row, col], axes[row + scale_rows, col]
            gap_ax.sharex(cdf_ax)
            grid = gap_grid(environment, x_scale)
            for method in self.panel_methods(environment, methods):
                self.add_incumbent_gap(
                    gap_ax, environment, method, mode, x_scale, grid,
                    figure=stem, panel_index=index,
                )
                self.add_cdf(cdf_ax, environment, method, mode, x_scale, figure=stem)
            self.incumbent_axis(gap_ax)
            self.common_axis(cdf_ax)
            cdf_ax.yaxis.set_major_locator(MultipleLocator(50))
            for ax in (gap_ax, cdf_ax):
                self.time_axis(ax, environment, x_scale)
            self.panel_label(gap_ax, environment, index, fontsize=COMBINED_FONT_SIZE, offset=22)
            self.panel_label(cdf_ax, environment, index + len(self.scales),
                             fontsize=COMBINED_FONT_SIZE, offset=22)
        for grid, label in (
            (axes[:scale_rows], f'{"Mean" if mode == "mean_std" else "Median"} incumbent\ngap (%) ↓'),
            (axes[scale_rows:], "Runs reaching\noptimum (%) ↑"),
        ):
            positions = [ax.get_position() for ax in grid.flat if ax.get_visible()]
            block_height = (max(p.y1 for p in positions) - min(p.y0 for p in positions)) * fig.get_figheight()
            np.testing.assert_allclose(block_height, fig._metric_block_target_height, rtol=1e-12)
            if not hasattr(fig, "_metric_block_heights"):
                fig._metric_block_heights = []
            fig._metric_block_heights.append(block_height)
            fig.text(
                0.024,
                (min(p.y0 for p in positions) + max(p.y1 for p in positions)) / 2,
                label, rotation="vertical", ha="center", va="center", fontsize=COMBINED_FONT_SIZE,
            )
        fig.supxlabel(
            f'Elapsed time including generation and overhead ({scale_unit("s", x_scale)})',
            y=fig._xlabel_y,
            fontsize=COMBINED_FONT_SIZE,
        )
        # Keep labels, legend and notes at 12 pt; only tick text uses 10 pt.
        for text in fig.findobj(match=Text):
            text.set_fontsize(COMBINED_FONT_SIZE)
        for ax in axes.flat:
            ax.tick_params(axis="both", which="both", labelsize=COMBINED_TICK_SIZE)
            ax.xaxis.get_offset_text().set_fontsize(COMBINED_TICK_SIZE)
            ax.yaxis.get_offset_text().set_fontsize(COMBINED_TICK_SIZE)
        self.save_figure(
            fig, stem, "Incumbent quality and time to known optimum", mode, x_scale,
            layout=f"{axes.shape[0]} rows x {ncols} columns; incumbent grid above attainment grid",
            incumbent_axes=axes[:scale_rows].flat,
            max_height=None,
        )

    def plot_partial_640(
        self, mode, x_scale, *, stem=None, legend_labels=None, note=None,
        incumbent_label="Incumbent gap (%) ↓",
    ):
        """Stack incumbent gap above attainment in a 70 mm companion figure."""
        environment = "r96_t640"
        methods = self.panel_methods(environment, self.data.main_methods)
        stem = stem or variant_stem("partial_640_results", mode, x_scale)
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(PARTIAL_640_WIDTH, MAX_FIGURE_HEIGHT),
        )
        gap_ax, cdf_ax = axes
        grid = gap_grid(environment, x_scale)
        for method in methods:
            self.add_incumbent_gap(
                gap_ax,
                environment,
                method,
                mode,
                x_scale,
                grid,
                figure=stem,
            )
            self.add_cdf(cdf_ax, environment, method, mode, x_scale, figure=stem)

        self.incumbent_axis(gap_ax)
        gap_ax.set_ylim(-15, 100)  # Include the whole-run no-feasible-incumbent penalty.
        gap_ax.set_ylabel(incumbent_label, fontsize=7)
        self.common_axis(cdf_ax)
        cdf_ax.set_ylabel("Runs reaching\noptimum (%) ↑", fontsize=7)
        for ax in axes:
            self.time_axis(ax, environment, x_scale)
        gap_ax.tick_params(labelbottom=False)

        # Counts live in the shared legend so the narrow figure needs no long
        # partial-data footnote. Measure the footer at its final physical size.
        legend_labels = {**MAIN_LEGEND_LABELS, **(legend_labels or {})}
        labels = {
            method: f"{legend_labels.get(method, STYLES[method]['label'])} "
            f"(n={len(self.subset(environment, method))})"
            for method in methods
        }
        handles = self.legend_handles(methods, labels)
        handles = handles[::2] + handles[1::2]  # preserve row-wise method order
        note_y = 0.025
        note_text = "96 A × 640 T · partial data; n = observed runs" if note is None else note
        note = fig.text(
            0.5,
            note_y / MAX_FIGURE_HEIGHT,
            note_text,
            ha="center",
            va="bottom",
            fontsize=5.5,
            color="#444444",
        ) if note_text else None
        fig.canvas.draw()
        note_height = note.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi if note else 0.0
        legend_y = note_y + note_height + (0.025 if note else 0)
        legend = fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, legend_y / MAX_FIGURE_HEIGHT),
            ncol=2,
            frameon=False,
            borderaxespad=0,
            fontsize=6.0,
            columnspacing=0.7,
            handlelength=2.2,
            handletextpad=0.35,
            labelspacing=0.35,
        )
        fig.canvas.draw()
        legend_height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
        xlabel_y = legend_y + legend_height + 0.035
        xlabel = fig.supxlabel(
            f"End-to-end time\n({scale_unit('s', x_scale)})",
            x=0.56,
            y=xlabel_y / MAX_FIGURE_HEIGHT,
            fontsize=7,
            va="bottom",
        )
        fig.canvas.draw()
        xlabel_height = xlabel.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
        axes_bottom = xlabel_y + xlabel_height + 0.20
        fig.subplots_adjust(
            left=0.28,
            right=0.97,
            bottom=axes_bottom / MAX_FIGURE_HEIGHT,
            top=0.97,
            hspace=0.18,
        )
        # Use one figure-coordinate anchor to align both panel letters to the
        # left of the widest y label, centered vertically on their own panels.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_left = min(ax.yaxis.label.get_window_extent(renderer).x0 for ax in axes)
        panel_label_x = (label_left - 4 * fig.dpi / 72) / fig.bbox.width
        for index, ax in enumerate(axes):
            position = ax.get_position()
            fig.text(
                panel_label_x,
                (position.y0 + position.y1) / 2,
                f"({string.ascii_lowercase[index]})",
                ha="right",
                va="center",
                fontsize=6.8,
            )
        self.save_figure(
            fig,
            stem,
            "Partial 640-task results",
            mode,
            x_scale,
            layout="2 rows x 1 column; incumbent gap above attainment CDF",
            incumbent_axes=(gap_ax,),
        )

    def plot_ablation(self, name, metric, mode, x_scale):
        """Render one configured comparison using the shared figure design."""
        spec = ABLATIONS[name]
        common = dict(methods=spec["methods"], legend_labels=spec.get("legend_labels"))
        if metric == "incumbent":
            self.plot_incumbent_gap(
                mode,
                x_scale,
                family=spec["incumbent_stem"],
                family_label=spec["label"] + " ablation: incumbent quality",
                **common,
            )
        elif metric == "time_to_optimum":
            self.plot_time_to_optimum(
                mode,
                x_scale,
                family=spec["time_stem"],
                family_label=spec["label"] + " ablation: time to known optimum",
                **common,
            )
        else:
            raise ValueError(f"Unknown ablation metric: {metric}")
