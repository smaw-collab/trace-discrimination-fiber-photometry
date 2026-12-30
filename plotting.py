"""Plotting / visualization for trace-discrimination fiber photometry.

Auto-extracted from "TD training 5.26_claude.ipynb". Each class here is a *mixin*;
combine the matching preprocessing + stats + plotting mixins to rebuild the
original analyzer classes (see analyzer.py).
"""
import re
import re as _re
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_rel, wilcoxon, t
import statsmodels.api as sm


# Bar-plot text sizes (minimums: anything already larger is left alone)
BAR_TITLE_SIZE = 26
BAR_YLABEL_SIZE = 22
BAR_XTICK_SIZE = 26
BAR_XLABEL_SIZE = 22

# Optional fixed y-range for EVERY first-vs-last (early-vs-late) training graph.
# None (default): each dataset's CS+ / CS- pair shares one automatic y-range, but
# different datasets/notebooks get their own. Set e.g. (-9, 12) to force one range
# everywhere; a ylim=(lo, hi) passed to compare_early_vs_late_trials(...) overrides.
FIRST_LAST_YLIM = None


def _style_bar_axes(fig):
    """Enlarge titles, and enlarge + bold the y-axis label and x-axis text,
    on every panel of `fig` that contains a bar chart."""
    from matplotlib.container import BarContainer
    for ax in fig.axes:
        if not any(isinstance(c, BarContainer) for c in ax.containers):
            continue
        t = ax.title
        if t.get_text():
            t.set_fontsize(max(t.get_fontsize(), BAR_TITLE_SIZE))
            t.set_fontweight('bold')
        yl = ax.yaxis.label
        yl.set_fontsize(max(yl.get_fontsize(), BAR_YLABEL_SIZE))
        yl.set_fontweight('bold')
        xl = ax.xaxis.label
        xl.set_fontsize(max(xl.get_fontsize(), BAR_XLABEL_SIZE))
        xl.set_fontweight('bold')
        for lab in ax.get_xticklabels():
            lab.set_fontsize(max(lab.get_fontsize(), BAR_XTICK_SIZE))
            lab.set_fontweight('bold')
    st = getattr(fig, '_suptitle', None)
    if st is not None and st.get_text():
        st.set_fontsize(max(st.get_fontsize(), BAR_TITLE_SIZE))


def _dff_tag(dff_col):
    """Y-axis text for a dF/F column, with the unit that column is actually in.

    '..._baseline_pct' (and raw '465nm_dFF') are percent dF/F; '..._baseline' is
    divided by the baseline SD, so it is in SDs, not percent.
    """
    c = str(dff_col or '')
    if c.endswith('_pct') or c == '465nm_dFF':
        return 'ΔF/F (%)'
    if 'zscore' in c:
        return 'ΔF/F (z)'
    if c.endswith('_baseline'):
        return 'ΔF/F (baseline SD)'
    return 'ΔF/F'


class PhotometryPlottingMixin:
    def _gsmooth(self, arr, sigma):
        """Gaussian-smooth a trace for display only.

        If a low-pass filter is active on this analyzer (``self._lowpass_cutoff``
        set by ``process_and_plot``), the continuous trace is already smoothed, so
        plot-time smoothing is skipped to avoid double-smoothing. Otherwise this is
        equivalent to ``gaussian_filter1d(arr, sigma=sigma)`` — i.e. unchanged
        behavior when no low-pass is used.
        """
        if getattr(self, '_lowpass_cutoff', None) or not sigma:
            return np.asarray(arr, dtype=float)
        return gaussian_filter1d(arr, sigma=sigma)

    def _add_phase_icon(self, ax, x_center, kind, x_range):
        """Draw an 'audio' or 'bolt' icon above the axes, centered on x_center (data units)."""
        width = 0.06 * x_range
        icon = ax.inset_axes([x_center - width / 2, 1.01, width, 0.09],
                             transform=ax.get_xaxis_transform())
        icon.set_xlim(-0.5, 0.5)
        icon.set_ylim(0, 1)
        icon.set_aspect('equal')
        icon.axis('off')

        if kind == 'audio':
            color = '#444444'
            icon.add_patch(Polygon([(-0.32, 0.38), (-0.2, 0.38), (-0.04, 0.2),
                                    (-0.04, 0.8), (-0.2, 0.62), (-0.32, 0.62)],
                                   closed=True, facecolor=color, edgecolor='none'))
            for diameter in (0.24, 0.46, 0.68):
                icon.add_patch(Arc((-0.04, 0.5), diameter, diameter, theta1=-45, theta2=45,
                                   color=color, linewidth=2))
        elif kind == 'bolt':
            icon.add_patch(Polygon([(0.07, 0.95), (-0.17, 0.45), (-0.02, 0.45),
                                    (-0.09, 0.05), (0.17, 0.57), (0.02, 0.57)],
                                   closed=True, facecolor='red', edgecolor='none'))

    def plot_142s_structure(self, aligned_df: pd.DataFrame,
                        dff_col: str = '465nm_dFF_baseline',
                        sigma: float = 2,
                        include_baseline: bool = True,
                        xmax: float = 142):
        """
        Plot complete 142-second trial structure with proper phase labeling.
        Shows the CS+ and CS- trial-averaged signal (mean ± SEM).
        xmax sets where the plot ends, in seconds from CS onset (display only).
        """
        plt.figure(figsize=(16, 8))
    
        # Separate baseline and trials
        baseline_data = aligned_df[aligned_df['trial'] == 0]
        trial_data = aligned_df[aligned_df['trial'] != 0]
    
        if include_baseline and not baseline_data.empty:
            # Create time grid for baseline + trials
            time_points = np.linspace(-20, 142, 790)  # -120 to +142 seconds
        else:
            # Create time grid for trials only
            time_points = np.linspace(-20, 142, 650)   # -20 to +142 seconds
    
        colors = {'CS+': 'blue', 'CS-': 'gray'}
    
        for cs_type, color in colors.items():
            trials = trial_data[trial_data['cs_type'] == cs_type]
            if len(trials) == 0:
                print(f"No {cs_type} trials found")
                continue
        
            # Process each trial
            smoothed = []
            for (animal, trial_num), trial_data_subset in trials.groupby(['animal', 'trial']):
                # Interpolate to common time grid
                interp = np.interp(time_points,
                                trial_data_subset['time_trial'],
                                trial_data_subset[dff_col],
                                left=np.nan,
                                right=np.nan)
                if not np.isnan(interp).all():
                    smoothed.append(self._gsmooth(interp, sigma=sigma))
        
            if not smoothed:
                print(f"No valid {cs_type} trials after processing")
                continue
        
            # Calculate mean and SEM
            mean_dff = np.nanmean(smoothed, axis=0)
            sem_dff = np.nanstd(smoothed, axis=0) / np.sqrt(len(smoothed))
        
            # Only draw up to xmax so the y-axis scales to what is visible
            shown = time_points <= xmax
            plt.plot(time_points[shown], mean_dff[shown], color=color, linewidth=2.5,
                    label=cs_type)
            plt.fill_between(time_points[shown], (mean_dff - sem_dff)[shown],
                            (mean_dff + sem_dff)[shown], color=color, alpha=0.15)

        # Add phase markers for 142s trials
        if include_baseline:
            plt.axvspan(-20, 0, color='white', alpha=0.1)

        # Trial phases
        plt.axvspan(0, 20, color='gray', alpha=0.1)
        plt.axvspan(20, 40, color='white', alpha=0.1)
        plt.axvspan(40, 42, color='red', alpha=0.2)
    
        # Add vertical lines at key timepoints
        for timepoint in [0, 20, 40, 42]:
            plt.axvline(timepoint, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
        # Set limits and labels
        plt.xlim(-20, xmax)

        plt.xlabel('Time from CS onset (s)', fontsize=26)
        plt.ylabel(_dff_tag(dff_col), fontsize=26)
        plt.tick_params(axis='both', labelsize=22)
        plt.gca().spines[['top', 'right']].set_visible(False)
        plt.legend(loc='upper right', fontsize=30)
        self._add_phase_icon(plt.gca(), 10, 'audio', xmax + 20)
        self._add_phase_icon(plt.gca(), 41, 'bolt', xmax + 20)
        plt.grid(False)
        plt.tight_layout()

        plt.show()

    def plot_raw_channels(self, data_dir, animals=None, exclude_animals=None,
                          trim_ttl=False, downsample=10, twin_axes=False,
                          figsize=(14, 3.5), title=None):
        """Plot the raw 405 nm and 465 nm channels across the entire session, with
        the dF/F signal in a panel underneath, one block per animal (similar to
        fiberphotopy session plots).

        Parameters
        ----------
        data_dir : str
            Folder of raw .csv recordings (same input as process_and_plot).
        animals : list, optional
            Only plot these animal IDs (e.g. ['m1', 'm3']); None = all.
        exclude_animals : list, optional
            Animal IDs to skip.
        trim_ttl : bool
            If True, trim to the TTL-bounded session window (trim_ttl_pulses).
        downsample : int
            Plot every Nth sample to keep the figure light (1 = no downsampling).
        twin_axes : bool
            If True, put 405 nm on a secondary y-axis (use when the two channels
            have very different scales); otherwise both share one axis.
        figsize : tuple
            (width, height) of the raw panel for EACH animal; the dF/F panel is
            added below it.
        title : str, optional
            Figure title; if None, no title (and the plot ignores any global
            process_and_plot title).
        """
        def _norm(a):
            mm = _re.match(r'[mf]?0*(\d+)', str(a).strip().lower())
            return mm.group(1) if mm else str(a).strip().lower()

        data_files = sorted(Path(data_dir).glob('*.csv'))
        if not data_files:
            print(f"No .csv files found in {data_dir}")
            return

        exclude_norm = {_norm(a) for a in (exclude_animals or [])}
        want_norm = {_norm(a) for a in animals} if animals else None

        sessions = []
        for f in data_files:
            m = _re.search(r'(m\d+)', f.stem.lower())
            animal = m.group(1) if m else f.stem
            if _norm(animal) in exclude_norm:
                continue
            if want_norm is not None and _norm(animal) not in want_norm:
                continue
            df = self.load_and_prepare_data(f, animal)
            if df is None:
                continue
            df = self.clean_data(df)
            if trim_ttl:
                df = self.trim_ttl_pulses(df)
            if not {'time', '405nm', '465nm'}.issubset(df.columns):
                print(f"{animal}: missing time/405nm/465nm columns, skipping")
                continue
            sessions.append((animal, df))

        if not sessions:
            print("No sessions to plot.")
            return

        step = max(1, int(downsample))
        n = len(sessions)
        raw_h, dff_h = figsize[1], 1.6
        fig = plt.figure(figsize=(figsize[0], (raw_h + dff_h) * n))
        gs = fig.add_gridspec(2 * n, 1, height_ratios=[raw_h, dff_h] * n, hspace=0.45)

        for i, (animal, df) in enumerate(sessions):
            # dF/F from the linear (405-based) fit, computed on the full session
            try:
                proc = self.fit_linear(df, Y_sig='465nm', Y_ref='405nm')
            except Exception as e:
                print(f"{animal}: could not compute dF/F ({e})")
                proc = df.assign(**{'465nm_dFF': np.nan})
            d = proc.iloc[::step]

            ax = fig.add_subplot(gs[2 * i])
            axd = fig.add_subplot(gs[2 * i + 1], sharex=ax)

            ax.plot(d['time'], d['465nm'], color='seagreen', linewidth=0.6, label='465 nm (signal)')
            if twin_axes:
                ax2 = ax.twinx()
                ax2.plot(d['time'], d['405nm'], color='purple', linewidth=0.6, label='405 nm (isosbestic)')
                ax2.set_ylabel('405 nm (a.u.)', color='purple', fontsize=9)
                ax2.tick_params(axis='y', labelcolor='purple')
                lines, labels = ax.get_legend_handles_labels()
                l2, lab2 = ax2.get_legend_handles_labels()
                ax.legend(lines + l2, labels + lab2, loc='upper right', fontsize=8)
            else:
                ax.plot(d['time'], d['405nm'], color='purple', linewidth=0.6, alpha=0.8,
                        label='405 nm (isosbestic)')
                ax.legend(loc='upper right', fontsize=8)
            ax.set_title(f'{animal} - raw session', fontsize=11, fontweight='bold')
            ax.set_ylabel('Fluorescence (a.u.)', fontsize=9)
            ax.margins(x=0)
            ax.grid(False)
            plt.setp(ax.get_xticklabels(), visible=False)

            axd.plot(d['time'], d['465nm_dFF'], color='black', linewidth=0.6, label='dF/F')
            axd.axhline(0, color='gray', linewidth=0.6, linestyle=':')
            axd.set_ylabel('dF/F (%)', fontsize=9)
            axd.set_xlabel('Time (s)', fontsize=10)
            axd.margins(x=0)
            axd.grid(False)

        if title:
            fig.suptitle(title, fontsize=14, fontweight='bold')
        # don't inherit a global process_and_plot title on this QC plot
        fig._skip_global_title = True
        fig.tight_layout()
        plt.show()

    def _plot_cs_comparison_bar(self, cs_plus_values: np.ndarray,
                           cs_minus_values: np.ndarray,
                           p_value: float,
                           significance: str,
                           time_window: tuple,
                           save_path: Optional[str] = None, metric: str = 'Mean',
                           plot_title: Optional[str] = None):
        """Plot bar graph comparing CS+ vs CS- responses.

        The y-axis is scaled from the data (means +/- SEM and the individual
        animal points). When the t-test is significant the significance bracket
        is always drawn above the error bars / data points.
        """

        plt.figure(figsize=(8, 8))

        cs_plus_values = np.asarray(cs_plus_values, dtype=float)
        cs_minus_values = np.asarray(cs_minus_values, dtype=float)

        cs_types = ['CS+', 'CS-']
        means = [np.mean(cs_plus_values), np.mean(cs_minus_values)]
        sems = [np.std(cs_plus_values) / np.sqrt(len(cs_plus_values)),
                np.std(cs_minus_values) / np.sqrt(len(cs_minus_values))]

        plt.bar(cs_types, means, yerr=sems, capsize=10, width=0.6,
                color=['blue', 'gray'], alpha=0.7)

        # Individual data points
        all_points = []
        for i, values in enumerate([cs_plus_values, cs_minus_values]):
            x = np.random.normal(i, 0.05, size=len(values))
            plt.scatter(x, values, color='black', alpha=0.6, s=120, zorder=10, edgecolors='black', linewidths=0.8)
            all_points.extend(list(values))

        # Extent of everything drawn (error bars and individual points)
        err_top = max(m + s for m, s in zip(means, sems))
        err_bot = min(m - s for m, s in zip(means, sems))
        data_top = max([err_top] + all_points)
        data_bot = min([err_bot] + all_points + [0.0])
        span = data_top - data_bot
        if span <= 0:
            span = abs(data_top) if data_top != 0 else 1.0

        # Significance bracket: only when significant, always above error bars
        y_line = data_top + 0.10 * span
        y_text = y_line + 0.04 * span
        if significance != 'ns':
            plt.plot([0, 0, 1, 1],
                     [y_line - 0.03 * span, y_line, y_line, y_line - 0.03 * span],
                     color='black', linewidth=1.5)
            plt.text(0.5, y_text, significance, ha='center', va='bottom',
                     fontsize=32, fontweight='bold')

        # Reference line at zero (baseline level after trial normalization)
        plt.axhline(y=0, color='black', linewidth=1, zorder=0)

        # Formatting
        plt.ylabel(f'{metric} CS Response ({time_window[0]}-{time_window[1]}s) '
                   f'{_dff_tag(getattr(self, "_dff_col", None))}',
                   fontsize=18)
        if plot_title:
            plt.title(plot_title, fontsize=22, fontweight='bold')

        # y-axis limits from the data, with headroom above for the bracket and a
        # a small margin below
        y_top = y_text + 0.20 * span
        y_bot = data_bot - 0.05 * span
        plt.ylim(y_bot, y_top)


        plt.yticks(fontsize=16)
        plt.xticks(fontsize=22)
        plt.grid(False)
        _style_bar_axes(plt.gcf())
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 CS comparison plot saved to: {save_path}")

        plt.show()

    def _plot_shock_comparison_bar(self, cs_plus_values: np.ndarray,
                                  cs_minus_values: np.ndarray,
                                  p_value: float,
                                  significance: str,
                                  shock_window: tuple,
                                  save_path: Optional[str] = None,
                                  plot_title: Optional[str] = None):
        """Plot bar graph comparing shock period in CS+ vs equivalent period in CS-"""
    
        plt.figure(figsize=(8, 8))
    
        # Prepare data for plotting
        labels = ['CS+ (Shock)', 'CS- (Control)']
        means = [np.mean(cs_plus_values), np.mean(cs_minus_values)]
        sems = [np.std(cs_plus_values)/np.sqrt(len(cs_plus_values)),
                np.std(cs_minus_values)/np.sqrt(len(cs_minus_values))]
    
        # Create bar plot with distinct colors
        bars = plt.bar(labels, means, yerr=sems, 
                      capsize=10, width=0.6,
                      color=['red', 'gray'], alpha=0.7)
    
        # Add individual data points
        for i, (label, values) in enumerate([('CS+', cs_plus_values), ('CS-', cs_minus_values)]):
            x = np.random.normal(i, 0.05, size=len(values))
            plt.scatter(x, values, color='black', alpha=0.5, s=40, zorder=10, edgecolors='black', linewidths=0.8)
    
        # Calculate dynamic positioning for significance bracket
        y_max = max(means) + max(sems)
        y_line = y_max + 0.2 * abs(y_max)
        y_text = y_line + 0.15 * abs(y_line)
    
        # Draw significance bracket
        plt.plot([0, 0, 1, 1], [y_max, y_line, y_line, y_max], 
                color='black', linewidth=1.5)
    
        # Add significance text
        plt.text(0.5, y_text, significance, ha='center', va='bottom', 
                fontsize=14, fontweight='bold')
    
        # Reference line at zero (baseline level after trial normalization)
        plt.axhline(y=0, color='black', linewidth=1, zorder=0)

        # Formatting
        plt.ylabel(f'Mean Response ({shock_window[0]}-{shock_window[1]}s) (ΔF/F %)', 
                  fontsize=12)
        if plot_title:
            plt.title(plot_title, fontsize=14, fontweight='bold')
    
        # Add p-value annotation
        plt.text(0.5, plt.ylim()[0] - (plt.ylim()[1] - plt.ylim()[0]) * 0.08,
                f'p = {p_value:.4f}', ha='center', fontsize=11)
    
        # Add note about comparison
        plt.figtext(0.5, 0.01, 
                   "Note: Comparing shock period in CS+ trials to equivalent time window (40-42s) in CS- trials",
                   ha='center', fontsize=9, style='italic', alpha=0.7)
    
        plt.grid(False)
    
        # Adjust y-axis limits
        current_ylim = plt.ylim()
        new_ymax = current_ylim[1] + 0.2 * (current_ylim[1] - current_ylim[0])
        plt.ylim(current_ylim[0], new_ymax)
    
        # Adjust layout
        _style_bar_axes(plt.gcf())
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])  # Leave room for bottom text
    
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Shock comparison plot saved to: {save_path}")
    
        plt.show()

    def _plot_phase_comparison_summary(self, results: Dict):
        """Plot summary of CS+ vs CS- comparisons across phases.

        All phase panels share one common y-axis, scaled from the highest and
        lowest values across every phase (means +/- SEM, expanded to include the
        individual points), so phases are directly comparable. Any significance
        bracket is always drawn above the error bars.
        """

        phases = list(results.keys())
        n_phases = len(phases)
        if n_phases == 0:
            return

        # --- First pass: gather data across ALL phases for a shared y-axis ---
        tops, bots, point_vals = [], [], []
        for phase in phases:
            pr = results[phase]
            if not pr:
                continue
            means = [pr['cs_plus_mean'], pr['cs_minus_mean']]
            sems = [pr['cs_plus_sem'], pr['cs_minus_sem']]
            tops.append(max(m + s for m, s in zip(means, sems)))
            bots.append(min(m - s for m, s in zip(means, sems)))
            point_vals.extend(list(pr.get('cs_plus_values', [])))
            point_vals.extend(list(pr.get('cs_minus_values', [])))

        if not tops:
            return

        data_top = max(tops + point_vals) if point_vals else max(tops)
        data_bot = min(bots + point_vals + [0.0]) if point_vals else min(min(bots), 0.0)
        span = data_top - data_bot
        if span <= 0:
            span = abs(data_top) if data_top != 0 else 1.0

        # Shared bracket / text heights (above every error bar and point) and
        # common axis limits used for every panel
        y_line = data_top + 0.10 * span
        y_text = y_line + 0.04 * span
        common_top = y_text + 0.20 * span
        common_bot = data_bot - 0.05 * span

        fig, axes = plt.subplots(1, n_phases, figsize=(5 * n_phases, 8), sharey=True)
        if n_phases == 1:
            axes = [axes]

        for idx, (phase, ax) in enumerate(zip(phases, axes)):
            pr = results[phase]
            if not pr:
                continue

            cs_types = ['CS+', 'CS-']
            means = [pr['cs_plus_mean'], pr['cs_minus_mean']]
            sems = [pr['cs_plus_sem'], pr['cs_minus_sem']]

            ax.bar(cs_types, means, yerr=sems, capsize=10, width=0.6,
                   color=['blue', 'gray'], alpha=0.7)

            cs_plus_values = pr.get('cs_plus_values', [])
            cs_minus_values = pr.get('cs_minus_values', [])
            if cs_plus_values:
                x_plus = np.random.normal(0, 0.05, size=len(cs_plus_values))
                ax.scatter(x_plus, cs_plus_values, color='black', alpha=0.6, s=120, zorder=10, edgecolors='black', linewidths=0.8)
            if cs_minus_values:
                x_minus = np.random.normal(1, 0.05, size=len(cs_minus_values))
                ax.scatter(x_minus, cs_minus_values, color='black', alpha=0.6, s=120, zorder=10, edgecolors='black', linewidths=0.8)

            # Significance bracket at a common height above all error bars
            if pr['p_value'] < 0.05:
                if pr['p_value'] < 0.001:
                    sig = "***"
                elif pr['p_value'] < 0.01:
                    sig = "**"
                else:
                    sig = "*"
                ax.plot([0, 0, 1, 1],
                        [y_line - 0.03 * span, y_line, y_line, y_line - 0.03 * span],
                        color='black', linewidth=1.5)
                ax.text(0.5, y_text, sig, ha='center', va='bottom',
                        fontsize=32, fontweight='bold')

            # Shared y-axis for every panel
            ax.set_ylim(common_bot, common_top)

            if idx == 0:
                ax.set_ylabel(f'Mean {_dff_tag(getattr(self, "_dff_col", None))}', fontsize=18)
            ax.set_title(f'{phase[:1].upper() + phase[1:]} Phase', fontsize=22, fontweight='bold', pad=25)
            ax.tick_params(axis='y', labelsize=16)
            ax.tick_params(axis='x', labelsize=22)
            ax.grid(False)

        _style_bar_axes(plt.gcf())
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])
        plt.subplots_adjust(top=0.88)
        plt.show()

    def _plot_early_vs_late_comparison(self, results: Dict,
                                       share_y: bool = True,
                                       ylim: Optional[Tuple[float, float]] = None):
        """Plot early vs late trials comparison, one SEPARATE figure per CS type.
        Bars = mean +/- SEM with individual animal points; significance placement
        matches the CS+ vs CS- comparison plot. X labels switch to First/Last
        Trial when a single trial is used on each end; y-label says Mean or Max.

        - share_y: put every CS type on one common y-range so CS+ and CS- are
          directly comparable (False restores the old per-figure autoscaling)
        - ylim: explicit (bottom, top) that overrides the computed range
        """
        cs_types = list(results.keys())
        if not cs_types:
            return
        if ylim is None:
            ylim = FIRST_LAST_YLIM    # same y-range across every cohort / notebook

        def _extent(cs_results):
            """Data top/bottom for one CS type: error bars, animal points, and 0."""
            info = cs_results.get('animal_info') or []
            means = [cs_results['early_mean'], cs_results['late_mean']]
            sems = [cs_results['early_sem'], cs_results['late_sem']]
            pts = [ai['early_mean'] for ai in info] + [ai['late_mean'] for ai in info]
            err_top = max(m + s for m, s in zip(means, sems))
            err_bot = min(m - s for m, s in zip(means, sems))
            top = max([err_top] + pts) if pts else err_top
            bot = min([err_bot] + pts + [0.0]) if pts else min(err_bot, 0.0)
            return top, bot

        # Pooled extent across CS types, so both the axis limits and the
        # significance bracket clear the tallest bar of ANY CS type.
        shared_extent = None
        if share_y:
            extents = [_extent(results[c]) for c in cs_types if results[c]]
            if extents:
                shared_extent = (max(t for t, _ in extents), min(b for _, b in extents))
        # Headroom for the significance star must also be shared: if ANY CS type is
        # significant, every figure reserves the same space, so the y-axes match.
        any_sig = any(results[c] and results[c]['p_value'] < 0.05 for c in cs_types)

        for cs_type in cs_types:
            cs_results = results[cs_type]
            if not cs_results:
                continue
            info = cs_results.get('animal_info') or []

            fig, ax = plt.subplots(figsize=(8, 8))

            n_early = len(info[0]['early_trials']) if info else None
            n_late = len(info[0]['late_trials']) if info else None
            single = (n_early == 1 and n_late == 1)
            conditions = ['First Trial', 'Last Trial'] if single else ['Early Trials', 'Late Trials']
            label_type = 'First vs Last Trial' if single else 'Early vs Late Trials'

            means = [cs_results['early_mean'], cs_results['late_mean']]
            sems = [cs_results['early_sem'], cs_results['late_sem']]

            # First/early bar darker, last/late bar lighter
            bar_colors = {'CS+': ['darkgreen', 'limegreen'],
                          'CS-': ['darkmagenta', 'violet']}.get(cs_type, ['dimgray', 'lightgray'])
            ax.bar(conditions, means, yerr=sems, capsize=10, width=0.6,
                   color=bar_colors, alpha=0.7)

            for ai in info:
                ax.scatter(np.random.normal(0, 0.04), ai['early_mean'],
                           color='black', alpha=0.6, s=120, zorder=10, edgecolors='black', linewidths=0.8)
                ax.scatter(np.random.normal(1, 0.04), ai['late_mean'],
                           color='black', alpha=0.6, s=120, zorder=10, edgecolors='black', linewidths=0.8)

            data_top, data_bot = shared_extent if shared_extent else _extent(cs_results)
            span = data_top - data_bot
            if span <= 0:
                span = abs(data_top) if data_top != 0 else 1.0

            y_line = data_top + 0.06 * span
            y_text = y_line + 0.01 * span
            is_sig = cs_results['p_value'] < 0.05
            if is_sig:
                ax.plot([0, 0, 1, 1],
                        [y_line - 0.03 * span, y_line, y_line, y_line - 0.03 * span],
                        color='black', linewidth=1.5)
                ax.text(0.5, y_text, cs_results['significance'],
                        ha='center', va='bottom', fontsize=32, fontweight='bold')

            # Reference line at zero (baseline level after trial normalization)
            ax.axhline(y=0, color='black', linewidth=1, zorder=0)

            _metric = 'Max' if cs_results.get('agg') == 'max' else 'Mean'
            ax.set_ylabel(f'{_metric} CS {_dff_tag(getattr(self, "_dff_col", None))}', fontsize=18)
            ax.set_title(f'{cs_type}: {label_type}', fontsize=22, fontweight='bold')
            ax.tick_params(axis='y', labelsize=16)
            ax.tick_params(axis='x', labelsize=28)
            ax.grid(False)

            if ylim is not None:
                y_bot, y_top = ylim
            else:
                # Tight top: just clear the data, plus room for the star only if drawn
                leave_star_room = any_sig if shared_extent else is_sig
                y_top = (y_text + 0.12 * span) if leave_star_room else (data_top + 0.05 * span)
                y_bot = data_bot - 0.05 * span
            ax.set_ylim(y_bot, y_top)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))   # whole-number ticks only

            _style_bar_axes(plt.gcf())
            plt.tight_layout()
            plt.show()
    def plot_individual_trials(self, aligned_df: pd.DataFrame, 
                              dff_col: str = '465nm_dFF_baseline',
                              animals: List[str] = None,
                              trials: List[int] = None,
                              cs_types: List[str] = None,
                              sigma: float = 1,
                              figsize: Tuple[float, float] = (15, 10)):
        """
        Plot individual trials for specified animals.
        """
        # Filter data based on parameters
        filtered_df = aligned_df.copy()
        
        if animals:
            filtered_df = filtered_df[filtered_df['animal'].isin(animals)]
        if trials:
            filtered_df = filtered_df[filtered_df['trial'].isin(trials)]
        if cs_types:
            filtered_df = filtered_df[filtered_df['cs_type'].isin(cs_types)]
        
        if filtered_df.empty:
            print("No data matches the specified criteria")
            return
        
        # Get unique animals and trials
        unique_animals = filtered_df['animal'].unique()
        unique_trials = sorted(filtered_df['trial'].unique())
        
        # Create subplot grid
        n_animals = len(unique_animals)
        n_trials = len(unique_trials)
        
        fig, axes = plt.subplots(n_animals, n_trials, figsize=figsize, 
                                sharex=True, sharey=True)
        
        if n_animals == 1 and n_trials == 1:
            axes = np.array([[axes]])
        elif n_animals == 1:
            axes = axes.reshape(1, -1)
        elif n_trials == 1:
            axes = axes.reshape(-1, 1)
        
        colors = {'CS+': 'blue', 'CS-': 'red', 'Baseline': 'gray'}
        
        for i, animal in enumerate(unique_animals):
            for j, trial_num in enumerate(unique_trials):
                ax = axes[i, j]
                
                # Get trial data
                trial_data = filtered_df[
                    (filtered_df['animal'] == animal) & 
                    (filtered_df['trial'] == trial_num)
                ]
                
                if not trial_data.empty:
                    cs_type = trial_data['cs_type'].iloc[0]
                    color = colors.get(cs_type, 'black')
                    
                    # Apply smoothing
                    smoothed = self._gsmooth(trial_data[dff_col].values, sigma=sigma)
                    
                    # Plot individual trial
                    ax.plot(trial_data['time_trial'], smoothed, 
                           color=color, linewidth=1.5, alpha=0.8)
                    
                    # Add phase markers
                    self._add_trial_phase_markers(ax)
                    
                    # Set labels
                    if j == 0:  # First column
                        ax.set_ylabel(f'{animal}\nΔF/F (%)', fontsize=10)
                    if i == n_animals - 1:  # Last row
                        ax.set_xlabel('Time from CS (s)', fontsize=10)
                    
                    # Title for top row
                    if i == 0:
                        ax.set_title(f'Trial {trial_num} ({cs_type})', fontsize=11, fontweight='bold')
                    
                    ax.grid(False)
                    ax.set_xlim(-20, 142)
        
        plt.tight_layout()
        plt.show()

    def plot_trial_averages_by_animal(self, aligned_df: pd.DataFrame,
                                     dff_col: str = '465nm_dFF_baseline',
                                     animals: List[str] = None,
                                     cs_types: List[str] = None,
                                     sigma: float = 2,
                                     figsize: Tuple[float, float] = (12, 8)):
        """
        Plot trial averages for each individual animal.
        """
        filtered_df = aligned_df.copy()
        
        if animals:
            filtered_df = filtered_df[filtered_df['animal'].isin(animals)]
        if cs_types:
            filtered_df = filtered_df[filtered_df['cs_type'].isin(cs_types)]
        
        if filtered_df.empty:
            print("No data matches the specified criteria")
            return
        
        # Remove baseline trials
        filtered_df = filtered_df[filtered_df['trial'] != 0]
        
        unique_animals = filtered_df['animal'].unique()
        n_animals = len(unique_animals)
        
        # Create subplots
        fig, axes = plt.subplots(n_animals, 2, figsize=figsize, sharex=True, sharey=True)
        
        if n_animals == 1:
            axes = axes.reshape(1, -1)
        
        colors = {'CS+': 'blue', 'CS-': 'red'}
        
        for i, animal in enumerate(unique_animals):
            animal_data = filtered_df[filtered_df['animal'] == animal]
            
            for j, cs_type in enumerate(['CS+', 'CS-']):
                ax = axes[i, j]
                cs_data = animal_data[animal_data['cs_type'] == cs_type]
                
                if not cs_data.empty:
                    # Create common time grid
                    time_points = np.linspace(-20, 142, 650)
                    
                    # Process each trial
                    smoothed_trials = []
                    trial_numbers = cs_data['trial'].unique()
                    
                    for trial_num in trial_numbers:
                        trial_data = cs_data[cs_data['trial'] == trial_num]
                        
                        if len(trial_data) > 10:  # Minimum data points
                            # Interpolate to common time grid
                            interp = np.interp(time_points,
                                             trial_data['time_trial'],
                                             trial_data[dff_col],
                                             left=np.nan,
                                             right=np.nan)
                            
                            if not np.isnan(interp).all():
                                smoothed = self._gsmooth(interp, sigma=sigma)
                                smoothed_trials.append(smoothed)
                    
                    if smoothed_trials:
                        # Calculate mean and SEM
                        mean_dff = np.nanmean(smoothed_trials, axis=0)
                        sem_dff = np.nanstd(smoothed_trials, axis=0) / np.sqrt(len(smoothed_trials))
                        
                        # Plot
                        color = colors[cs_type]
                        ax.plot(time_points, mean_dff, color=color, linewidth=2)
                        ax.fill_between(time_points, mean_dff - sem_dff, mean_dff + sem_dff,
                                      color=color, alpha=0.3)
                        
                        # Add trial count
                        ax.text(0.02, 0.98, f'n={len(smoothed_trials)} trials', 
                               transform=ax.transAxes, verticalalignment='top',
                               fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                # Add phase markers
                self._add_trial_phase_markers(ax)
                
                # Set labels
                if j == 0:
                    ax.set_ylabel(f'{animal}\nΔF/F (%)', fontsize=11)
                if i == n_animals - 1:
                    ax.set_xlabel('Time from CS (s)', fontsize=11)
                
                ax.set_title(f'{animal} - {cs_type}', fontsize=12, fontweight='bold')
                ax.grid(False)
                ax.set_xlim(-20, 142)
        
        plt.tight_layout()
        plt.show()

    def plot_group_comparison(self, aligned_df: pd.DataFrame,
                             dff_col: str = '465nm_dFF_baseline',
                             group_dict: Dict[str, List[str]] = None,
                             sigma: float = 2,
                             figsize: Tuple[float, float] = (14, 10)):
        """
        Plot group comparisons with individual animal averages.
        
        Parameters:
        - group_dict: Dictionary mapping group names to lists of animal IDs
          Example: {'Group1': ['m1', 'm2'], 'Group2': ['m3', 'm4']}
        """
        if group_dict is None:
            # If no groups specified, treat all animals as one group
            all_animals = aligned_df['animal'].unique()
            group_dict = {'All Animals': list(all_animals)}
        
        # Remove baseline trials
        plot_df = aligned_df[aligned_df['trial'] != 0].copy()
        
        # Create figure with subplots
        n_groups = len(group_dict)
        fig, axes = plt.subplots(2, n_groups, figsize=figsize, sharex=True, sharey=True)
        
        if n_groups == 1:
            axes = axes.reshape(2, 1)
        
        colors = {'CS+': 'blue', 'CS-': 'red'}
        group_colors = plt.cm.Set1(np.linspace(0, 1, n_groups))
        
        for group_idx, (group_name, animal_list) in enumerate(group_dict.items()):
            group_data = plot_df[plot_df['animal'].isin(animal_list)]
            
            if group_data.empty:
                print(f"No data found for group: {group_name}")
                continue
            
            # Plot CS+ and CS- in separate subplots
            for cs_idx, cs_type in enumerate(['CS+', 'CS-']):
                ax = axes[cs_idx, group_idx]
                cs_data = group_data[group_data['cs_type'] == cs_type]
                
                if not cs_data.empty:
                    # Common time grid
                    time_points = np.linspace(-20, 142, 650)
                    
                    # Plot individual animal averages
                    for animal_idx, animal in enumerate(animal_list):
                        animal_cs_data = cs_data[cs_data['animal'] == animal]
                        
                        if not animal_cs_data.empty:
                            # Average all trials for this animal
                            animal_trials = []
                            trial_numbers = animal_cs_data['trial'].unique()
                            
                            for trial_num in trial_numbers:
                                trial_data = animal_cs_data[animal_cs_data['trial'] == trial_num]
                                
                                if len(trial_data) > 10:
                                    interp = np.interp(time_points,
                                                     trial_data['time_trial'],
                                                     trial_data[dff_col],
                                                     left=np.nan,
                                                     right=np.nan)
                                    
                                    if not np.isnan(interp).all():
                                        smoothed = self._gsmooth(interp, sigma=sigma)
                                        animal_trials.append(smoothed)
                            
                            if animal_trials:
                                animal_mean = np.nanmean(animal_trials, axis=0)
                                color = group_colors[group_idx]
                                alpha = 0.7 if len(animal_list) > 1 else 1.0
                                
                                ax.plot(time_points, animal_mean, color=color, 
                                       alpha=alpha, linewidth=1.5, label=animal)
                    
                    # Plot group average
                    all_trials = []
                    for animal in animal_list:
                        animal_cs_data = cs_data[cs_data['animal'] == animal]
                        
                        for trial_num in animal_cs_data['trial'].unique():
                            trial_data = animal_cs_data[animal_cs_data['trial'] == trial_num]
                            
                            if len(trial_data) > 10:
                                interp = np.interp(time_points,
                                                 trial_data['time_trial'],
                                                 trial_data[dff_col],
                                                 left=np.nan,
                                                 right=np.nan)
                                
                                if not np.isnan(interp).all():
                                    smoothed = self._gsmooth(interp, sigma=sigma)
                                    all_trials.append(smoothed)
                    
                    if all_trials:
                        group_mean = np.nanmean(all_trials, axis=0)
                        group_sem = np.nanstd(all_trials, axis=0) / np.sqrt(len(all_trials))
                        
                        ax.plot(time_points, group_mean, color='black', 
                               linewidth=3, linestyle='--', label=f'Group Avg (n={len(all_trials)})')
                        ax.fill_between(time_points, group_mean - group_sem, group_mean + group_sem,
                                      color='black', alpha=0.2)
                
                # Add phase markers
                self._add_trial_phase_markers(ax)
                
                # Labels and titles
                if cs_idx == 0:
                    ax.set_title(f'{group_name}\n{cs_type}', fontsize=12, fontweight='bold')
                else:
                    ax.set_title(cs_type, fontsize=12, fontweight='bold')
                
                if group_idx == 0:
                    ax.set_ylabel('ΔF/F (%)', fontsize=11)
                if cs_idx == 1:
                    ax.set_xlabel('Time from CS (s)', fontsize=11)
                
                ax.grid(False)
                ax.set_xlim(-20, 142)
                
                # Add legend for individual animals if multiple animals per group
                if len(animal_list) > 1 and cs_idx == 0:
                    ax.legend(fontsize=8, loc='upper right')
        
        plt.tight_layout()
        plt.show()

    def _add_trial_phase_markers(self, ax):
        """Add phase markers to trial plots."""
        # Baseline period
        ax.axvspan(-20, 0, color='white', alpha=0.1)
        
        # CS period
        ax.axvspan(0, 20, color='gray', alpha=0.1)
        
        # Trace period
        ax.axvspan(20, 40, color='white', alpha=0.1)
        
        # Shock period
        ax.axvspan(40, 42, color='red', alpha=0.2)
        
        # ITI period
        ax.axvspan(42, 142, color='white', alpha=0.2)
        
        # Vertical lines
        for timepoint in [0, 20, 40, 42]:
            ax.axvline(timepoint, color='black', linestyle='--', alpha=0.5, linewidth=0.8)

    def plot_trial_summary_statistics(self, aligned_df: pd.DataFrame,
                                    dff_col: str = '465nm_dFF_baseline',
                                    response_windows: Dict[str, Tuple[float, float]] = None,
                                    figsize: Tuple[float, float] = (15, 10)):
        """
        Plot summary statistics for trial responses.
        """
        if response_windows is None:
            response_windows = {
                'CS': (0, 20),
                'Trace': (20, 40),
                'Shock': (40, 42),
                'Early ITI': (42, 60)
            }
        
        # Remove baseline trials
        plot_df = aligned_df[aligned_df['trial'] != 0].copy()
        
        # Calculate mean responses for each window
        summary_data = []
        
        for (animal, trial_num, cs_type), trial_data in plot_df.groupby(['animal', 'trial', 'cs_type']):
            trial_summary = {
                'animal': animal,
                'trial': trial_num,
                'cs_type': cs_type
            }
            
            for window_name, (start, end) in response_windows.items():
                window_mask = (trial_data['time_trial'] >= start) & (trial_data['time_trial'] < end)
                window_data = trial_data[window_mask]
                
                if len(window_data) > 0:
                    trial_summary[f'{window_name}_mean'] = window_data[dff_col].mean()
                    trial_summary[f'{window_name}_max'] = window_data[dff_col].max()
                    trial_summary[f'{window_name}_auc'] = window_data[dff_col].sum()
                else:
                    trial_summary[f'{window_name}_mean'] = np.nan
                    trial_summary[f'{window_name}_max'] = np.nan
                    trial_summary[f'{window_name}_auc'] = np.nan
            
            summary_data.append(trial_summary)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Create summary plots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # Plot 1: Mean response by trial and CS type
        window_names = ['CS_mean', 'Trace_mean', 'Shock_mean', 'Early ITI_mean']
        
        for i, window in enumerate(window_names):
            if i >= len(axes):
                break
                
            # Pivot data for plotting
            pivot_data = summary_df.pivot_table(
                index='trial', columns='cs_type', values=window, aggfunc='mean'
            )
            
            if not pivot_data.empty:
                pivot_data.plot(ax=axes[i], marker='o', linestyle='-', linewidth=2, markersize=6, markeredgecolor='black', markeredgewidth=1)
                axes[i].set_title(f'{window.replace("_mean", "")} Response')
                axes[i].set_xlabel('Trial Number')
                axes[i].set_ylabel('ΔF/F (%)')
                axes[i].grid(False)
                axes[i].legend(title='CS Type')
            else:
                axes[i].text(0.5, 0.5, 'No data available', 
                            horizontalalignment='center', verticalalignment='center',
                            transform=axes[i].transAxes)
                axes[i].set_title(f'{window.replace("_mean", "")} Response')
        
        plt.tight_layout()
        plt.show()
        
        return summary_df
    

    def plot_individual_with_group(self, aligned_df: pd.DataFrame,
                               dff_col: str = '465nm_dFF_baseline',
                               animals: List[str] = None,
                               cs_types: List[str] = None,
                               sigma: float = 2,
                               figsize: Tuple[float, float] = None,
                               show_group: bool = True):
        """
        Plot individual animal traces, optionally alongside the group average.
        Now compatible with animal IDs as plain digits or with 'm'/'f' prefix.

        Parameters
        ----------
        show_group : bool
            If True (default), show two panels per CS type: the individual
            animal averages (with the group mean +/- SEM overlaid) and a
            dedicated group-average panel. If False, show only the individual
            animal averages (single column, no group average).
        figsize : tuple, optional
            Figure size. If None, defaults to (16, 12) when show_group is True
            and (8, 12) when show_group is False.
        """
        if figsize is None:
            figsize = (16, 12) if show_group else (8, 12)

        # Filter data based on parameters
        filtered_df = aligned_df.copy()

        # Convert animal IDs in the dataframe to strings (in case stored as int)
        filtered_df['animal'] = filtered_df['animal'].astype(str)

        if animals:
            # Match requested animals robustly against the IDs stored in the data.
            # Handles IDs given with or without an 'm'/'f' sex prefix and with
            # extra text (e.g. 'm1 male'), and data stored either as bare digits
            # ('1') or with a prefix ('m1').
            import re as _re

            def _animal_key(x):
                mm = _re.match(r"\s*([mf]?)\s*0*(\d+)", str(x).strip().lower())
                return (mm.group(1), mm.group(2)) if mm else ('', str(x).strip().lower())

            wanted = [_animal_key(a) for a in animals]

            def _matches(stored):
                sk = _animal_key(stored)
                return any(sk[1] == wk[1] and (sk[0] == wk[0] or not sk[0] or not wk[0])
                           for wk in wanted)

            filtered_df = filtered_df[filtered_df['animal'].apply(_matches)]

            if filtered_df.empty:
                print(f"Warning: none of the requested animals {animals} matched.")
                print(f"Available animals in data: {sorted(aligned_df['animal'].astype(str).unique())}")
                return

        if cs_types:
            filtered_df = filtered_df[filtered_df['cs_type'].isin(cs_types)]

        # Remove baseline trials
        filtered_df = filtered_df[filtered_df['trial'] != 0]

        if filtered_df.empty:
            print("No data matches the specified criteria")
            return

        unique_animals = filtered_df['animal'].unique()
        unique_cs_types = filtered_df['cs_type'].unique()

        time_points = np.linspace(-20, 142, 650)
        animal_colors = plt.cm.Set3(np.linspace(0, 1, len(unique_animals)))
        cs_colors = {'CS+': 'darkblue', 'CS-': 'darkred'}

        n_cs_types = len(unique_cs_types)
        n_cols = 2 if show_group else 1
        fig, axes = plt.subplots(n_cs_types, n_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)

        group_data = {cs_type: [] for cs_type in unique_cs_types}

        for cs_idx, cs_type in enumerate(unique_cs_types):
            cs_data = filtered_df[filtered_df['cs_type'] == cs_type]
            ax_individual = axes[cs_idx, 0]
            ax_group = axes[cs_idx, 1] if show_group else None

            for animal_idx, animal in enumerate(unique_animals):
                animal_cs_data = cs_data[cs_data['animal'] == animal]
                if not animal_cs_data.empty:
                    animal_trials = []
                    trial_numbers = animal_cs_data['trial'].unique()

                    for trial_num in trial_numbers:
                        trial_data = animal_cs_data[animal_cs_data['trial'] == trial_num]
                        if len(trial_data) > 10:
                            interp = np.interp(time_points, trial_data['time_trial'], trial_data[dff_col],
                                              left=np.nan, right=np.nan)
                            if not np.isnan(interp).all():
                                smoothed = self._gsmooth(interp, sigma=sigma)
                                animal_trials.append(smoothed)

                    if animal_trials:
                        animal_mean = np.nanmean(animal_trials, axis=0)
                        # When the group panel is hidden, color individual traces
                        # by CS type (CS+ dark blue, CS- dark red); otherwise use
                        # the per-animal palette.
                        ind_color = (cs_colors.get(cs_type, animal_colors[animal_idx])
                                     if not show_group else animal_colors[animal_idx])
                        ax_individual.plot(time_points, animal_mean, color=ind_color,
                                          linewidth=2, alpha=0.8, label=animal)
                        if show_group:
                            ax_group.plot(time_points, animal_mean, color=animal_colors[animal_idx],
                                         linewidth=1, alpha=0.4)
                        group_data[cs_type].append(animal_mean)

            # Group average (only drawn when show_group is True)
            if show_group and group_data[cs_type]:
                all_animal_means = group_data[cs_type]
                group_mean = np.nanmean(all_animal_means, axis=0)
                group_sem = np.nanstd(all_animal_means, axis=0) / np.sqrt(len(all_animal_means))
                for ax in [ax_individual, ax_group]:
                    ax.plot(time_points, group_mean, color=cs_colors[cs_type], linewidth=3,
                           label=f'Group Avg (n={len(all_animal_means)} animals)')
                    ax.fill_between(time_points, group_mean - group_sem, group_mean + group_sem,
                                   color=cs_colors[cs_type], alpha=0.2)

            # Formatting
            axes_to_format = [ax_individual] + ([ax_group] if show_group else [])
            for ax in axes_to_format:
                self._add_trial_phase_markers(ax)
                ax.set_xlim(-20, 142)
                ax.grid(False)
                ax.set_xlabel('Time from CS (s)', fontsize=11)
                ax.set_ylabel('ΔF/F (%)', fontsize=11)

            ax_individual.set_title(f'{cs_type} - Individual Animal Averages', fontsize=12, fontweight='bold')
            ax_individual.legend(fontsize=9, loc='upper right')
            if show_group:
                ax_group.set_title(f'{cs_type} - Group Average with Individual Traces', fontsize=12, fontweight='bold')
                ax_group.legend(fontsize=9, loc='upper right')

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("INDIVIDUAL ANIMAL SUMMARY")
        print("=" * 50)
        for cs_type in unique_cs_types:
            if group_data[cs_type]:
                n_animals = len(group_data[cs_type])
                print(f"{cs_type}: {n_animals} animals")
                for animal_idx, animal in enumerate(unique_animals):
                    if animal_idx < len(group_data[cs_type]):
                        mean_response = np.nanmean(group_data[cs_type][animal_idx])
                        print(f"  {animal}: mean ΔF/F = {mean_response:.3f}%")

    def plot_max_cs_signal_comparison(self, aligned_df: pd.DataFrame,
                                 dff_col: str = '465nm_dFF_baseline',
                                 cs_window: Tuple[float, float] = (0, 20),
                                 figsize: Tuple[float, float] = (10, 6)):
        """
        Plot maximum photometry signal during CS+ vs CS- tones across all trials.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - cs_window: Time window for CS period (start, end) in seconds
        - figsize: Figure size
        """
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found for analysis")
            return None
    
        # Extract CS period data
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_data = trial_df[cs_mask].copy()
    
        if cs_data.empty:
            print(f"No data found in CS window {cs_window}")
            return None
    
        # Calculate maximum signal for each trial
        max_signals = []
    
        for (animal, trial_num, cs_type), trial_data in cs_data.groupby(['animal', 'trial', 'cs_type']):
            if len(trial_data) > 0:
                max_signal = trial_data[dff_col].max()
                max_signals.append({
                    'animal': animal,
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'max_signal': max_signal,
                    'time_of_max': trial_data.loc[trial_data[dff_col].idxmax(), 'time_trial']
                })
    
        if not max_signals:
            print("No maximum signals calculated")
            return None
    
        max_df = pd.DataFrame(max_signals)
    
        # Create the plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
        # Plot 1: Boxplot with individual points
        cs_types = ['CS+', 'CS-']
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        data_to_plot = []
        for cs_type in cs_types:
            type_data = max_df[max_df['cs_type'] == cs_type]['max_signal'].values
            if len(type_data) > 0:
                data_to_plot.append(type_data)
    
        if data_to_plot:
            # Boxplot
            box_plot = ax1.boxplot(data_to_plot, labels=cs_types, patch_artist=True, widths=0.6)
        
            # Color the boxes
            for patch, cs_type in zip(box_plot['boxes'], cs_types):
                patch.set_facecolor(colors[cs_type])
                patch.set_alpha(0.6)
        
            # Add individual points with jitter
            for i, cs_type in enumerate(cs_types):
                type_data = max_df[max_df['cs_type'] == cs_type]['max_signal'].values
                if len(type_data) > 0:
                    # Add jitter to x positions
                    x_pos = np.random.normal(i + 1, 0.04, size=len(type_data))
                    ax1.scatter(x_pos, type_data, alpha=0.6, color=colors[cs_type], s=50, edgecolors='black', linewidth=0.8)
    
        ax1.set_ylabel('Maximum ΔF/F during CS (%)', fontsize=12)
        ax1.set_title('Maximum CS Response\nComparison', fontsize=13, fontweight='bold')
        ax1.grid(False)
    
        # Plot 2: Bar plot with SEM
        summary_stats = max_df.groupby('cs_type')['max_signal'].agg(['mean', 'sem', 'count']).reset_index()
    
        for i, (_, row) in enumerate(summary_stats.iterrows()):
            ax2.bar(i, row['mean'], yerr=row['sem'], 
                    color=colors[row['cs_type']], alpha=0.7, 
                    capsize=5, label=f"{row['cs_type']} (n={int(row['count'])})")
    
        ax2.set_xticks(range(len(summary_stats)))
        ax2.set_xticklabels(summary_stats['cs_type'])
        ax2.set_ylabel('Mean Maximum ΔF/F (%)', fontsize=12)
        ax2.set_title('Mean Maximum Response\nwith SEM', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(False)
    
        _style_bar_axes(plt.gcf())
        plt.tight_layout()
        plt.show()
    
        # Print statistical summary
        print("MAXIMUM CS SIGNAL COMPARISON")
        print("=" * 50)
    
        for cs_type in cs_types:
            type_data = max_df[max_df['cs_type'] == cs_type]
            if len(type_data) > 0:
                mean_val = type_data['max_signal'].mean()
                sem_val = type_data['max_signal'].sem()
                n_trials = len(type_data)
                n_animals = type_data['animal'].nunique()
            
                print(f"\n{cs_type}:")
                print(f"  Trials: {n_trials}")
                print(f"  Animals: {n_animals}")
                print(f"  Mean max ΔF/F: {mean_val:.3f} ± {sem_val:.3f}%")
                print(f"  Range: {type_data['max_signal'].min():.3f} to {type_data['max_signal'].max():.3f}%")
    
        # Perform statistical test if we have both CS types
        cs_plus_data = max_df[max_df['cs_type'] == 'CS+']['max_signal']
        cs_minus_data = max_df[max_df['cs_type'] == 'CS-']['max_signal']
    
        if len(cs_plus_data) > 0 and len(cs_minus_data) > 0:
            # Use independent t-test since these are different trials
            t_stat, p_value = stats.ttest_ind(cs_plus_data, cs_minus_data, equal_var=False)
        
            print(f"\nStatistical Comparison (Welch's t-test):")
            print(f"  t-statistic: {t_stat:.3f}")
            print(f"  p-value: {p_value:.4f}")
        
            if p_value < 0.001:
                significance = '***'
            elif p_value < 0.01:
                significance = '**'
            elif p_value < 0.05:
                significance = '*'
            else:
                significance = 'ns'
        
            print(f"  Significance: {significance}")
    
        return max_df

    def plot_max_cs_by_trial(self, aligned_df: pd.DataFrame,
                        dff_col: str = '465nm_dFF_baseline',
                        cs_window: Tuple[float, float] = (0, 20),
                        figsize: Tuple[float, float] = (12, 6)):
        """
        Plot maximum CS signal by trial number to see learning progression.
        Trial numbering resets for each CS type (first CS+ = 1, first CS- = 1)
        """
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        # Extract CS period data
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_data = trial_df[cs_mask].copy()
    
        # Calculate maximum signal for each trial
        max_by_trial = []
    
        for (animal, trial_num, cs_type), trial_data in cs_data.groupby(['animal', 'trial', 'cs_type']):
            if len(trial_data) > 0:
                max_signal = trial_data[dff_col].max()
                max_by_trial.append({
                    'animal': animal,
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'max_signal': max_signal
                })
    
        if not max_by_trial:
            return None
    
        max_trial_df = pd.DataFrame(max_by_trial)
    
        # Create sequential trial numbering within each CS type
        sequential_data = []
    
        for cs_type in ['CS+', 'CS-']:
            type_data = max_trial_df[max_trial_df['cs_type'] == cs_type].copy()
            if not type_data.empty:
                # Get unique original trial numbers and sort them
                original_trials = sorted(type_data['trial'].unique())
            
                # Create mapping from original trial number to sequential (1, 2, 3...)
                trial_mapping = {original: sequential + 1 for sequential, original in enumerate(original_trials)}
            
                # Apply the mapping
                type_data['sequential_trial'] = type_data['trial'].map(trial_mapping)
                sequential_data.append(type_data)
    
        if not sequential_data:
            return None
    
        sequential_df = pd.concat(sequential_data, ignore_index=True)
    
        # Create plot
        plt.figure(figsize=figsize)
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
        markers = {'CS+': 'o', 'CS-': 's'}
    
        for cs_type in ['CS+', 'CS-']:
            type_data = sequential_df[sequential_df['cs_type'] == cs_type]
        
            if not type_data.empty:
                # Calculate mean and SEM for each sequential trial number
                trial_stats = type_data.groupby('sequential_trial')['max_signal'].agg(['mean', 'sem', 'count']).reset_index()
            
                plt.errorbar(trial_stats['sequential_trial'], trial_stats['mean'], 
                            yerr=trial_stats['sem'], marker=markers[cs_type],
                            color=colors[cs_type], linewidth=2, markersize=8,
                            capsize=4, label=f'{cs_type}', alpha=0.8, markeredgecolor='black', markeredgewidth=1)
            
                # Add individual points with slight jitter
                for trial_num in type_data['sequential_trial'].unique():
                    trial_data = type_data[type_data['sequential_trial'] == trial_num]['max_signal']
                    x_jitter = np.random.normal(trial_num, 0.05, size=len(trial_data))
                    plt.scatter(x_jitter, trial_data, color=colors[cs_type], 
                           alpha=0.4, s=30, edgecolors='black', linewidth=0.8)
    
        plt.xlabel('Trial Number (Sequential by CS Type)', fontsize=12)
        plt.ylabel('Maximum ΔF/F during CS (%)', fontsize=12)
        plt.legend()
        plt.grid(False)
    
        # Set x-axis to show integers only, from 1 to max sequential trial
        max_trial = sequential_df['sequential_trial'].max()
        plt.xticks(range(1, max_trial + 1))
    
        plt.tight_layout()
        plt.show()
    
        # Print some info about the trial mapping
        print("TRIAL NUMBERING MAPPING:")
        print("=" * 40)
        for cs_type in ['CS+', 'CS-']:
            type_data = sequential_df[sequential_df['cs_type'] == cs_type]
            if not type_data.empty:
                original_trials = sorted(max_trial_df[max_trial_df['cs_type'] == cs_type]['trial'].unique())
                print(f"{cs_type}: {original_trials} → {list(range(1, len(original_trials) + 1))}")
    
        return sequential_df

    def plot_pre_post_comparison(self, df_prepost: pd.DataFrame, 
                        event_name: str,
                        yvar: str = "465nm_dFF_baseline",
                        figsize: Tuple[float, float] = (14, 8)):
        """
        Plot pre-post comparison between CS+ and CS- as bar graphs.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
        colors = {'CS+': ['lightblue', 'darkblue'], 'CS-': ['lightcoral', 'darkred']}
        bar_width = 0.35
        x_pos = np.arange(2)  # Pre and Post positions
    
        # Plot 1: Group means with individual points
        summary_data = []
    
        for cs_type in ['CS+', 'CS-']:
            cs_data = df_prepost[df_prepost['cs_type'] == cs_type]
        
            if not cs_data.empty:
                # Get epoch names
                epochs = cs_data['epoch'].unique()
                pre_epoch = [epoch for epoch in epochs if 'pre-' in epoch][0]
                post_epoch = [epoch for epoch in epochs if 'post-' in epoch][0]
            
                # Calculate mean and SEM for each epoch
                pre_vals = cs_data[cs_data['epoch'] == pre_epoch][yvar]
                post_vals = cs_data[cs_data['epoch'] == post_epoch][yvar]
            
                pre_mean = pre_vals.mean()
                pre_sem = pre_vals.sem()
                post_mean = post_vals.mean()
                post_sem = post_vals.sem()
            
                # Plot bars
                ax1.bar(x_pos[0] + (0 if cs_type == 'CS+' else bar_width), pre_mean, 
                    bar_width, yerr=pre_sem, color=colors[cs_type][0], 
                    alpha=0.8, label=f'{cs_type} Pre', capsize=5)
                ax1.bar(x_pos[1] + (0 if cs_type == 'CS+' else bar_width), post_mean, 
                    bar_width, yerr=post_sem, color=colors[cs_type][1], 
                    alpha=0.8, label=f'{cs_type} Post', capsize=5)
            
                # Add individual points with jitter
                x_jitter_pre = np.random.normal(x_pos[0] + (0 if cs_type == 'CS+' else bar_width), 
                                            0.02, size=len(pre_vals))
                x_jitter_post = np.random.normal(x_pos[1] + (0 if cs_type == 'CS+' else bar_width), 
                                            0.02, size=len(post_vals))
            
                ax1.scatter(x_jitter_pre, pre_vals, color=colors[cs_type][0], 
                        alpha=0.6, s=40, edgecolors='black', linewidth=0.8)
                ax1.scatter(x_jitter_post, post_vals, color=colors[cs_type][1], 
                        alpha=0.6, s=40, edgecolors='black', linewidth=0.8)
            
                summary_data.append({
                    'cs_type': cs_type,
                    'pre_mean': pre_mean,
                    'pre_sem': pre_sem,
                    'post_mean': post_mean,
                    'post_sem': post_sem,
                    'n_pre': len(pre_vals),
                    'n_post': len(post_vals)
                })
    
        # Customize first plot
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel(f'{yvar} (%)')
        ax1.set_title(f'Pre-Post {event_name} Response\n(Group Means ± SEM)', fontsize=14, fontweight='bold')
        ax1.set_xticks(x_pos + bar_width/2)
        ax1.set_xticklabels(['Pre', 'Post'])
        ax1.legend()
        ax1.grid(False)
    
        # Plot 2: Differences (Post - Pre)
        diff_data = []
        cs_labels = []
    
        for cs_type in ['CS+', 'CS-']:
            cs_data = df_prepost[df_prepost['cs_type'] == cs_type]
        
            if not cs_data.empty:
                # Get epoch names
                epochs = cs_data['epoch'].unique()
                pre_epoch = [epoch for epoch in epochs if 'pre-' in epoch][0]
                post_epoch = [epoch for epoch in epochs if 'post-' in epoch][0]
            
                # Calculate difference for each animal/trial
                pivot_df = cs_data.pivot_table(
                    index=['animal', 'trial'], 
                    columns='epoch', 
                    values=yvar
                ).reset_index().dropna(subset=[pre_epoch, post_epoch])
            
                if not pivot_df.empty:
                    differences = pivot_df[post_epoch] - pivot_df[pre_epoch]
                    diff_mean = differences.mean()
                    diff_sem = differences.sem()
                
                    # Plot bar for difference
                    position = 0 if cs_type == 'CS+' else 1
                    ax2.bar(position, diff_mean, bar_width, yerr=diff_sem,
                        color=colors[cs_type][1], alpha=0.7, capsize=5,
                        label=f'{cs_type} (n={len(differences)})')
                
                    # Add individual points
                    x_jitter = np.random.normal(position, 0.02, size=len(differences))
                    ax2.scatter(x_jitter, differences, color=colors[cs_type][1],
                            alpha=0.6, s=40, edgecolors='black', linewidth=0.8)
                
                    diff_data.append(differences)
                    cs_labels.append(cs_type)
    
        # Customize second plot
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
        ax2.set_xlabel('CS Type')
        ax2.set_ylabel('Post - Pre ΔF/F (%)')
        ax2.set_title(f'{event_name} Response Change\n(Post minus Pre)', fontsize=14, fontweight='bold')
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(cs_labels)
        ax2.legend()
        ax2.grid(False)
    
        _style_bar_axes(plt.gcf())
        plt.tight_layout()
        plt.show()
    
        # Print summary statistics
        print(f"\nPRE-POST {event_name.upper()} ANALYSIS SUMMARY")
        print("=" * 50)
        for summary in summary_data:
            print(f"\n{summary['cs_type']}:")
            print(f"  Pre:  {summary['pre_mean']:.3f} ± {summary['pre_sem']:.3f}% (n={summary['n_pre']})")
            print(f"  Post: {summary['post_mean']:.3f} ± {summary['post_sem']:.3f}% (n={summary['n_post']})")
            change = summary['post_mean'] - summary['pre_mean']
            percent_change = (change / abs(summary['pre_mean'])) * 100 if summary['pre_mean'] != 0 else 0
            print(f"  Change: {change:+.3f}% ({percent_change:+.1f}%)")
    
        return diff_data
    

    def _plot_trial_by_trial_analysis(self, metrics_df: pd.DataFrame,
                                    analysis_windows: Dict[str, Tuple[float, float]],
                                    output_dir: Optional[str] = None):
        """Create comprehensive plots for trial-by-trial analysis."""
    
        # Plot 1: Mean response by trial for key windows
        key_windows = ['Baseline', 'CS', 'Trace', 'Shock']
        n_windows = len(key_windows)
    
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        for i, window in enumerate(key_windows):
            if i >= len(axes):
                break
                
            ax = axes[i]
            mean_col = f'{window}_mean'
        
            if mean_col not in metrics_df.columns:
                continue
        
            for cs_type in ['CS+', 'CS-']:
                cs_data = metrics_df[metrics_df['cs_type'] == cs_type]
            
                if not cs_data.empty:
                    # Group by trial and calculate mean ± SEM
                    trial_stats = cs_data.groupby('trial')[mean_col].agg(['mean', 'sem', 'count']).reset_index()
                
                    if not trial_stats.empty:
                        ax.errorbar(trial_stats['trial'], trial_stats['mean'], 
                                yerr=trial_stats['sem'], marker='o', linestyle='-',
                                color=colors[cs_type], label=cs_type, alpha=0.8,
                                capsize=3, markeredgecolor='black', markeredgewidth=1)
        
            ax.set_xlabel('Trial Number')
            ax.set_ylabel(f'Mean ΔF/F (%)')
            ax.set_title(f'{window} Period Response by Trial')
            ax.legend()
            ax.grid(False)
    
        plt.tight_layout()
        plt.show()
    
        # Plot 2: CS+ vs CS- comparison across trials
        self._plot_cs_comparison_across_trials(metrics_df, analysis_windows)
    
        # Plot 3: Animal-level trajectories
        self._plot_animal_trial_trajectories(metrics_df)

    def _plot_cs_comparison_across_trials(self, metrics_df: pd.DataFrame,
                                        analysis_windows: Dict[str, Tuple[float, float]]):
        """Plot CS+ vs CS- comparison across all trials."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
    
        comparison_windows = ['CS_mean', 'Trace_mean', 'Shock_mean', 'Early_ITI_mean']
    
        for i, window_col in enumerate(comparison_windows):
            if i >= len(axes) or window_col not in metrics_df.columns:
                continue
            
            ax = axes[i]
        
            # Create pivot table for easier plotting
            pivot_data = metrics_df.pivot_table(
                index='trial', columns='cs_type', values=window_col, aggfunc='mean'
            )
        
            if not pivot_data.empty:
                pivot_data.plot(ax=ax, marker='o', linestyle='-', linewidth=2, markersize=6, markeredgecolor='black', markeredgewidth=1)
                ax.set_xlabel('Trial Number')
                ax.set_ylabel('Mean ΔF/F (%)')
                ax.set_title(f'{window_col.replace("_mean", "")} Response')
                ax.grid(False)
                ax.legend(title='CS Type')
    
        plt.tight_layout()
        plt.show()

    def _plot_animal_trial_trajectories(self, metrics_df: pd.DataFrame):
        """Plot individual animal trajectories across trials."""
        animals = metrics_df['animal'].unique()
        n_animals = len(animals)
    
        if n_animals == 0:
            return
    
        # Create subplot grid
        n_cols = min(3, n_animals)
        n_rows = (n_animals + n_cols - 1) // n_cols
    
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    
        if n_animals == 1:
            axes = np.array([axes])
        if n_rows == 1:
            axes = axes.reshape(1, -1)
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        for idx, animal in enumerate(animals):
            row = idx // n_cols
            col = idx % n_cols
        
            if n_rows == 1:
                ax = axes[col]
            else:
                ax = axes[row, col]
        
            animal_data = metrics_df[metrics_df['animal'] == animal]
        
            for cs_type in ['CS+', 'CS-']:
                cs_animal_data = animal_data[animal_data['cs_type'] == cs_type]
            
                if not cs_animal_data.empty:
                    ax.plot(cs_animal_data['trial'], cs_animal_data['CS_mean'], 
                        marker='o', linestyle='-', color=colors[cs_type],
                        label=cs_type, alpha=0.8, markeredgecolor='black', markeredgewidth=1)
        
            ax.set_xlabel('Trial Number')
            ax.set_ylabel('CS Response ΔF/F (%)')
            ax.set_title(f'Animal {animal}')
            ax.legend()
            ax.grid(False)
    
        # Remove empty subplots
        for idx in range(len(animals), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            if n_rows == 1:
                fig.delaxes(axes[col])
            else:
                fig.delaxes(axes[row, col])
    
        plt.tight_layout()
        plt.show()

    def plot_trial_averages_across_animals(self, aligned_df: pd.DataFrame,
                                 dff_col: str = '465nm_dFF_baseline',
                                 trials_to_plot: List[int] = None,
                                 cs_types: List[str] = None,
                                exclude_animals: Optional[List[str]] = None,
                                 sigma: float = 2,
                                 figsize: Tuple[float, float] = (16, 12),
                                 title: Optional[str] = None,
                                 title_y: float = 1.02,
                                 title_fontsize: float = 16):
        """
        Plot F/F activity where each trial number is averaged across all animals.

        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - trials_to_plot: List of specific trials to plot (None = all trials)
        - cs_types: List of CS types to plot (None = both CS+ and CS-)
        - sigma: Smoothing parameter
        - exclude_animals: exclude trials with bad data
        - figsize: Figure size
        """
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()

        if trial_df.empty:
            print("No trial data found")
            return None

        # Filter by CS types if specified
        if cs_types is None:
            cs_types = ['CS+', 'CS-']
        trial_df = trial_df[trial_df['cs_type'].isin(cs_types)]

        # Filter by trials if specified
        if trials_to_plot is not None:
            trial_df = trial_df[trial_df['trial'].isin(trials_to_plot)]

        if trial_df.empty:
            print("No data matches the specified criteria")
            return None

        # Get unique trials and CS types
        unique_trials = sorted(trial_df['trial'].unique())
        unique_cs_types = trial_df['cs_type'].unique()

        print(f"Plotting trials: {unique_trials}")
        print(f"CS types: {list(unique_cs_types)}")

        # Create common time grid
        time_points = np.linspace(-20, 142, 650)

        # Create figure with subplots
        n_trials = len(unique_trials)
        n_cols = min(4, n_trials)  # Maximum 4 columns
        n_rows = (n_trials + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True)

        # Handle single subplot case
        if n_trials == 1:
            axes = np.array([axes])
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        colors = {'CS+': 'blue', 'CS-': 'gray'}

        # Process each trial
        for idx, trial_num in enumerate(unique_trials):
            row = idx // n_cols
            col = idx % n_cols

            if n_rows == 1:
                ax = axes[col]
            else:
                ax = axes[row, col]

            # Process each CS type for this trial
            for cs_type in unique_cs_types:
                # Get all data for this trial number and CS type across all animals
                trial_cs_data = trial_df[(trial_df['trial'] == trial_num) & 
                                    (trial_df['cs_type'] == cs_type)]

                if trial_cs_data.empty:
                    continue

                # Process each animal's data for this trial
                animal_traces = []

                for animal in trial_cs_data['animal'].unique():
                    animal_data = trial_cs_data[trial_cs_data['animal'] == animal]

                    if len(animal_data) > 10:  # Minimum data points
                        # Interpolate to common time grid
                        interp = np.interp(time_points,
                                        animal_data['time_trial'],
                                        animal_data[dff_col],
                                        left=np.nan,
                                        right=np.nan)

                        if not np.isnan(interp).all():
                            smoothed = self._gsmooth(interp, sigma=sigma)
                            animal_traces.append(smoothed)

                if animal_traces:
                    # Calculate mean and SEM across animals
                    mean_trace = np.nanmean(animal_traces, axis=0)
                    sem_trace = np.nanstd(animal_traces, axis=0) / np.sqrt(len(animal_traces))

                    # Plot the average trace for this trial
                    ax.plot(time_points, mean_trace, 
                        color=colors[cs_type], linewidth=2.5,
                        label=cs_type)
                    ax.fill_between(time_points, mean_trace - sem_trace, mean_trace + sem_trace,
                                color=colors[cs_type], alpha=0.2)

            # Add phase markers
            self._add_trial_phase_markers(ax)

            # Set labels and title
            ax.set_title(f'Trial {trial_num}', fontsize=12, fontweight='bold')
            ax.set_xlim(-20, 142)
            ax.tick_params(axis='y', labelsize=14)
            ax.grid(False)

            # Add labels to bottom row and left column only
            if row == n_rows - 1:
                ax.set_xlabel('Time from CS (s)', fontsize=10)
            if col == 0:
                ax.set_ylabel(_dff_tag(dff_col), fontsize=16)

            # Add legend to first subplot only, always listing CS+ then CS-
            # (each trial has only one CS type, so build the entries by hand)
            if idx == 0:
                legend_handles = [plt.Line2D([0], [0], color=colors[cs], linewidth=2.5, label=cs)
                                  for cs in ['CS+', 'CS-']]
                ax.legend(handles=legend_handles, fontsize=9, loc='upper right')

        # Remove empty subplots
        for idx in range(len(unique_trials), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            if n_rows == 1:
                fig.delaxes(axes[col])
            else:
                fig.delaxes(axes[row, col])

        plt.tight_layout()
        if title:
            plt.suptitle(title, fontsize=title_fontsize, fontweight='bold', y=title_y)
        plt.show()

        return self._get_trial_average_statistics(trial_df, unique_trials, dff_col)
    

    def plot_cs_plus_trial_averages_across_animals(
        self,
        aligned_df: pd.DataFrame,
        dff_col: str = '465nm_dFF_baseline',
        max_trials: int = 10,
        exclude_animals: Optional[List[str]] = None,
        sigma: float = 2,
        n_cols: int = 4,                 # NEW: number of columns (default 4)
        figure_title: str = None,        # NEW: custom title (None = auto)
        figsize: Tuple[float, float] = (16, 12)
    ):
        """
        Plot CS+ trials sequentially numbered 1..max_trials, where each
        subplot shows the average ± SEM across animals for that sequential CS+ trial.

        Parameters
        ----------
        aligned_df : pd.DataFrame
            Output of `align_trials_142s_with_baseline` (or the combined DataFrame
            from `process_and_plot`).
        dff_col : str, optional
            Column name for the dFF signal (default '465nm_dFF_baseline').
        max_trials : int, optional
            Number of sequential CS+ trials to plot (default 10).
        exclude_animals : List[str], optional
            Animal IDs to exclude from analysis.
        sigma : float, optional
            Smoothing factor (default 2).
        figsize : Tuple[float, float], optional
            Figure size in inches.
        """
        # Apply animal exclusions
        if exclude_animals:
            exclude_animals = [str(animal).lower() for animal in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only CS+ trials (trial != 0 is baseline)
        cs_plus_df = aligned_df[(aligned_df['cs_type'] == 'CS+') & (aligned_df['trial'] != 0)].copy()

        if cs_plus_df.empty:
            print("No CS+ trial data found.")
            return

        # Get original trial numbers, sorted in the order they occurred
        original_trials = sorted(cs_plus_df['trial'].unique())
        # Limit to max_trials
        original_trials = original_trials[:max_trials]
        n_trials = len(original_trials)

        if n_trials == 0:
            print("No CS+ trials to plot after filtering.")
            return

        print(f"Plotting sequential trials 1..{n_trials} (original trial numbers: {original_trials})")

        # Create time grid
        time_points = np.linspace(-20, 142, 650)

        # Setup subplot grid
        n_cols = min(n_cols, n_trials)
        n_rows = (n_trials + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True)
        if n_trials == 1:
            axes = np.array([axes])
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        # For each sequential index (1-indexed)
        for seq_idx, orig_trial in enumerate(original_trials, start=1):
            row = (seq_idx - 1) // n_cols
            col = (seq_idx - 1) % n_cols
            ax = axes[row, col]

            # Get data for this original trial number
            trial_data = cs_plus_df[cs_plus_df['trial'] == orig_trial]

            if trial_data.empty:
                continue

            # Process each animal's data for this trial
            animal_traces = []
            for animal in trial_data['animal'].unique():
                animal_data = trial_data[trial_data['animal'] == animal]
                if len(animal_data) > 10:
                    interp = np.interp(time_points,
                                       animal_data['time_trial'],
                                       animal_data[dff_col],
                                       left=np.nan, right=np.nan)
                    if not np.isnan(interp).all():
                        smoothed = self._gsmooth(interp, sigma=sigma)
                        animal_traces.append(smoothed)

            if animal_traces:
                mean_trace = np.nanmean(animal_traces, axis=0)
                sem_trace = np.nanstd(animal_traces, axis=0) / np.sqrt(len(animal_traces))
                ax.plot(time_points, mean_trace, color='blue', linewidth=2.5,
                        label=f'n={len(animal_traces)} animals')
                ax.fill_between(time_points, mean_trace - sem_trace, mean_trace + sem_trace,
                                color='blue', alpha=0.2)

            # Add phase markers
            self._add_trial_phase_markers(ax)

            # Set title: "Trial 1", "Trial 2", etc.
            ax.set_title(f'Trial {seq_idx}', fontsize=12, fontweight='bold')
            ax.set_xlim(-20, 142)
            ax.grid(False)

            if row == n_rows - 1:
                ax.set_xlabel('Time from CS (s)', fontsize=10)
            if col == 0:
                ax.set_ylabel('ΔF/F (%)', fontsize=10)

            if seq_idx == 1:
                ax.legend(fontsize=9, loc='upper right')

        # Remove empty subplots
        for idx in range(n_trials, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            fig.delaxes(axes[row, col])

        plt.tight_layout()
        if figure_title:
            plt.suptitle(figure_title, fontsize=16, fontweight='bold', y=1.02)
        plt.show()

    def plot_single_cs_plus_trial_average(
        self,
        aligned_df: pd.DataFrame,
        trial_num: int,
        dff_col: str = '465nm_dFF_baseline',
        exclude_animals: Optional[List[str]] = None,
        sigma: float = 2,
        figsize: Tuple[float, float] = (8, 6),
        title: Optional[str] = None,
        show_legend: bool = True,
        ylim: Optional[Tuple[float, float]] = None     
    ) -> plt.Figure:
        """
        Plot the average CS+ trace for a single sequential trial number,
        averaged across all animals that completed that trial.

        Parameters
        ----------
        aligned_df : pd.DataFrame
            Aligned trial data.
        trial_num : int
            Sequential trial number (1,2,3,...), NOT the original behavioral trial number.
        dff_col : str
            dFF column name.
        exclude_animals : list, optional
            Animal IDs to exclude.
        sigma : float
            Smoothing factor.
        figsize : tuple
            Figure size (width, height).
        title : str, optional
            Custom title. If None, defaults to 'CS+ Trial {trial_num}'.
        show_legend : bool
            Whether to display the legend (shows number of animals).
        ylim : tuple, optional
            (ymin, ymax) to set fixed y‑axis limits.

        Returns
        -------
        plt.Figure
            The generated figure.
        """
        # Apply exclusions
        if exclude_animals:
            exclude_animals = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only CS+ trials, no baseline
        cs_plus = aligned_df[(aligned_df['cs_type'] == 'CS+') & (aligned_df['trial'] != 0)].copy()
        if cs_plus.empty:
            raise ValueError("No CS+ trial data found.")

       # Get original trial numbers in the order they occurred
        original_trials = sorted(cs_plus['trial'].unique())
        if trial_num < 1 or trial_num > len(original_trials):
            raise ValueError(f"Trial number must be between 1 and {len(original_trials)}. Got {trial_num}.")

        original_trial = original_trials[trial_num - 1]   # convert sequential to original

        # Filter data for this specific original trial
        trial_data = cs_plus[cs_plus['trial'] == original_trial].copy()
        if trial_data.empty:
            raise ValueError(f"No data found for sequential trial {trial_num} (original trial {original_trial}).")

        # Create common time grid
        time_points = np.linspace(-20, 142, 650)

        # Process each animal
        animal_traces = []
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            if len(animal_data) > 10:
                interp = np.interp(time_points,
                                   animal_data['time_trial'],
                                   animal_data[dff_col],
                                   left=np.nan, right=np.nan)
                if not np.isnan(interp).all():
                    smoothed = self._gsmooth(interp, sigma=sigma)
                    animal_traces.append(smoothed)

        if not animal_traces:
            raise ValueError("No valid animal traces after processing.")

        # Calculate mean and SEM
        mean_trace = np.nanmean(animal_traces, axis=0)
        sem_trace = np.nanstd(animal_traces, axis=0) / np.sqrt(len(animal_traces))

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        # Plot mean ± SEM
        ax.plot(time_points, mean_trace, color='blue', linewidth=2.5,
                label=f'Mean (n={len(animal_traces)} animals)')
        ax.fill_between(time_points, mean_trace - sem_trace, mean_trace + sem_trace,
                        color='blue', alpha=0.2)

        # Add phase markers
        self._add_trial_phase_markers(ax)

        # Labels and title
        ax.set_xlabel('Time from CS onset (s)', fontsize=12)
        ax.set_ylabel(f'ΔF/F (%)', fontsize=12)
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(-20, 142)
        ax.grid(False)
        if show_legend:
            ax.legend(loc='upper right')

        # Apply fixed y‑axis limits if provided
        if ylim is not None:
            ax.set_ylim(ylim)
        print(f"Trial {trial_num}: setting ylim to {ylim}")

        plt.tight_layout()
        return fig

    def plot_cs_plus_max_signal_over_trials(
        self,
        aligned_df: pd.DataFrame,
        dff_col: str = '465nm_dFF_baseline',
        cs_window: Tuple[float, float] = (0, 20),
        max_trials: int = 10,
        exclude_animals: Optional[List[str]] = None,
        show_individuals: bool = False,
        figsize: Tuple[float, float] = (10, 6),
        ylabel: str = None,
        title: str = None
    ):
        """
        Plot the maximum dFF signal during CS+ trials across sequential trials.

        Parameters
        ----------
        aligned_df : pd.DataFrame
            Aligned trial data (output of align_trials_142s_with_baseline or process_and_plot).
        dff_col : str
            Column name for dFF signal (default '465nm_dFF_baseline').
        cs_window : tuple
            Time window defining the CS period (start, end) in seconds (default (0,20)).
        max_trials : int
            Maximum number of sequential CS+ trials to plot (default 10).
        exclude_animals : list, optional
            Animal IDs to exclude.
        show_individuals : bool
            If True, plot individual animal trajectories as faint lines.
        figsize : tuple
            Figure size (width, height).
        ylabel : str, optional
            Y‑axis label; auto‑generated if None.
        title : str, optional
            Figure title; auto‑generated if None.
        """
        # Apply exclusions
        if exclude_animals:
            exclude_animals = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only CS+ trials, discard baseline
        cs_plus = aligned_df[(aligned_df['cs_type'] == 'CS+') & (aligned_df['trial'] != 0)].copy()
        if cs_plus.empty:
            print("No CS+ trial data found.")
            return

        # Filter data to CS window
        cs_mask = (cs_plus['time_trial'] >= cs_window[0]) & (cs_plus['time_trial'] < cs_window[1])
        cs_window_data = cs_plus[cs_mask].copy()
        if cs_window_data.empty:
            print(f"No data in CS window {cs_window}.")
            return

        # Calculate per‑trial maximum for each animal
        trial_max = cs_window_data.groupby(['animal', 'trial'])[dff_col].max().reset_index()
        trial_max.rename(columns={dff_col: 'max_signal'}, inplace=True)

        # Get original trial numbers, sort them, and map to sequential indices
        original_trials = sorted(trial_max['trial'].unique())[:max_trials]
        seq_map = {orig: i+1 for i, orig in enumerate(original_trials)}   # 1‑based sequential
        trial_max['seq_trial'] = trial_max['trial'].map(seq_map)

        # Remove any rows that fall beyond max_trials
        trial_max = trial_max[trial_max['seq_trial'].notna()]

        if trial_max.empty:
            print("No data after mapping to sequential trials.")
            return

        # Prepare data for group statistics
        group_stats = trial_max.groupby('seq_trial')['max_signal'].agg(['mean', 'sem', 'count']).reset_index()
        group_stats.rename(columns={'mean': 'mean_max', 'sem': 'sem_max'}, inplace=True)

        # Plot
        fig, ax = plt.subplots(figsize=figsize)

        # Individual animal trajectories if requested
        if show_individuals:
            # For each animal, plot its max across sequential trials
            for animal, animal_data in trial_max.groupby('animal'):
                animal_data = animal_data.sort_values('seq_trial')
                ax.plot(animal_data['seq_trial'], animal_data['max_signal'],
                        color=to_rgba('gray', 0.3), linewidth=1, marker='o', markersize=3,
                        label='_nolegend_', markeredgecolor='black', markeredgewidth=1)

        # Group mean with error bars
        ax.errorbar(group_stats['seq_trial'], group_stats['mean_max'],
                    yerr=group_stats['sem_max'],
                    marker='o', markersize=8, capsize=5, capthick=2,
                    color='blue', ecolor='darkblue', linewidth=2,
                    label=f'Mean ± SEM (n={group_stats["count"].iloc[0]} animals)', markeredgecolor='black', markeredgewidth=1)

        # Formatting
        if ylabel is None:
            ylabel = f'Max {dff_col} during CS ({cs_window[0]}-{cs_window[1]}s) (%)'
        ax.set_ylabel(ylabel, fontsize=12)

        ax.set_xlabel('Sequential CS+ Trial Number', fontsize=12)

        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')

        ax.set_xticks(group_stats['seq_trial'])
        ax.grid(False)
        ax.legend(loc='best')

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("\nMAXIMUM CS+ SIGNAL ACROSS TRIALS")
        print("=" * 50)
        print(f"CS window: {cs_window[0]}-{cs_window[1]} s")
        print(f"Number of animals: {trial_max['animal'].nunique()}")
        print("\nTrial-by-trial max (mean ± SEM):")
        for _, row in group_stats.iterrows():
            print(f"  Trial {int(row['seq_trial']):2d}: {row['mean_max']:.3f} ± {row['sem_max']:.3f}%")

        return trial_max, group_stats

    # Shared look for the across-trials line plots (CS and shock), so they match.
    TRIAL_PLOT_STYLE = dict(label_size=22, title_size=18, ytick_size=20, xtick_size=20, legend_size=13)

    def _style_trial_axes(self, ax, xlabel, ylabel, title, max_trials, font_scale=1.0):
        st = {k: v * font_scale for k, v in self.TRIAL_PLOT_STYLE.items()}
        ax.set_ylabel(ylabel, fontsize=st['label_size'])
        ax.set_xlabel(xlabel, fontsize=st['label_size'])
        if title:
            ax.set_title(title, fontsize=st['title_size'], fontweight='bold')
        ax.set_xticks(range(1, max_trials + 1))
        ax.tick_params(axis='y', labelsize=st['ytick_size'])
        ax.tick_params(axis='x', labelsize=st['xtick_size'])
        ax.grid(False)
        ax.legend(loc='upper right', fontsize=st['legend_size'])

    def _annotate_cs_significance(self, ax, p):
        """Draw a single significance star + short vertical line next to the
        CS+/CS- legend (top-right), indicating a significant overall CS effect."""
        if p is None:
            return
        star = '***' if p < 0.001 else ('**' if p < 0.01 else '*')
        leg = ax.get_legend()
        try:
            ax.figure.canvas.draw()
            bb = leg.get_window_extent().transformed(ax.transAxes.inverted())
            xline, y0, y1 = bb.x0 - 0.02, bb.y0, bb.y1
        except Exception:
            xline, y0, y1 = 0.80, 0.80, 0.93
        ax.plot([xline, xline], [y0, y1], transform=ax.transAxes,
                color='black', linewidth=1.5, clip_on=False)
        ax.text(xline - 0.015, (y0 + y1) / 2.0, star, transform=ax.transAxes,
                ha='right', va='center', fontsize=18, fontweight='bold')

    def shared_ylim(
        self,
        aligned_df: pd.DataFrame,
        specs: List[dict],
        dff_col: str = '465nm_dFF_baseline',
        exclude_animals: Optional[List[str]] = None,
        max_trials: int = 10,
        pad: float = 0.08,
        include_zero: bool = True
    ) -> Tuple[float, float]:
        """
        Compute one (ymin, ymax) that fits the mean +/- SEM of several across-trials
        plots, so they can be drawn on a common y-axis.

        Pass the result as ``ylim=`` to ``plot_mean_signal_over_trials`` and
        ``plot_shock_signal_over_trials`` (etc.) to make the panels comparable.

        Parameters
        ----------
        specs : one dict per panel you intend to plot, e.g.
            ``[{'window': (0, 20),  'cs_types': ['CS+', 'CS-']},
               {'window': (40, 42), 'cs_types': ['CS+'], 'agg': 'max'}]``
            Keys: ``'window'`` (required), ``'cs_types'`` (default ``['CS+','CS-']``),
            ``'agg'`` ('mean' default, or 'max').
        pad : fraction of the data range added above and below.
        include_zero : keep y=0 inside the range, so baseline is always visible.
        """
        if exclude_animals:
            ex = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(ex)]

        lows, highs = [], []
        for spec in specs:
            w = spec['window']
            cs_types = spec.get('cs_types', ['CS+', 'CS-'])
            agg = str(spec.get('agg', 'mean')).lower()

            df = aligned_df[(aligned_df['cs_type'].isin(cs_types)) & (aligned_df['trial'] != 0)]
            df = df[(df['time_trial'] >= w[0]) & (df['time_trial'] < w[1])]
            if df.empty:
                continue

            grouped = df.groupby(['animal', 'cs_type', 'trial'])[dff_col]
            per_trial = (grouped.max() if agg == 'max' else grouped.mean()).reset_index()

            for cs_type in cs_types:
                cs_data = per_trial[per_trial['cs_type'] == cs_type]
                if cs_data.empty:
                    continue
                keep = sorted(cs_data['trial'].unique())[:max_trials]
                cs_data = cs_data[cs_data['trial'].isin(keep)]
                g = cs_data.groupby('trial')[dff_col].agg(['mean', 'sem'])
                g['sem'] = g['sem'].fillna(0)
                lows.append((g['mean'] - g['sem']).min())
                highs.append((g['mean'] + g['sem']).max())

        if not lows:
            print("shared_ylim: no data matched any spec; returning None.")
            return None

        lo, hi = float(min(lows)), float(max(highs))
        if include_zero:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        span = hi - lo
        if span <= 0:
            span = abs(hi) or 1.0
        return (lo - pad * span, hi + pad * span)
    def plot_max_signal_over_trials(
        self,
        aligned_df: pd.DataFrame,
        dff_col: str = '465nm_dFF_baseline',
        cs_window: Tuple[float, float] = (0, 20),
        cs_types: List[str] = ['CS+', 'CS-'],
        max_trials: int = 10,
        exclude_animals: Optional[List[str]] = None,
        show_individuals: bool = False,
        figsize: Tuple[float, float] = (10, 6),
        ylabel: str = None,
        title: str = None,
        plot_title: str = None
    ):
        """
        Plot the maximum dFF signal during CS presentations across sequential trials,
        comparing CS+ and CS-.

        Parameters
        ----------
        aligned_df : pd.DataFrame
            Aligned trial data (output of align_trials_142s_with_baseline or process_and_plot).
        dff_col : str
            Column name for dFF signal (default '465nm_dFF_baseline').
        cs_window : tuple
            Time window defining the CS period (start, end) in seconds (default (0,20)).
        cs_types : list
            CS types to include, e.g., ['CS+'] or ['CS-'] or both (default ['CS+','CS-']).
        max_trials : int
            Maximum number of sequential CS+ trials to plot (default 10).
        exclude_animals : list, optional
            Animal IDs to exclude.
        show_individuals : bool
            If True, plot individual animal trajectories as faint lines.
        figsize : tuple
            Figure size (width, height).
        ylabel : str, optional
            Y‑axis label; auto‑generated if None.
        title : str, optional
            Figure title; auto‑generated if None.
        """

        # `plot_title` is an alias for `title`, matching process_and_plot's argument name
        if plot_title is not None:
            title = plot_title

        # Apply exclusions
        if exclude_animals:
            exclude_animals = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only specified CS types, discard baseline
        trial_df = aligned_df[(aligned_df['cs_type'].isin(cs_types)) & (aligned_df['trial'] != 0)].copy()
        if trial_df.empty:
            print("No trial data found for the specified CS types.")
            return

        # Filter data to CS window
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_window_data = trial_df[cs_mask].copy()
        if cs_window_data.empty:
            print(f"No data in CS window {cs_window}.")
            return

        # Calculate per‑trial maximum for each animal and CS type
        trial_max = cs_window_data.groupby(['animal', 'cs_type', 'trial'])[dff_col].max().reset_index()
        trial_max.rename(columns={dff_col: 'max_signal'}, inplace=True)

        # Create sequential trial numbers separately for each CS type
        colors = {'CS+': 'blue', 'CS-': 'gray'}
        markers = {'CS+': 'o', 'CS-': 's'}
        group_stats_list = []
        animal_data_dict = {}

        for cs_type in cs_types:
            cs_data = trial_max[trial_max['cs_type'] == cs_type].copy()
            if cs_data.empty:
                print(f"No data for {cs_type}.")
                continue

            # Get original trial numbers for this CS type, sorted, and limit to max_trials
            original_trials = sorted(cs_data['trial'].unique())[:max_trials]
            seq_map = {orig: i+1 for i, orig in enumerate(original_trials)}   # 1‑based sequential
            cs_data['seq_trial'] = cs_data['trial'].map(seq_map)
            cs_data = cs_data[cs_data['seq_trial'].notna()]

            if cs_data.empty:
                print(f"No {cs_type} trials after sequential mapping.")
                continue

            # Compute group statistics
            group_stats = cs_data.groupby('seq_trial')['max_signal'].agg(['mean', 'sem', 'count']).reset_index()
            group_stats.rename(columns={'mean': 'mean_max', 'sem': 'sem_max'}, inplace=True)
            group_stats['cs_type'] = cs_type
            group_stats_list.append(group_stats)

            # Store for individual traces
            animal_data_dict[cs_type] = cs_data

        if not group_stats_list:
            print("No data to plot.")
            return

        # Repeated-measures ANOVA (CS type x sequential trial), computed up front so
        # the per-trial stars can be gated on a significant CS main effect.
        all_trial_max = pd.concat(animal_data_dict.values(), ignore_index=True)
        anova_results = self._repeated_measures_anova(
            all_trial_max, dv='max_signal', within=['cs_type', 'seq_trial'],
            label=f'Max CS signal ({cs_window[0]}-{cs_window[1]}s)')
        cs_p = self._cs_effect_pvalue(anova_results)
        cs_sig = cs_p is not None and cs_p < 0.05

        # Plot
        fig, ax = plt.subplots(figsize=figsize)

        # Individual animal trajectories if requested
        if show_individuals:
            for cs_type, cs_data in animal_data_dict.items():
                for animal, animal_data in cs_data.groupby('animal'):
                    animal_data = animal_data.sort_values('seq_trial')
                    ax.plot(animal_data['seq_trial'], animal_data['max_signal'],
                            color=to_rgba(colors[cs_type], 0.2), linewidth=1, marker='o', markersize=3,
                            label='_nolegend_', markeredgecolor='black', markeredgewidth=1)

        # Group mean with error bars for each CS type
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            ax.errorbar(group_stats['seq_trial'], group_stats['mean_max'],
                        yerr=group_stats['sem_max'],
                        marker=markers[cs_type], markersize=8, capsize=5, capthick=2,
                        color=colors[cs_type], ecolor=colors[cs_type], linewidth=2,
                        label=f'{cs_type} (n={group_stats["count"].iloc[0]} animals)', markeredgecolor='black', markeredgewidth=1)

        # Formatting
        if ylabel is None:
            ylabel = f'Max {dff_col} during CS ({cs_window[0]}-{cs_window[1]}s) (%)'
        ax.set_ylabel(ylabel, fontsize=12)

        ax.set_xlabel('Sequential Trial Number', fontsize=12)

        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')

        ax.set_xticks(range(1, max_trials+1))
        ax.grid(False)
        ax.legend(loc='upper right')

        # Single significance marker (star + vertical line) beside the legend,
        # shown only when the ANOVA CS effect is significant
        if cs_sig:
            self._annotate_cs_significance(ax, cs_p)

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("\nMAXIMUM CS SIGNAL ACROSS TRIALS")
        print("=" * 50)
        print(f"CS window: {cs_window[0]}-{cs_window[1]} s")
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            n_animals = trial_max[trial_max['cs_type'] == cs_type]['animal'].nunique()
            print(f"\n{cs_type}: {n_animals} animals")
            print("Trial-by-trial max (mean ± SEM):")
            for _, row in group_stats.iterrows():
                print(f"  Trial {int(row['seq_trial']):2d}: {row['mean_max']:.3f} ± {row['sem_max']:.3f}%")

        # Return combined data for further use
        all_stats = pd.concat(group_stats_list, ignore_index=True)
        return all_trial_max, all_stats, anova_results

    def plot_mean_signal_over_trials(
        self,
        aligned_df: pd.DataFrame,
        dff_col: str = '465nm_dFF_baseline',
        cs_window: Tuple[float, float] = (0, 20),
        cs_types: List[str] = ['CS+', 'CS-'],
        max_trials: int = 10,
        exclude_animals: Optional[List[str]] = None,
        show_individuals: bool = False,
        figsize: Tuple[float, float] = (10, 6),
        ylabel: str = None,
        title: str = None,
        plot_title: str = None,
        ylim: Optional[Tuple[float, float]] = None,
        agg: str = 'mean',
        legend_labels: Optional[dict] = None,
        error_bars: str = 'sem',
        show_n: bool = False,
        font_scale: float = 1.3,
        marker_size: float = 12
    ):
        """
        Plot the mean dFF signal during CS presentations across sequential trials,
        comparing CS+ and CS-.

        Same options as ``plot_shock_signal_over_trials``, applied to the CS window.

        Parameters
        ----------
        agg : 'mean' (default), 'max', or 'auc' - how to summarize each trial
            within the CS window ('auc' = trapezoid integral of dFF, %*s).
        legend_labels : optional {cs_type: display name} for the legend and the
            printed summary. Defaults to the CS type names ('CS+', 'CS-').
        error_bars : 'sem' (default) = ordinary SEM across animals at each trial.
            'within' = within-subject SEM (Cousineau-Morey): each animal's overall
            mean is removed before computing the SEM, so the bars show only
            trial-to-trial variability (what the repeated-measures ANOVA tests).
            Group means are unchanged; the returned ``group_sem`` holds whichever
            was plotted.
        """
        agg = str(agg).lower()
        if agg not in ('mean', 'max', 'auc'):
            print(f"Unknown agg='{agg}'; use 'mean', 'max' or 'auc'.")
            return
        error_bars = str(error_bars).lower()
        if error_bars not in ('sem', 'within'):
            print(f"Unknown error_bars='{error_bars}'; use 'sem' or 'within'.")
            return

        # `plot_title` is an alias for `title`, matching process_and_plot's argument name
        if plot_title is not None:
            title = plot_title

        # Apply exclusions
        if exclude_animals:
            exclude_animals = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only specified CS types, discard baseline
        trial_df = aligned_df[(aligned_df['cs_type'].isin(cs_types)) & (aligned_df['trial'] != 0)].copy()
        if trial_df.empty:
            print("No trial data found for the specified CS types.")
            return

        # Filter data to CS window
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_window_data = trial_df[cs_mask].copy()
        if cs_window_data.empty:
            print(f"No data in CS window {cs_window}.")
            return

        # Summarize each animal x CS type x trial within the CS window
        # (column keeps the name 'mean_signal' whatever agg is, for compatibility)
        grouped = cs_window_data.groupby(['animal', 'cs_type', 'trial'])
        if agg == 'mean':
            trial_mean = grouped[dff_col].mean().reset_index()
        elif agg == 'max':
            trial_mean = grouped[dff_col].max().reset_index()
        else:  # auc - trapezoidal integral of dFF over the window (%*s)
            sorted_window = cs_window_data.sort_values('time_trial')
            auc_rows = []
            for (animal, cs_type, trial), g in sorted_window.groupby(['animal', 'cs_type', 'trial']):
                auc_rows.append({'animal': animal, 'cs_type': cs_type, 'trial': trial,
                                 dff_col: np.trapz(g[dff_col].values, g['time_trial'].values)})
            trial_mean = pd.DataFrame(auc_rows)
        trial_mean.rename(columns={dff_col: 'mean_signal'}, inplace=True)

        # Create sequential trial numbers separately for each CS type
        colors = {'CS+': 'blue', 'CS-': 'gray'}
        markers = {'CS+': 'o', 'CS-': 's'}
        labels = {'CS+': 'CS+', 'CS-': 'CS-'}
        if legend_labels:
            labels.update(legend_labels)
        group_stats_list = []
        animal_data_dict = {}

        for cs_type in cs_types:
            cs_data = trial_mean[trial_mean['cs_type'] == cs_type].copy()
            if cs_data.empty:
                print(f"No data for {cs_type}.")
                continue

            # Get original trial numbers for this CS type, sorted, and limit to max_trials
            original_trials = sorted(cs_data['trial'].unique())[:max_trials]
            seq_map = {orig: i+1 for i, orig in enumerate(original_trials)}   # 1-based sequential
            cs_data['seq_trial'] = cs_data['trial'].map(seq_map)
            cs_data = cs_data[cs_data['seq_trial'].notna()]

            if cs_data.empty:
                print(f"No {cs_type} trials after sequential mapping.")
                continue

            # Compute group statistics (mean +/- SEM across animals)
            group_stats = cs_data.groupby('seq_trial')['mean_signal'].agg(['mean', 'sem', 'count']).reset_index()
            group_stats.rename(columns={'mean': 'group_mean', 'sem': 'group_sem'}, inplace=True)
            group_stats['cs_type'] = cs_type
            group_stats_list.append(group_stats)

            # Store for individual traces
            animal_data_dict[cs_type] = cs_data

        if not group_stats_list:
            print("No data to plot.")
            return

        # Repeated-measures ANOVA (CS type x sequential trial), computed up front so
        # the per-trial stars can be gated on a significant CS main effect.
        all_trial_mean = pd.concat(animal_data_dict.values(), ignore_index=True)

        # Within-subject SEM (Cousineau 2005 normalization + Morey 2008 correction):
        # subtract each animal's mean across all plotted conditions, add back the
        # grand mean, take the SEM across animals, then scale by sqrt(J / (J - 1)).
        if error_bars == 'within':
            animal_mean = all_trial_mean.groupby('animal')['mean_signal'].transform('mean')
            normed = all_trial_mean.assign(
                signal_norm=all_trial_mean['mean_signal'] - animal_mean
                + all_trial_mean['mean_signal'].mean())
            n_conditions = normed.groupby(['cs_type', 'seq_trial']).ngroups
            morey = np.sqrt(n_conditions / (n_conditions - 1)) if n_conditions > 1 else 1.0
            for group_stats in group_stats_list:
                cs_type = group_stats['cs_type'].iloc[0]
                within_sem = normed[normed['cs_type'] == cs_type].groupby('seq_trial')['signal_norm'].sem() * morey
                group_stats['group_sem'] = group_stats['seq_trial'].map(within_sem)

        anova_results = self._repeated_measures_anova(
            all_trial_mean, dv='mean_signal', within=['cs_type', 'seq_trial'],
            label=f'{agg.capitalize()} CS signal ({cs_window[0]}-{cs_window[1]}s)')
        cs_p = self._cs_effect_pvalue(anova_results)
        cs_sig = cs_p is not None and cs_p < 0.05

        # Plot
        fig, ax = plt.subplots(figsize=figsize)

        # Individual animal trajectories if requested
        if show_individuals:
            for cs_type, cs_data in animal_data_dict.items():
                for animal, animal_data in cs_data.groupby('animal'):
                    animal_data = animal_data.sort_values('seq_trial')
                    ax.plot(animal_data['seq_trial'], animal_data['mean_signal'],
                            color=to_rgba(colors[cs_type], 0.2), linewidth=1, marker='o',
                            markersize=marker_size / 2, label='_nolegend_', markeredgecolor='black', markeredgewidth=1)

        # Group mean with error bars for each CS type
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            ax.errorbar(group_stats['seq_trial'], group_stats['group_mean'],
                        yerr=group_stats['group_sem'],
                        marker=markers[cs_type], markersize=marker_size, capsize=5, capthick=2,
                        color=colors[cs_type], ecolor=colors[cs_type], linewidth=2,
                        label=f'{labels.get(cs_type, cs_type)}'
                              + (f' (n={group_stats["count"].iloc[0]} animals)' if show_n else ''), markeredgecolor='black', markeredgewidth=1)

        # Formatting
        if ylabel is None:
            unit = '%*s' if agg == 'auc' else '%'
            ylabel = (f'{agg.capitalize()} {dff_col} during CS '
                      f'({cs_window[0]}-{cs_window[1]}s) ({unit})')
        self._style_trial_axes(ax, 'Trial Number', ylabel, title, max_trials,
                               font_scale=font_scale)

        # Set y-axis range if requested (before annotation so the legend/star settle)
        if ylim is not None:
            ax.set_ylim(*ylim)

        # Single significance marker (star + vertical line) beside the legend,
        # shown only when the ANOVA CS effect is significant
        if cs_sig:
            self._annotate_cs_significance(ax, cs_p)

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print(f"\n{agg.upper()} CS SIGNAL ACROSS TRIALS")
        print("=" * 50)
        print(f"CS window: {cs_window[0]}-{cs_window[1]} s")
        sem_label = 'within-subject SEM' if error_bars == 'within' else 'SEM'
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            n_animals = trial_mean[trial_mean['cs_type'] == cs_type]['animal'].nunique()
            print(f"\n{labels.get(cs_type, cs_type)}: {n_animals} animals")
            print(f"Trial-by-trial {agg} (mean +/- {sem_label}):")
            for _, row in group_stats.iterrows():
                print(f"  Trial {int(row['seq_trial']):2d}: {row['group_mean']:.3f} +/- {row['group_sem']:.3f}%")

        # Return combined data for further use
        all_stats = pd.concat(group_stats_list, ignore_index=True)
        return all_trial_mean, all_stats, anova_results

    def plot_shock_signal_over_trials(
        self,
        aligned_df: pd.DataFrame,
        dff_col: str = '465nm_dFF_baseline',
        shock_window: Tuple[float, float] = (40, 42),
        cs_types: List[str] = ['CS+'],
        max_trials: int = 10,
        agg: str = 'mean',
        exclude_animals: Optional[List[str]] = None,
        show_individuals: bool = False,
        figsize: Tuple[float, float] = (10, 6),
        ylabel: str = None,
        title: str = None,
        plot_title: str = None,
        ylim: Optional[Tuple[float, float]] = None,
        legend_labels: Optional[dict] = None,
        error_bars: str = 'sem',
        show_n: bool = False,
        font_scale: float = 1.3,
        marker_size: float = 12
    ):
        """
        Plot the dFF signal during the shock period across sequential trials.

        show_n : if False, omit the "(n=XX animals)" text from the legend.

        Because the shock is delivered only on CS+ trials, ``cs_types`` defaults to
        ``['CS+']``. Pass ``cs_types=['CS+', 'CS-']`` to overlay CS- as a matched
        unshocked control window; the CS-effect ANOVA and significance star are
        computed only when more than one CS type is plotted.

        Identical in structure to ``plot_mean_signal_over_trials`` except the
        analysis window is the shock period (default 40-42 s) rather than the CS,
        and ``agg`` selects how each trial is summarized within that window.

        Parameters
        ----------
        cs_types : which trial types to plot. Default ``['CS+']`` (shocked trials
            only). Add ``'CS-'`` to include the matched control window.
        legend_labels : optional {cs_type: display name} used in the legend and the
            printed summary. Defaults to ``{'CS+': 'Shock', 'CS-': 'CS- (no shock)'}``
            so the legend names the stimulus rather than the trial type.
        title / plot_title : figure title. ``plot_title`` is an alias matching the
            argument name used by ``process_and_plot``; if both are given,
            ``plot_title`` takes precedence.
        shock_window : (start, end) seconds relative to CS onset. On CS+ trials
            this is the shock; on CS- trials it is the matched control window.
        agg : 'mean' (default), 'max', or 'auc' - how to summarize each trial
            within the shock window. 'max' is often preferable for the short,
            transient shock response; 'auc' integrates dFF over the window
            (trapezoid, %*s).
        error_bars : 'sem' (default) = ordinary SEM across animals at each trial.
            'within' = within-subject SEM (Cousineau-Morey): each animal's overall
            mean is removed before computing the SEM, so the bars show only
            trial-to-trial variability (what the repeated-measures ANOVA tests),
            not differences in overall response size between animals. Group means
            are unchanged; the returned ``group_sem`` holds whichever was plotted.
        """
        agg = str(agg).lower()
        if agg not in ('mean', 'max', 'auc'):
            print(f"Unknown agg='{agg}'; use 'mean', 'max' or 'auc'.")
            return
        error_bars = str(error_bars).lower()
        if error_bars not in ('sem', 'within'):
            print(f"Unknown error_bars='{error_bars}'; use 'sem' or 'within'.")
            return

        # `plot_title` is an alias for `title`, matching process_and_plot's argument name
        if plot_title is not None:
            title = plot_title

        # Apply exclusions
        if exclude_animals:
            exclude_animals = [str(a).lower() for a in exclude_animals]
            aligned_df = aligned_df[~aligned_df['animal'].str.lower().isin(exclude_animals)]

        # Keep only specified CS types, discard baseline
        trial_df = aligned_df[(aligned_df['cs_type'].isin(cs_types)) & (aligned_df['trial'] != 0)].copy()
        if trial_df.empty:
            print("No trial data found for the specified CS types.")
            return

        # Filter data to the shock window
        shock_mask = (trial_df['time_trial'] >= shock_window[0]) & (trial_df['time_trial'] < shock_window[1])
        shock_window_data = trial_df[shock_mask].copy()
        if shock_window_data.empty:
            print(f"No data in shock window {shock_window}.")
            return

        # Summarize each animal x CS type x trial within the shock window
        grouped = shock_window_data.groupby(['animal', 'cs_type', 'trial'])
        if agg == 'mean':
            trial_shock = grouped[dff_col].mean().reset_index()
        elif agg == 'max':
            trial_shock = grouped[dff_col].max().reset_index()
        else:  # auc - trapezoidal integral of dFF over the window (%*s)
            sorted_window = shock_window_data.sort_values('time_trial')
            auc_rows = []
            for (animal, cs_type, trial), g in sorted_window.groupby(['animal', 'cs_type', 'trial']):
                auc_rows.append({'animal': animal, 'cs_type': cs_type, 'trial': trial,
                                 dff_col: np.trapz(g[dff_col].values, g['time_trial'].values)})
            trial_shock = pd.DataFrame(auc_rows)
        trial_shock.rename(columns={dff_col: 'shock_signal'}, inplace=True)

        # Create sequential trial numbers separately for each CS type
        colors = {'CS+': 'blue', 'CS-': 'gray'}
        markers = {'CS+': 'o', 'CS-': 's'}
        # Legend/summary names: on CS+ trials this window IS the shock, so name it that.
        labels = {'CS+': 'Shock', 'CS-': 'CS- (no shock)'}
        if legend_labels:
            labels.update(legend_labels)
        group_stats_list = []
        animal_data_dict = {}

        for cs_type in cs_types:
            cs_data = trial_shock[trial_shock['cs_type'] == cs_type].copy()
            if cs_data.empty:
                print(f"No data for {cs_type}.")
                continue

            # Get original trial numbers for this CS type, sorted, and limit to max_trials
            original_trials = sorted(cs_data['trial'].unique())[:max_trials]
            seq_map = {orig: i+1 for i, orig in enumerate(original_trials)}   # 1-based sequential
            cs_data['seq_trial'] = cs_data['trial'].map(seq_map)
            cs_data = cs_data[cs_data['seq_trial'].notna()]

            if cs_data.empty:
                print(f"No {cs_type} trials after sequential mapping.")
                continue

            # Compute group statistics (mean +/- SEM across animals)
            group_stats = cs_data.groupby('seq_trial')['shock_signal'].agg(['mean', 'sem', 'count']).reset_index()
            group_stats.rename(columns={'mean': 'group_mean', 'sem': 'group_sem'}, inplace=True)
            group_stats['cs_type'] = cs_type
            group_stats_list.append(group_stats)

            # Store for individual traces
            animal_data_dict[cs_type] = cs_data

        if not group_stats_list:
            print("No data to plot.")
            return

        # Repeated-measures ANOVA (CS type x sequential trial), computed up front so
        # the significance star can be gated on a significant CS main effect.
        all_trial_shock = pd.concat(animal_data_dict.values(), ignore_index=True)

        # Within-subject SEM (Cousineau 2005 normalization + Morey 2008 correction):
        # subtract each animal's mean across all plotted conditions, add back the
        # grand mean, take the SEM across animals, then scale by sqrt(J / (J - 1)).
        if error_bars == 'within':
            animal_mean = all_trial_shock.groupby('animal')['shock_signal'].transform('mean')
            normed = all_trial_shock.assign(
                shock_norm=all_trial_shock['shock_signal'] - animal_mean
                + all_trial_shock['shock_signal'].mean())
            n_conditions = normed.groupby(['cs_type', 'seq_trial']).ngroups
            morey = np.sqrt(n_conditions / (n_conditions - 1)) if n_conditions > 1 else 1.0
            for group_stats in group_stats_list:
                cs_type = group_stats['cs_type'].iloc[0]
                within_sem = normed[normed['cs_type'] == cs_type].groupby('seq_trial')['shock_norm'].sem() * morey
                group_stats['group_sem'] = group_stats['seq_trial'].map(within_sem)

        anova_results = self._repeated_measures_anova(
            all_trial_shock, dv='shock_signal', within=['cs_type', 'seq_trial'],
            label=f'{agg.upper()} shock signal ({shock_window[0]}-{shock_window[1]}s)')
        cs_p = self._cs_effect_pvalue(anova_results)
        cs_sig = cs_p is not None and cs_p < 0.05

        # Plot
        fig, ax = plt.subplots(figsize=figsize)

        # Individual animal trajectories if requested
        if show_individuals:
            for cs_type, cs_data in animal_data_dict.items():
                for animal, animal_data in cs_data.groupby('animal'):
                    animal_data = animal_data.sort_values('seq_trial')
                    ax.plot(animal_data['seq_trial'], animal_data['shock_signal'],
                            color=to_rgba(colors[cs_type], 0.2), linewidth=1, marker='o',
                            markersize=marker_size / 2, label='_nolegend_', markeredgecolor='black', markeredgewidth=1)

        # Group mean with error bars for each CS type
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            ax.errorbar(group_stats['seq_trial'], group_stats['group_mean'],
                        yerr=group_stats['group_sem'],
                        marker=markers[cs_type], markersize=marker_size, capsize=5, capthick=2,
                        color=colors[cs_type], ecolor=colors[cs_type], linewidth=2,
                        label=f'{labels.get(cs_type, cs_type)}'
                              + (f' (n={group_stats["count"].iloc[0]} animals)' if show_n else ''), markeredgecolor='black', markeredgewidth=1)

        # Formatting
        if ylabel is None:
            unit = '%*s' if agg == 'auc' else '%'
            ylabel = (f'{agg.capitalize()} {dff_col} during shock '
                      f'({shock_window[0]}-{shock_window[1]}s) ({unit})')
        self._style_trial_axes(ax, 'Trial Number', ylabel, title, max_trials,
                               font_scale=font_scale)

        # Set y-axis range if requested (before annotation so the legend/star settle)
        if ylim is not None:
            ax.set_ylim(*ylim)

        # Single significance marker (star + vertical line) beside the legend,
        # shown only when the ANOVA CS effect is significant
        if cs_sig:
            self._annotate_cs_significance(ax, cs_p)

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print(f"\n{agg.upper()} SHOCK-PERIOD SIGNAL ACROSS TRIALS")
        print("=" * 50)
        print(f"Shock window: {shock_window[0]}-{shock_window[1]} s")
        if 'CS-' in animal_data_dict:
            print("Note: CS- has no shock; the same time window is used as a matched control period.")
        sem_label = 'within-subject SEM' if error_bars == 'within' else 'SEM'
        for group_stats in group_stats_list:
            cs_type = group_stats['cs_type'].iloc[0]
            n_animals = trial_shock[trial_shock['cs_type'] == cs_type]['animal'].nunique()
            print(f"\n{labels.get(cs_type, cs_type)}: {n_animals} animals")
            print(f"Trial-by-trial {agg} (mean +/- {sem_label}):")
            for _, row in group_stats.iterrows():
                print(f"  Trial {int(row['seq_trial']):2d}: {row['group_mean']:.3f} +/- {row['group_sem']:.3f}")

        # Return combined data for further use
        all_stats = pd.concat(group_stats_list, ignore_index=True)
        return all_trial_shock, all_stats, anova_results

    def plot_trial_evolution_summary(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                analysis_window: Tuple[float, float] = (0, 20),
                                figsize: Tuple[float, float] = (12, 8)):
        """
        Plot summary of how responses evolve across trials.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - analysis_window: Time window to analyze for summary
        - figsize: Figure size
        """
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found")
            return None
    
        # Calculate mean response in analysis window for each trial
        summary_data = []
    
        for (trial_num, cs_type), trial_data in trial_df.groupby(['trial', 'cs_type']):
            window_data = trial_data[trial_data['time_trial'].between(analysis_window[0], 
                                                                    analysis_window[1])]
        
            if not window_data.empty:
                # Calculate mean response per animal, then average across animals
                animal_means = window_data.groupby('animal')[dff_col].mean()
            
                summary_data.append({
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'mean_response': animal_means.mean(),
                    'sem_response': animal_means.sem(),
                    'n_animals': len(animal_means)
                })
    
        if not summary_data:
            print("No summary data calculated")
            return None
    
        summary_df = pd.DataFrame(summary_data)
    
        # Create plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        # Plot 1: Response evolution
        for cs_type in ['CS+', 'CS-']:
            cs_data = summary_df[summary_df['cs_type'] == cs_type]
            if not cs_data.empty:
                ax1.errorbar(cs_data['trial'], cs_data['mean_response'],
                            yerr=cs_data['sem_response'], marker='o', linestyle='-',
                            color=colors[cs_type], label=cs_type, capsize=4, markeredgecolor='black', markeredgewidth=1)
    
        ax1.set_xlabel('Trial Number')
        ax1.set_ylabel(f'Mean ΔF/F ({analysis_window[0]}-{analysis_window[1]}s) (%)')
        ax1.set_title('Trial-by-Trial Response Evolution', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(False)
    
        # Plot 2: Response difference (CS+ - CS-)
        trial_range = summary_df['trial'].unique()
        differences = []
        diff_sems = []
    
        for trial_num in trial_range:
            cs_plus_data = summary_df[(summary_df['trial'] == trial_num) & 
                                    (summary_df['cs_type'] == 'CS+')]
            cs_minus_data = summary_df[(summary_df['trial'] == trial_num) & 
                                    (summary_df['cs_type'] == 'CS-')]
        
            if not cs_plus_data.empty and not cs_minus_data.empty:
                diff = cs_plus_data['mean_response'].values[0] - cs_minus_data['mean_response'].values[0]
                # Simple SEM propagation
                diff_sem = np.sqrt(cs_plus_data['sem_response'].values[0]**2 + 
                                cs_minus_data['sem_response'].values[0]**2)
                differences.append(diff)
                diff_sems.append(diff_sem)
            else:
                differences.append(np.nan)
                diff_sems.append(np.nan)
    
        ax2.errorbar(trial_range, differences, yerr=diff_sems, 
                    marker='s', linestyle='-', color='purple', capsize=4, markeredgecolor='black', markeredgewidth=1)
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Trial Number')
        ax2.set_ylabel('CS+ - CS- ΔF/F (%)')
        ax2.set_title('Differential Response (CS+ minus CS-)', fontsize=14, fontweight='bold')
        ax2.grid(False)
    
        plt.tight_layout()
        plt.show()
    
        return summary_df
    

    def plot_tone_response_comparison(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                tone_window: Tuple[float, float] = (0, 20),
                                figsize: Tuple[float, float] = (15, 6)):
        """
        Plot comparison of tone responses between CS+ and CS- with statistical results.
        """
        # Get statistical results
        stats_results = self.analyze_tone_response_stats(aligned_df, dff_col, tone_window)
    
        if stats_results is None:
            print("No statistical results to plot")
            return None
    
        # Extract tone period data for plotting
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
        tone_mask = (trial_df['time_trial'] >= tone_window[0]) & (trial_df['time_trial'] < tone_window[1])
        tone_data = trial_df[tone_mask].copy()
    
        # Calculate trial statistics
        trial_stats = []
        for (animal, trial_num, cs_type), trial_tone_data in tone_data.groupby(['animal', 'trial', 'cs_type']):
            if len(trial_tone_data) > 0:
                trial_stats.append({
                    'animal': animal,
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'tone_mean': trial_tone_data[dff_col].mean(),
                    'tone_max': trial_tone_data[dff_col].max()
                })
    
        stats_df = pd.DataFrame(trial_stats)
    
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        # Plot 1: Mean tone response
        data_to_plot_mean = []
        labels_mean = []
        for cs_type in ['CS+', 'CS-']:
            data = stats_df[stats_df['cs_type'] == cs_type]['tone_mean'].values
            if len(data) > 0:
                data_to_plot_mean.append(data)
                labels_mean.append(cs_type)
    
        if data_to_plot_mean:
            bp1 = ax1.boxplot(data_to_plot_mean, labels=labels_mean, patch_artist=True, widths=0.6)
            # Color the boxes
            for patch, label in zip(bp1['boxes'], labels_mean):
                patch.set_facecolor(colors[label])
                patch.set_alpha(0.6)
        
            # Add individual points with jitter
            for i, data in enumerate(data_to_plot_mean):
                x_pos = np.random.normal(i + 1, 0.04, size=len(data))
                ax1.scatter(x_pos, data, alpha=0.6, color=colors[labels_mean[i]], 
                           s=40, edgecolors='black', linewidth=0.8)
    
        ax1.set_ylabel('Mean ΔF/F during Tone (%)')
        ax1.set_title('Average Tone Response')
        ax1.grid(False)
    
        # Plot 2: Max tone response
        data_to_plot_max = []
        labels_max = []
        for cs_type in ['CS+', 'CS-']:
            data = stats_df[stats_df['cs_type'] == cs_type]['tone_max'].values
            if len(data) > 0:
                data_to_plot_max.append(data)
                labels_max.append(cs_type)
    
        if data_to_plot_max:
            bp2 = ax2.boxplot(data_to_plot_max, labels=labels_max, patch_artist=True, widths=0.6)
            # Color the boxes
            for patch, label in zip(bp2['boxes'], labels_max):
                patch.set_facecolor(colors[label])
                patch.set_alpha(0.6)
        
            # Add individual points with jitter
            for i, data in enumerate(data_to_plot_max):
                x_pos = np.random.normal(i + 1, 0.04, size=len(data))
                ax2.scatter(x_pos, data, alpha=0.6, color=colors[labels_max[i]], 
                           s=40, edgecolors='black', linewidth=0.8)
    
        ax2.set_ylabel('Max ΔF/F during Tone (%)')
        ax2.set_title('Maximum Tone Response')
        ax2.grid(False)
    
        # Add statistical annotations if we have results
        mean_results = stats_results.get('mean_tone_response', {})
        max_results = stats_results.get('max_tone_response', {})
    
        if mean_results and max_results:
            # Determine significance stars
            def get_stars(p_value):
                if p_value < 0.001:
                    return '***'
                elif p_value < 0.01:
                    return '**'
                elif p_value < 0.05:
                    return '*'
                else:
                    return 'ns'
        
            # Add significance bars for mean response
            if data_to_plot_mean:
                y_max_mean = max([max(data) for data in data_to_plot_mean])
                ax1.plot([1, 2], [y_max_mean * 1.1, y_max_mean * 1.1], 'k-', lw=1)
                ax1.text(1.5, y_max_mean * 1.15, get_stars(mean_results.get('p_value', 1)), 
                        ha='center', va='bottom', fontweight='bold')
        
            # Add significance bars for max response
            if data_to_plot_max:
                y_max_max = max([max(data) for data in data_to_plot_max])
                ax2.plot([1, 2], [y_max_max * 1.1, y_max_max * 1.1], 'k-', lw=1)
                ax2.text(1.5, y_max_max * 1.15, get_stars(max_results.get('p_value', 1)), 
                        ha='center', va='bottom', fontweight='bold')
    
        plt.tight_layout()
        plt.show()
    
        # Print statistical summary
        self._print_tone_response_summary(stats_results)
    
        return stats_results


class ExtinctionPlottingMixin:
    # _plot_cs_comparison_bar, _plot_phase_comparison_summary and
    # _plot_early_vs_late_comparison are NOT redefined here: the Extinction and
    # Habituation analyzers inherit the training (PhotometryPlottingMixin) versions,
    # so the bar graphs look identical across training / extinction / habituation.
    def _gsmooth(self, arr, sigma):
        """Gaussian-smooth a trace for display only.

        Skipped (no extra smoothing) when a low-pass filter is active on this
        analyzer, to avoid double-smoothing; otherwise equivalent to
        ``gaussian_filter1d(arr, sigma=sigma)``.
        """
        if getattr(self, '_lowpass_cutoff', None) or not sigma:
            return np.asarray(arr, dtype=float)
        return gaussian_filter1d(arr, sigma=sigma)

    def plot_first_cs_comparison(self, aligned_df: pd.DataFrame,
                               dff_col: str = '465nm_dFF_baseline',
                               sigma: float = 2,
                               time_window: tuple = (-20, 80),
                               exclude_animals: Optional[List[str]] = None,
                               save_path: Optional[str] = None):
        """
        Plot the first CS+ and first CS- trials together for comparison.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - sigma: Smoothing parameter for Gaussian filter
        - time_window: Time window to plot (seconds from tone onset)
        - exclude_animals: Optional list of animals to exclude
        - save_path: Optional path to save the figure
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            print("❌ No trial data found")
            return None
        
        # Find first CS+ and CS- trial numbers for each animal
        first_trials = {}
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            # Find first CS+ trial
            cs_plus_trials = animal_data[animal_data['cs_type'] == 'CS+']
            if not cs_plus_trials.empty:
                first_cs_plus = cs_plus_trials['trial'].min()
                first_trials.setdefault('CS+', []).append(first_cs_plus)
            
            # Find first CS- trial
            cs_minus_trials = animal_data[animal_data['cs_type'] == 'CS-']
            if not cs_minus_trials.empty:
                first_cs_minus = cs_minus_trials['trial'].min()
                first_trials.setdefault('CS-', []).append(first_cs_minus)
        
        print(f"📊 First trial analysis:")
        print(f"   First CS+ trials: {sorted(set(first_trials.get('CS+', [])))}")
        print(f"   First CS- trials: {sorted(set(first_trials.get('CS-', [])))}")
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        colors = {'CS+': '#1f77b4', 'CS-': '#ff7f0e'}  # Blue for CS+, Orange for CS-
        time_points = np.linspace(time_window[0], time_window[1], 600)
        
        # Plot 1: Individual animal traces
        ax1.set_title('First CS+ vs First CS- - Individual Animal Traces', fontsize=14, fontweight='bold')
        
        all_first_cs_plus = []
        all_first_cs_minus = []
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            # Get first CS+ trial
            first_cs_plus = first_trials.get('CS+', [])
            if first_cs_plus:
                cs_plus_trial = animal_data[(animal_data['cs_type'] == 'CS+') & 
                                          (animal_data['trial'] == min(first_cs_plus))]
                if not cs_plus_trial.empty:
                    interp = np.interp(time_points, cs_plus_trial['time_trial'], 
                                     cs_plus_trial[dff_col], left=np.nan, right=np.nan)
                    if not np.isnan(interp).all():
                        smoothed = self._gsmooth(interp, sigma=sigma)
                        ax1.plot(time_points, smoothed, color=colors['CS+'], alpha=0.4, linewidth=1)
                        all_first_cs_plus.append(smoothed)
            
            # Get first CS- trial
            first_cs_minus = first_trials.get('CS-', [])
            if first_cs_minus:
                cs_minus_trial = animal_data[(animal_data['cs_type'] == 'CS-') & 
                                           (animal_data['trial'] == min(first_cs_minus))]
                if not cs_minus_trial.empty:
                    interp = np.interp(time_points, cs_minus_trial['time_trial'], 
                                     cs_minus_trial[dff_col], left=np.nan, right=np.nan)
                    if not np.isnan(interp).all():
                        smoothed = self._gsmooth(interp, sigma=sigma)
                        ax1.plot(time_points, smoothed, color=colors['CS-'], alpha=0.4, linewidth=1)
                        all_first_cs_minus.append(smoothed)
        
        # Plot 2: Mean traces with SEM
        ax2.set_title('First CS+ vs First CS- - Group Average', fontsize=14, fontweight='bold')
        
        if all_first_cs_plus:
            cs_plus_mean = np.nanmean(all_first_cs_plus, axis=0)
            cs_plus_sem = np.nanstd(all_first_cs_plus, axis=0) / np.sqrt(len(all_first_cs_plus))
            ax2.plot(time_points, cs_plus_mean, color=colors['CS+'], linewidth=3, 
                    label=f'First CS+ (n={len(all_first_cs_plus)})')
            ax2.fill_between(time_points, cs_plus_mean - cs_plus_sem, cs_plus_mean + cs_plus_sem,
                           color=colors['CS+'], alpha=0.2)
        
        if all_first_cs_minus:
            cs_minus_mean = np.nanmean(all_first_cs_minus, axis=0)
            cs_minus_sem = np.nanstd(all_first_cs_minus, axis=0) / np.sqrt(len(all_first_cs_minus))
            ax2.plot(time_points, cs_minus_mean, color=colors['CS-'], linewidth=3, 
                    label=f'First CS- (n={len(all_first_cs_minus)})')
            ax2.fill_between(time_points, cs_minus_mean - cs_minus_sem, cs_minus_mean + cs_minus_sem,
                           color=colors['CS-'], alpha=0.2)
        
        # Add phase markers and formatting to both subplots
        for ax in [ax1, ax2]:
            # Add phase markers
            ax.axvspan(-20, 0, color='white', alpha=0.1, label='Baseline')
            ax.axvspan(0, 20, color='gray', alpha=0.1, label='Tone')
            ax.axvspan(20, 80, color='white', alpha=0.2, label='ITI')
            
            # Add vertical lines
            ax.axvline(0, color='black', linestyle='--', alpha=0.7, linewidth=1)
            ax.axvline(20, color='black', linestyle='--', alpha=0.7, linewidth=1)
            
            # Set limits and labels
            ax.set_xlim(time_window)
            ax.set_xlabel('Time from Tone Onset (s)', fontsize=12)
            ax.set_ylabel(_dff_tag(dff_col), fontsize=12)
            ax.legend(loc='upper right')
            ax.grid(False)
        
        
        plt.tight_layout()
        
        # Print summary statistics
        self._print_first_cs_statistics(all_first_cs_plus, all_first_cs_minus, time_points)
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 First CS comparison saved to: {save_path}")
        
        plt.show()
        
        return fig

    def plot_first_cs_individual_animals(self, aligned_df: pd.DataFrame,
                                       dff_col: str = '465nm_dFF_baseline',
                                       sigma: float = 1,
                                       time_window: tuple = (-20, 80),
                                       exclude_animals: Optional[List[str]] = None,
                                       save_path: Optional[str] = None):
        """
        Plot first CS+ and CS- trials for each individual animal in a grid layout.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - sigma: Smoothing parameter for Gaussian filter
        - time_window: Time window to plot (seconds from tone onset)
        - exclude_animals: Optional list of animals to exclude
        - save_path: Optional path to save the figure
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            print("❌ No trial data found")
            return None
        
        animals = sorted(trial_data['animal'].unique())
        
        if not animals:
            print("❌ No animals found after exclusions")
            return None
        
        # Calculate grid layout
        n_animals = len(animals)
        n_cols = min(4, n_animals)
        n_rows = (n_animals + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
        
        # Handle single subplot case
        if n_animals == 1:
            axes = np.array([axes])
        if axes.ndim == 1:
            axes = axes.reshape(1, -1)
        
        colors = {'CS+': '#1f77b4', 'CS-': '#ff7f0e'}
        time_points = np.linspace(time_window[0], time_window[1], 600)
        
        for idx, animal in enumerate(animals):
            if idx >= n_rows * n_cols:
                break
                
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            animal_data = trial_data[trial_data['animal'] == animal]
            
            # Find first CS+ and CS- trials
            cs_plus_trials = animal_data[animal_data['cs_type'] == 'CS+']
            cs_minus_trials = animal_data[animal_data['cs_type'] == 'CS-']
            
            first_cs_plus = cs_plus_trials['trial'].min() if not cs_plus_trials.empty else None
            first_cs_minus = cs_minus_trials['trial'].min() if not cs_minus_trials.empty else None
            
            # Plot first CS+
            if first_cs_plus is not None:
                cs_plus_trial = animal_data[(animal_data['cs_type'] == 'CS+') & 
                                          (animal_data['trial'] == first_cs_plus)]
                if not cs_plus_trial.empty:
                    interp = np.interp(time_points, cs_plus_trial['time_trial'], 
                                     cs_plus_trial[dff_col], left=np.nan, right=np.nan)
                    if not np.isnan(interp).all():
                        smoothed = self._gsmooth(interp, sigma=sigma)
                        ax.plot(time_points, smoothed, color=colors['CS+'], linewidth=2, 
                               label=f'CS+ (T{first_cs_plus})')
            
            # Plot first CS-
            if first_cs_minus is not None:
                cs_minus_trial = animal_data[(animal_data['cs_type'] == 'CS-') & 
                                           (animal_data['trial'] == first_cs_minus)]
                if not cs_minus_trial.empty:
                    interp = np.interp(time_points, cs_minus_trial['time_trial'], 
                                     cs_minus_trial[dff_col], left=np.nan, right=np.nan)
                    if not np.isnan(interp).all():
                        smoothed = self._gsmooth(interp, sigma=sigma)
                        ax.plot(time_points, smoothed, color=colors['CS-'], linewidth=2, 
                               label=f'CS- (T{first_cs_minus})')
            
            # Add phase markers
            ax.axvspan(-20, 0, color='white', alpha=0.1)
            ax.axvspan(0, 20, color='gray', alpha=0.1)
            ax.axvspan(20, 80, color='white', alpha=0.2)
            ax.axvline(0, color='black', linestyle='--', alpha=0.5)
            ax.axvline(20, color='black', linestyle='--', alpha=0.5)
            
            ax.set_xlim(time_window)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(_dff_tag(dff_col))
            ax.set_title(f'Animal {animal}', fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(False)
        
        # Hide empty subplots
        for idx in range(len(animals), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].set_visible(False)
        
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Individual animal first CS plot saved to: {save_path}")
        
        plt.show()
        
        return fig

    def plot_extinction_structure(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                sigma: float = 2,
                                include_baseline: bool = True,
                                exclude_animals: Optional[List[str]] = None):
        """
        Plot extinction trial structure with CS+ (blue) and CS- (gray) signals.
        Trial structure: 20s baseline + 20s tone + 60s ITI = 100s total
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        plt.figure(figsize=(16, 8))
        
        # Separate baseline and trials
        baseline_data = aligned_df[aligned_df['trial'] == 0]
        trial_data = aligned_df[aligned_df['trial'] != 0]
        
        # Create time grid for extinction trials (-20 to 80s)
        time_points = np.linspace(-20, 80, 600)
        
        # Colors for CS+ and CS-
        colors = {'CS+': 'blue', 'CS-': 'gray'}
        
        # Debug: Check what CS types we have in the data
        cs_types_in_data = trial_data['cs_type'].unique()
        cs_plus_trials = trial_data[trial_data['cs_type'] == 'CS+']
        cs_minus_trials = trial_data[trial_data['cs_type'] == 'CS-']
        
        print(f"🔍 CS types found in data: {cs_types_in_data}")
        print(f"🔍 CS+ trials: {cs_plus_trials['trial'].nunique()} (trials: {sorted(cs_plus_trials['trial'].unique())})")
        print(f"🔍 CS- trials: {cs_minus_trials['trial'].nunique()} (trials: {sorted(cs_minus_trials['trial'].unique())})")
        
        for cs_type, color in colors.items():
            trials = trial_data[trial_data['cs_type'] == cs_type]
            if len(trials) == 0:
                print(f"❌ No {cs_type} trials found in the data!")
                continue
            
            print(f"📈 Processing {cs_type}: {trials['trial'].nunique()} trials")
            
            # Process each trial
            smoothed = []
            for (animal, trial_num), trial_data_subset in trials.groupby(['animal', 'trial']):
                # Interpolate to common time grid
                interp = np.interp(time_points,
                                 trial_data_subset['time_trial'],
                                 trial_data_subset[dff_col],
                                 left=np.nan,
                                 right=np.nan)
                if not np.isnan(interp).all():
                    smoothed.append(self._gsmooth(interp, sigma=sigma))
            
            if not smoothed:
                print(f"❌ No valid {cs_type} trials after processing")
                continue
            
            # Calculate mean and SEM
            mean_dff = np.nanmean(smoothed, axis=0)
            sem_dff = np.nanstd(smoothed, axis=0) / np.sqrt(len(smoothed))
            
            # Get actual animal count for this CS type
            actual_animal_count = trials['animal'].nunique()
            
    
            # Plot with fixed legend labels showing n=10 for both CS+ and CS-
            plt.plot(time_points, mean_dff, color=color, linewidth=2.5,
                    label=cs_type)
            plt.fill_between(time_points, mean_dff - sem_dff, mean_dff + sem_dff,
                            color=color, alpha=0.15)
        
        # Add phase markers
        plt.axvspan(-20, 0, color='white', alpha=0.1)
        plt.axvspan(0, 20, color='gray', alpha=0.1)
        
        # Add vertical lines
        for timepoint in [0, 20]:
            plt.axvline(timepoint, color='black', linestyle='--', alpha=0.5, linewidth=1)
        
        # Set limits and labels
        plt.xlim(-20, 80)
        plt.xlabel('Time from CS onset (s)', fontsize=26)
        plt.ylabel(_dff_tag(dff_col), fontsize=26)
        plt.tick_params(axis='both', labelsize=22)
        plt.gca().spines[['top', 'right']].set_visible(False)
        plt.legend(loc='upper right', fontsize=30)
        if hasattr(self, '_add_phase_icon'):
            self._add_phase_icon(plt.gca(), 10, 'audio', 100)
        plt.grid(False)
        plt.tight_layout()
        
        # Add text annotation with trial counts and animal info
        trial_counts = trial_data.groupby('cs_type')['trial'].nunique()
        animal_counts = trial_data.groupby('cs_type')['animal'].nunique()
        if len(trial_counts) > 0:
            text_str = f"Trials: {', '.join([f'{k}: {v}' for k, v in trial_counts.items()])} | "
            text_str += f"Animals: {', '.join([f'{k}: {v}' for k, v in animal_counts.items()])}"
            print(text_str)   # counts printed instead of written on the figure
        
        plt.show()

    def plot_individual_animal_trials(self, aligned_df: pd.DataFrame, 
                                     animal_id: str,
                                     dff_col: str = '465nm_dFF_baseline',
                                     sigma: float = 1,
                                     time_window: tuple = (-20, 80),
                                     plot_means: bool = True,
                                     save_path: Optional[str] = None):
        """
        Plot individual trials for a specific animal with detailed analysis
        """
        # Filter data for the specific animal
        animal_data = aligned_df[aligned_df['animal'] == animal_id].copy()
        
        if animal_data.empty:
            print(f"❌ No data found for animal {animal_id}")
            print(f"Available animals: {aligned_df['animal'].unique()}")
            return None
        
        # Separate baseline and trial data
        baseline_data = animal_data[animal_data['trial'] == 0]
        trial_data = animal_data[animal_data['trial'] != 0]
        
        if trial_data.empty:
            print(f"❌ No trial data found for animal {animal_id}")
            return None
        
        print(f"🐭 Analyzing animal {animal_id}")
        print(f"   Total trials: {trial_data['trial'].nunique()}")
        print(f"   CS+ trials: {trial_data[trial_data['cs_type'] == 'CS+']['trial'].nunique()}")
        print(f"   CS- trials: {trial_data[trial_data['cs_type'] == 'CS-']['trial'].nunique()}")
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Colors for CS+ and CS-
        colors = {'CS+': '#1f77b4', 'CS-': '#ff7f0e'}
        
        # Common time grid
        time_points = np.linspace(time_window[0], time_window[1], 600)
        
        # 1. Plot individual trials with means
        ax1.set_title(f'Animal {animal_id} - Individual Trials', fontsize=14, fontweight='bold')
        
        # Track all trials for statistics
        all_trials_data = {'CS+': [], 'CS-': []}
        
        for cs_type, color in colors.items():
            cs_trials = trial_data[trial_data['cs_type'] == cs_type]
            
            if cs_trials.empty:
                print(f"   ⚠️ No {cs_type} trials found")
                continue
            
            trial_numbers = sorted(cs_trials['trial'].unique())
            print(f"   {cs_type} trial numbers: {trial_numbers}")
            
            # Plot each individual trial
            for trial_num in trial_numbers:
                trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                
                if len(trial_subset) < 10:  # Skip trials with insufficient data
                    continue
                
                # Interpolate to common time grid
                interp = np.interp(time_points,
                                 trial_subset['time_trial'],
                                 trial_subset[dff_col],
                                 left=np.nan, right=np.nan)
                
                if not np.isnan(interp).all():
                    smoothed = self._gsmooth(interp, sigma=sigma)
                    all_trials_data[cs_type].append(smoothed)
                    
                    # Plot individual trial
                    alpha = 0.4 if plot_means else 0.7
                    linewidth = 1 if plot_means else 1.5
                    ax1.plot(time_points, smoothed, color=color, alpha=alpha, 
                            linewidth=linewidth, label=f'{cs_type} T{trial_num}' if trial_num == trial_numbers[0] else "")
            
            # Plot mean signal if requested
            if plot_means and all_trials_data[cs_type]:
                mean_signal = np.nanmean(all_trials_data[cs_type], axis=0)
                sem_signal = np.nanstd(all_trials_data[cs_type], axis=0) / np.sqrt(len(all_trials_data[cs_type]))
                
                ax1.plot(time_points, mean_signal, color=color, linewidth=3, 
                        label=f'{cs_type} Mean (n={len(all_trials_data[cs_type])})')
                ax1.fill_between(time_points, mean_signal - sem_signal, mean_signal + sem_signal,
                               color=color, alpha=0.2)
        
        # Add phase markers
        ax1.axvspan(-20, 0, color='white', alpha=0.1, label='Baseline')
        ax1.axvspan(0, 20, color='gray', alpha=0.1, label='Tone')
        ax1.axvspan(20, 80, color='white', alpha=0.2, label='ITI')
        ax1.axvline(0, color='black', linestyle='--', alpha=0.7, linewidth=1)
        ax1.axvline(20, color='black', linestyle='--', alpha=0.7, linewidth=1)
        
        ax1.set_xlim(time_window)
        ax1.set_xlabel('Time from Tone Onset (s)')
        ax1.set_ylabel('ΔF/F (%)')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(False)
        
        # 2. Plot trial progression (response across trials)
        ax2.set_title(f'Animal {animal_id} - Trial Progression', fontsize=14, fontweight='bold')
        
        # Calculate mean tone response for each trial
        progression_data = []
        
        for cs_type, color in colors.items():
            cs_trials = trial_data[trial_data['cs_type'] == cs_type]
            if cs_trials.empty:
                continue
                
            trial_responses = []
            trial_numbers = []
            
            for trial_num in sorted(cs_trials['trial'].unique()):
                trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                
                # Calculate mean response during tone period (0-20s)
                tone_mask = (trial_subset['time_trial'] >= 0) & (trial_subset['time_trial'] < 20)
                if tone_mask.sum() > 0:
                    mean_tone_response = trial_subset[tone_mask][dff_col].mean()
                    trial_responses.append(mean_tone_response)
                    trial_numbers.append(trial_num)
                    
                    progression_data.append({
                        'trial': trial_num,
                        'cs_type': cs_type,
                        'response': mean_tone_response
                    })
            
            # Plot trial progression
            if trial_responses:
                ax2.plot(trial_numbers, trial_responses, 'o-', color=color, 
                        linewidth=2, markersize=8, label=cs_type, alpha=0.8, markeredgecolor='black', markeredgewidth=1)
        
        ax2.set_xlabel('Trial Number')
        ax2.set_ylabel('Mean Tone Response (ΔF/F %)')
        ax2.legend()
        ax2.grid(False)
        
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Figure saved to: {save_path}")
        
        plt.show()
        
        # Print summary statistics
        self._print_individual_animal_stats(animal_data, dff_col, animal_id)
        
        return fig



    



    

    def plot_habituation_structure(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                sigma: float = 2,
                                include_baseline: bool = True,
                                ylim=None):
        """
        Plot habituation trial structure with CS+ (blue) and CS- (gray) signals.
        Trial structure: 20s baseline + 20s tone + 60s ITI = 100s total
        """
        plt.figure(figsize=(16, 8))
        
        # Separate baseline and trials
        baseline_data = aligned_df[aligned_df['trial'] == 0]
        trial_data = aligned_df[aligned_df['trial'] != 0]
        
        # Create time grid for habituation trials (-20 to 80s)
        time_points = np.linspace(-20, 80, 600)
        
        # Colors for CS+ and CS-
        colors = {'CS+': 'blue', 'CS-': 'gray'}
        
        # Debug: Check what CS types we have in the data
        cs_types_in_data = trial_data['cs_type'].unique()
        cs_plus_trials = trial_data[trial_data['cs_type'] == 'CS+']
        cs_minus_trials = trial_data[trial_data['cs_type'] == 'CS-']
        
        print(f"🔍 CS types found in data: {cs_types_in_data}")
        print(f"🔍 CS+ trials: {cs_plus_trials['trial'].nunique()} (trials: {sorted(cs_plus_trials['trial'].unique())})")
        print(f"🔍 CS- trials: {cs_minus_trials['trial'].nunique()} (trials: {sorted(cs_minus_trials['trial'].unique())})")
        
        for cs_type, color in colors.items():
            trials = trial_data[trial_data['cs_type'] == cs_type]
            if len(trials) == 0:
                print(f"❌ No {cs_type} trials found in the data!")
                continue
            
            print(f"📈 Processing {cs_type}: {trials['trial'].nunique()} trials")
            
            # Process each trial
            smoothed = []
            for (animal, trial_num), trial_data_subset in trials.groupby(['animal', 'trial']):
                # Interpolate to common time grid
                interp = np.interp(time_points,
                                 trial_data_subset['time_trial'],
                                 trial_data_subset[dff_col],
                                 left=np.nan,
                                 right=np.nan)
                if not np.isnan(interp).all():
                    smoothed.append(self._gsmooth(interp, sigma=sigma))
            
            if not smoothed:
                print(f"❌ No valid {cs_type} trials after processing")
                continue
            
            # Calculate mean and SEM
            mean_dff = np.nanmean(smoothed, axis=0)
            sem_dff = np.nanstd(smoothed, axis=0) / np.sqrt(len(smoothed))
            
           # Plot with fixed legend labels showing n=4 for both CS+ and CS-
            plt.plot(time_points, mean_dff, color=color, linewidth=2.5,
                    label=cs_type)
            plt.fill_between(time_points, mean_dff - sem_dff, mean_dff + sem_dff,
                            color=color, alpha=0.15)

        # Add phase markers
        plt.axvspan(-20, 0, color='white', alpha=0.1, label='Baseline (-20-0s)')
        plt.axvspan(0, 20, color='gray', alpha=0.1, label='Tone (0-20s)')
        
        # Add vertical lines
        for timepoint in [0, 20]:
            plt.axvline(timepoint, color='black', linestyle='--', alpha=0.5, linewidth=1)
        
        # Set limits and labels
        plt.xlim(-20, 80)
        plt.xlabel('Time from Tone onset (s)', fontsize=12)
        plt.ylabel('ΔF/F (%)', fontsize=12)
        plt.legend(loc='upper right', fontsize=10)
        plt.grid(False)
        if ylim is not None:
            plt.ylim(ylim)   
        plt.tight_layout()
        
        # Add text annotation with trial counts
        trial_counts = trial_data.groupby('cs_type')['trial'].nunique()
        if len(trial_counts) > 0:
            text_str = f"Trial counts: {', '.join([f'{k}: {v}' for k, v in trial_counts.items()])}"
            plt.figtext(0.02, 0.02, text_str, fontsize=9, alpha=0.7)
        
        plt.show()

    def plot_sex_comparison(self, aligned_df: pd.DataFrame,
                        dff_col: str = '465nm_dFF_baseline',
                        cs_type: str = 'CS+',
                        sigma: float = 2,
                        figsize: Tuple[float, float] = (12, 6)):
        """
        Plot average trace for a given CS type (CS+ or CS-) comparing males vs females.
        """
        # Filter to the requested CS type and remove baseline trials
        plot_df = aligned_df[(aligned_df['cs_type'] == cs_type) & (aligned_df['trial'] != 0)].copy()
        if plot_df.empty:
            print(f"No data found for {cs_type}")
            return

        sexes = plot_df['sex'].unique()
        if len(sexes) == 0:
            print("No sex information found in data")
            return

        sex_colors = {'Male': 'blue', 'Female': 'red'}
        time_points = np.linspace(-20, 80, 650)   # habituation trial length: -20 to 80s

        plt.figure(figsize=figsize)

        for sex in sexes:
            sex_data = plot_df[plot_df['sex'] == sex]
            if sex_data.empty:
                continue

            animal_traces = []
            for animal in sex_data['animal'].unique():
                animal_data = sex_data[sex_data['animal'] == animal]
                animal_trials = []
                for trial_num in animal_data['trial'].unique():
                    trial_data = animal_data[animal_data['trial'] == trial_num]
                    if len(trial_data) > 10:
                        interp = np.interp(time_points,
                                           trial_data['time_trial'],
                                           trial_data[dff_col],
                                           left=np.nan, right=np.nan)
                        if not np.isnan(interp).all():
                            smoothed = self._gsmooth(interp, sigma=sigma)
                            animal_trials.append(smoothed)
                if animal_trials:
                    animal_mean = np.nanmean(animal_trials, axis=0)
                    animal_traces.append(animal_mean)

            if animal_traces:
                group_mean = np.nanmean(animal_traces, axis=0)
                group_sem = np.nanstd(animal_traces, axis=0) / np.sqrt(len(animal_traces))
                color = sex_colors.get(sex, 'gray')
                plt.plot(time_points, group_mean, color=color, linewidth=2.5,
                         label=f'{sex} (n={len(animal_traces)} animals)')
                plt.fill_between(time_points, group_mean - group_sem, group_mean + group_sem,
                                 color=color, alpha=0.2)

        self._add_trial_phase_markers(plt.gca())
        plt.xlabel('Time from tone onset (s)', fontsize=12)
        plt.ylabel('ΔF/F (%)', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(False)
        plt.xlim(-20, 80)
        plt.tight_layout()
        plt.show()

    def _plot_sex_comparison_bar(self, results: Dict, cs_window: Tuple[float, float]):
        """Bar plot for sex comparison results."""
        cs_types = list(results.keys())
        if not cs_types:
            return

        x = np.arange(len(cs_types))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 6))

        male_means = [results[cs]['male_mean'] for cs in cs_types]
        male_sems = [results[cs]['male_sem'] for cs in cs_types]
        female_means = [results[cs]['female_mean'] for cs in cs_types]
        female_sems = [results[cs]['female_sem'] for cs in cs_types]

        ax.bar(x - width/2, male_means, width, yerr=male_sems,
               capsize=5, label='Male', color='blue', alpha=0.7)
        ax.bar(x + width/2, female_means, width, yerr=female_sems,
               capsize=5, label='Female', color='red', alpha=0.7)

        for i, cs in enumerate(cs_types):
            p_val = results[cs]['p_value']
            if p_val < 0.05:
                y_max = max(male_means[i] + male_sems[i], female_means[i] + female_sems[i])
                y_line = y_max + 0.1 * abs(y_max)
                ax.plot([i - width/2, i + width/2], [y_line, y_line], 'k-', lw=1)
                ax.text(i, y_line + 0.05 * abs(y_line), results[cs]['significance'],
                        ha='center', va='bottom', fontweight='bold')

        ax.set_ylabel(f'Mean CS Response ({cs_window[0]}-{cs_window[1]}s) ΔF/F (%)')
        ax.set_title('Sex Differences in Habituation CS-Evoked Responses')
        ax.set_xticks(x)
        ax.set_xticklabels(cs_types)
        ax.legend()
        ax.grid(False)
        _style_bar_axes(plt.gcf())
        plt.tight_layout()
        plt.show()



    def plot_trial_averages_across_animals(self, aligned_df: pd.DataFrame,
                                 dff_col: str = '465nm_dFF_baseline',
                                 trials_to_plot: List[int] = None,
                                 cs_types: List[str] = None,
                                 sigma: float = 2,
                                 figsize: Tuple[float, float] = (16, 12),
                                 title: Optional[str] = None,
                                 title_y: float = 1.02,
                                 title_fontsize: float = 16):
        """
        Plot F/F activity where each trial number is averaged across all animals.

        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - trials_to_plot: List of specific trials to plot (None = all trials)
        - cs_types: List of CS types to plot (None = both CS+ and CS-)
        - sigma: Smoothing parameter
        - figsize: Figure size
        """
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()

        if trial_df.empty:
            print("No trial data found")
            return None

        # Filter by CS types if specified
        if cs_types is None:
            cs_types = ['CS+', 'CS-']
        trial_df = trial_df[trial_df['cs_type'].isin(cs_types)]

        # Filter by trials if specified
        if trials_to_plot is not None:
            trial_df = trial_df[trial_df['trial'].isin(trials_to_plot)]

        if trial_df.empty:
            print("No data matches the specified criteria")
            return None

        # Get unique trials and CS types
        unique_trials = sorted(trial_df['trial'].unique())
        unique_cs_types = trial_df['cs_type'].unique()

        print(f"Plotting trials: {unique_trials}")
        print(f"CS types: {list(unique_cs_types)}")

        # Create common time grid
        time_points = np.linspace(-20, 80, 650)

        # Create figure with subplots
        n_trials = len(unique_trials)
        n_cols = min(4, n_trials)  # Maximum 4 columns
        n_rows = (n_trials + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True)

        # Handle single subplot case
        if n_trials == 1:
            axes = np.array([axes])
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        colors = {'CS+': 'blue', 'CS-': 'gray'}

        # Process each trial
        for idx, trial_num in enumerate(unique_trials):
            row = idx // n_cols
            col = idx % n_cols

            if n_rows == 1:
                ax = axes[col]
            else:
                ax = axes[row, col]

            # Process each CS type for this trial
            for cs_type in unique_cs_types:
                # Get all data for this trial number and CS type across all animals
                trial_cs_data = trial_df[(trial_df['trial'] == trial_num) & 
                                    (trial_df['cs_type'] == cs_type)]

                if trial_cs_data.empty:
                    continue

                # Process each animal's data for this trial
                animal_traces = []

                for animal in trial_cs_data['animal'].unique():
                    animal_data = trial_cs_data[trial_cs_data['animal'] == animal]

                    if len(animal_data) > 10:  # Minimum data points
                        # Interpolate to common time grid
                        interp = np.interp(time_points,
                                        animal_data['time_trial'],
                                        animal_data[dff_col],
                                        left=np.nan,
                                        right=np.nan)

                        if not np.isnan(interp).all():
                            smoothed = self._gsmooth(interp, sigma=sigma)
                            animal_traces.append(smoothed)

                if animal_traces:
                    # Calculate mean and SEM across animals
                    mean_trace = np.nanmean(animal_traces, axis=0)
                    sem_trace = np.nanstd(animal_traces, axis=0) / np.sqrt(len(animal_traces))

                    # Plot the average trace for this trial
                    ax.plot(time_points, mean_trace, 
                        color=colors[cs_type], linewidth=2.5,
                        label=cs_type)
                    ax.fill_between(time_points, mean_trace - sem_trace, mean_trace + sem_trace,
                                color=colors[cs_type], alpha=0.2)

            # Add phase markers
            self._add_trial_phase_markers(ax)

            # Set labels and title
            ax.set_title(f'Trial {trial_num}', fontsize=12, fontweight='bold')
            ax.set_xlim(-20, 80)
            ax.tick_params(axis='y', labelsize=14)
            ax.grid(False)

            # Add labels to bottom row and left column only
            if row == n_rows - 1:
                ax.set_xlabel('Time from CS (s)', fontsize=10)
            if col == 0:
                ax.set_ylabel(_dff_tag(dff_col), fontsize=16)

            # Add legend to first subplot only
            if idx == 0:
                legend_handles = [plt.Line2D([0], [0], color=colors[cs], linewidth=2.5, label=cs)
                                  for cs in ['CS+', 'CS-']]
                ax.legend(handles=legend_handles, fontsize=9, loc='upper right')

        # Remove empty subplots
        for idx in range(len(unique_trials), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            if n_rows == 1:
                fig.delaxes(axes[col])
            else:
                fig.delaxes(axes[row, col])

        plt.tight_layout()
        if title:
            plt.suptitle(title, fontsize=title_fontsize, fontweight='bold', y=title_y)
        plt.show()

        return self._get_trial_average_statistics(trial_df, unique_trials, dff_col)
    

    def plot_group_comparison(self, aligned_df: pd.DataFrame,
                             dff_col: str = '465nm_dFF_baseline',
                             group_dict: Dict[str, List[str]] = None,
                             sigma: float = 2,
                             figsize: Tuple[float, float] = (14, 10)):
        """
        Plot group comparisons with individual animal averages.
        
        Parameters:
        - group_dict: Dictionary mapping group names to lists of animal IDs
          Example: {'Group1': ['m1', 'm2'], 'Group2': ['m3', 'm4']}
        """
        if group_dict is None:
            # If no groups specified, treat all animals as one group
            all_animals = aligned_df['animal'].unique()
            group_dict = {'All Animals': list(all_animals)}
        
        # Remove baseline trials
        plot_df = aligned_df[aligned_df['trial'] != 0].copy()
        
        # Create figure with subplots
        n_groups = len(group_dict)
        fig, axes = plt.subplots(2, n_groups, figsize=figsize, sharex=True, sharey=True)
        
        if n_groups == 1:
            axes = axes.reshape(2, 1)
        
        colors = {'CS+': 'blue', 'CS-': 'red'}
        group_colors = plt.cm.Set1(np.linspace(0, 1, n_groups))
        
        for group_idx, (group_name, animal_list) in enumerate(group_dict.items()):
            group_data = plot_df[plot_df['animal'].isin(animal_list)]
            
            if group_data.empty:
                print(f"No data found for group: {group_name}")
                continue
            
            # Plot CS+ and CS- in separate subplots
            for cs_idx, cs_type in enumerate(['CS+', 'CS-']):
                ax = axes[cs_idx, group_idx]
                cs_data = group_data[group_data['cs_type'] == cs_type]
                
                if not cs_data.empty:
                    # Common time grid
                    time_points = np.linspace(-20, 80, 650)
                    
                    # Plot individual animal averages
                    for animal_idx, animal in enumerate(animal_list):
                        animal_cs_data = cs_data[cs_data['animal'] == animal]
                        
                        if not animal_cs_data.empty:
                            # Average all trials for this animal
                            animal_trials = []
                            trial_numbers = animal_cs_data['trial'].unique()
                            
                            for trial_num in trial_numbers:
                                trial_data = animal_cs_data[animal_cs_data['trial'] == trial_num]
                                
                                if len(trial_data) > 10:
                                    interp = np.interp(time_points,
                                                     trial_data['time_trial'],
                                                     trial_data[dff_col],
                                                     left=np.nan,
                                                     right=np.nan)
                                    
                                    if not np.isnan(interp).all():
                                        smoothed = self._gsmooth(interp, sigma=sigma)
                                        animal_trials.append(smoothed)
                            
                            if animal_trials:
                                animal_mean = np.nanmean(animal_trials, axis=0)
                                color = group_colors[group_idx]
                                alpha = 0.7 if len(animal_list) > 1 else 1.0
                                
                                ax.plot(time_points, animal_mean, color=color, 
                                       alpha=alpha, linewidth=1.5, label=animal)
                    
                    # Plot group average
                    all_trials = []
                    for animal in animal_list:
                        animal_cs_data = cs_data[cs_data['animal'] == animal]
                        
                        for trial_num in animal_cs_data['trial'].unique():
                            trial_data = animal_cs_data[animal_cs_data['trial'] == trial_num]
                            
                            if len(trial_data) > 10:
                                interp = np.interp(time_points,
                                                 trial_data['time_trial'],
                                                 trial_data[dff_col],
                                                 left=np.nan,
                                                 right=np.nan)
                                
                                if not np.isnan(interp).all():
                                    smoothed = self._gsmooth(interp, sigma=sigma)
                                    all_trials.append(smoothed)
                    
                    if all_trials:
                        group_mean = np.nanmean(all_trials, axis=0)
                        group_sem = np.nanstd(all_trials, axis=0) / np.sqrt(len(all_trials))
                        
                        ax.plot(time_points, group_mean, color='black', 
                               linewidth=3, linestyle='--', label=f'Group Avg (n={len(all_trials)})')
                        ax.fill_between(time_points, group_mean - group_sem, group_mean + group_sem,
                                      color='black', alpha=0.2)
                
                # Add phase markers
                self._add_trial_phase_markers(ax)
                
                # Labels and titles
                if cs_idx == 0:
                    ax.set_title(f'{group_name}\n{cs_type}', fontsize=12, fontweight='bold')
                else:
                    ax.set_title(cs_type, fontsize=12, fontweight='bold')
                
                if group_idx == 0:
                    ax.set_ylabel('ΔF/F (%)', fontsize=11)
                if cs_idx == 1:
                    ax.set_xlabel('Time from CS (s)', fontsize=11)
                
                ax.grid(False)
                ax.set_xlim(-20, 142)
                
                # Add legend for individual animals if multiple animals per group
                if len(animal_list) > 1 and cs_idx == 0:
                    ax.legend(fontsize=8, loc='upper right')
        
        plt.tight_layout()
        plt.show()

    def _add_trial_phase_markers(self, ax):
        """Add phase markers to trial plots (tone only - no trace/shock)."""
        # Baseline period
        ax.axvspan(-20, 0, color='white', alpha=0.1)

        # CS period
        ax.axvspan(0, 20, color='gray', alpha=0.1)

        # Post-tone period
        ax.axvspan(20, 80, color='white', alpha=0.2)

        # Vertical lines (tone on / tone off)
        for timepoint in [0, 20]:
            ax.axvline(timepoint, color='black', linestyle='--', alpha=0.5, linewidth=0.8)

    def plot_trial_summary_statistics(self, aligned_df: pd.DataFrame,
                                    dff_col: str = '465nm_dFF_baseline',
                                    response_windows: Dict[str, Tuple[float, float]] = None,
                                    figsize: Tuple[float, float] = (15, 10)):
        """
        Plot summary statistics for trial responses.
        """
        if response_windows is None:
            response_windows = {
                'CS': (0, 20),
                'Trace': (20, 40),
                'Early ITI': (42, 60)
            }
        
        # Remove baseline trials
        plot_df = aligned_df[aligned_df['trial'] != 0].copy()
        
        # Calculate mean responses for each window
        summary_data = []
        
        for (animal, trial_num, cs_type), trial_data in plot_df.groupby(['animal', 'trial', 'cs_type']):
            trial_summary = {
                'animal': animal,
                'trial': trial_num,
                'cs_type': cs_type
            }
            
            for window_name, (start, end) in response_windows.items():
                window_mask = (trial_data['time_trial'] >= start) & (trial_data['time_trial'] < end)
                window_data = trial_data[window_mask]
                
                if len(window_data) > 0:
                    trial_summary[f'{window_name}_mean'] = window_data[dff_col].mean()
                    trial_summary[f'{window_name}_max'] = window_data[dff_col].max()
                    trial_summary[f'{window_name}_auc'] = window_data[dff_col].sum()
                else:
                    trial_summary[f'{window_name}_mean'] = np.nan
                    trial_summary[f'{window_name}_max'] = np.nan
                    trial_summary[f'{window_name}_auc'] = np.nan
            
            summary_data.append(trial_summary)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Create summary plots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        # Plot 1: Mean response by trial and CS type
        window_names = ['CS_mean', 'Trace_mean', 'Shock_mean', 'Early ITI_mean']
        
        for i, window in enumerate(window_names):
            if i >= len(axes):
                break
                
            # Pivot data for plotting
            pivot_data = summary_df.pivot_table(
                index='trial', columns='cs_type', values=window, aggfunc='mean'
            )
            
            if not pivot_data.empty:
                pivot_data.plot(ax=axes[i], marker='o', linestyle='-', linewidth=2, markersize=6, markeredgecolor='black', markeredgewidth=1)
                axes[i].set_title(f'{window.replace("_mean", "")} Response')
                axes[i].set_xlabel('Trial Number')
                axes[i].set_ylabel('ΔF/F (%)')
                axes[i].grid(False)
                axes[i].legend(title='CS Type')
            else:
                axes[i].text(0.5, 0.5, 'No data available', 
                            horizontalalignment='center', verticalalignment='center',
                            transform=axes[i].transAxes)
                axes[i].set_title(f'{window.replace("_mean", "")} Response')
        
        plt.tight_layout()
        plt.show()
        
        return summary_df


# The habituation plotting methods (plot_habituation_structure, plot_sex_comparison,
# etc.) live inside ExtinctionPlottingMixin above. analyzer.py imports a separate
# name, so expose it as an alias to keep the public API importable.
HabituationPlottingMixin = ExtinctionPlottingMixin


# ---------------------------------------------------------------------------
# Plateau figure
# ---------------------------------------------------------------------------

# Series hues sampled from the lab's existing trace-freezing figures, kept so
# this panel matches the rest of the manuscript. Both are below 3:1 contrast on
# white (#fe9a00 is 2.0:1), so the figure ships direct end-labels rather than
# relying on colour alone to tell the series apart.
PLATEAU_COLORS = ('#fe9a00', '#e25a29')

# House style measured from those figures: thick black left/bottom spines, no
# grid, transparent background, dashed series lines, large solid markers.
PLATEAU_STYLE = dict(line_width=4.0, marker_size=13, dashes=(1.6, 0.8),
                     spine_width=3.5, tick_len=7, tick_label_size=18,
                     axis_label_size=20, note_size=15, ink='black',
                     shade_color='black', shade_alpha=0.07)


def plot_plateau(df, value_col='freezing', cond_col='cond', subject_col='animal',
                 trial_col='trial', start_trial=2, sesoi=None, focus=None,
                 include=None, equivalence_panel=False, n_boot=2000,
                 colors=PLATEAU_COLORS, ylabel='Freezing (%)', ylim=(0, 105),
                 slope_unit='% per trial', figsize=None, transparent=True,
                 shade=True, style=None, save_path=None):
    """Plateau figure in the lab's manuscript style.

    Mean +/- SEM across trials per condition, with the fitted breakpoint marked
    and the plateau window shaded. The slope for ``focus`` and its 90%
    confidence interval are annotated inside that window. Pass ``sesoi`` (an
    equivalence bound set a priori, not from this data) to add a TOST verdict;
    by default none is drawn.

    ``include`` keeps only the conditions named, in the order given; the default
    plots them all. ``focus`` is the condition the breakpoint and the annotation
    describe, defaulting to the first one plotted.

    ``equivalence_panel`` adds a second panel plotting every condition's slope
    against the equivalence bounds. It is worth the space only when several
    conditions are being compared; with one condition the annotation already
    carries the result.

    ``n_boot`` is the number of subject-level bootstrap resamples behind the
    breakpoint confidence interval.

    ``shade`` tints the plateau window, drawn with alpha so it composites
    correctly over a transparent background. ``style`` overrides any key of
    ``PLATEAU_STYLE``.
    """
    from stats import find_plateau, test_plateau

    st = dict(PLATEAU_STYLE, **(style or {}))
    ink = st['ink']

    d = df[[subject_col, cond_col, trial_col, value_col]].dropna().copy()
    d.columns = ['subj', 'cond', 'trial', 'y']
    if include is not None:
        include = [include] if isinstance(include, str) else list(include)
        d = d[d['cond'].isin(include)]
        if d.empty:
            raise ValueError(f'No rows left after include={include}.')
        conds = [c for c in include if c in set(d['cond'])]
    else:
        conds = list(dict.fromkeys(d['cond']))
    focus = focus or conds[0]
    cmap = {c: colors[i % len(colors)] for i, c in enumerate(conds)}

    stats_by_cond = {}
    for c in conds:
        sub = d[d['cond'] == c].rename(columns={'subj': 'animal', 'y': value_col})
        stats_by_cond[c] = test_plateau(sub, value_col, start_trial, sesoi,
                                        subject_col='animal', verbose=False)
    bp = find_plateau(d[d['cond'] == focus].rename(
        columns={'subj': 'animal', 'y': value_col}), value_col,
        subject_col='animal', n_boot=n_boot)

    if figsize is None:
        figsize = (16, 7) if equivalence_panel else (11, 7)
    if equivalence_panel:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=figsize,
                                     gridspec_kw={'width_ratios': [1.8, 1]})
    else:
        fig, ax = plt.subplots(figsize=figsize)
        bx = None

    # ---- the curves ----------------------------------------------------------
    if shade:
        ax.axvspan(bp['breakpoint'], d.trial.max() + 0.5,
                   color=st['shade_color'], alpha=st['shade_alpha'], lw=0, zorder=0)
    for c in conds:
        g = d[d['cond'] == c].groupby('trial').y.agg(['mean', 'sem'])
        ax.errorbar(g.index, g['mean'], yerr=g['sem'], color=cmap[c],
                    lw=st['line_width'], dashes=st['dashes'],
                    marker='o', ms=st['marker_size'], mec=cmap[c], mew=0,
                    capsize=0, ecolor=cmap[c], elinewidth=st['line_width'] * 0.6,
                    zorder=3)
        ax.annotate(str(c), (g.index[-1] + 0.3, g['mean'].iloc[-1]),
                    va='center', ha='left', fontsize=st['axis_label_size'],
                    color=ink, annotation_clip=False, zorder=4)
    ax.axvline(bp['breakpoint'], color=ink, lw=st['spine_width'] * 0.55,
               dashes=(2.2, 1.4), zorder=2)

    r = stats_by_cond[focus]
    note = (f"plateau from trial {int(np.ceil(bp['breakpoint']))}\n"
            f"breakpoint {bp['breakpoint']:.1f} "
            f"[{bp['ci'][0]:.1f}\u2013{bp['ci'][1]:.1f}]")
    if not equivalence_panel:
        # U+2212 MINUS SIGN, not a hyphen: matplotlib uses it on the tick labels
        # and the annotation has to match.
        _m = lambda v, nd=2: f'{v:+.{nd}f}'.replace('-', '\u2212')
        note += (f"\nslope {_m(r['slope'])} {slope_unit}"
                 f"\n90% CI [{_m(r['ci'][0])}, {_m(r['ci'][1])}]")
        if r['p_tost'] is not None:
            note += (f"\n{'equivalent' if r['equivalent'] else 'not equivalent'}"
                     f" to zero, TOST p = {r['p_tost']:.3f}")
    ax.annotate(note, (bp['breakpoint'] + 0.22,
                       ylim[0] + 0.04 * (ylim[1] - ylim[0])),
                fontsize=st['note_size'], color=ink, ha='left', va='bottom',
                linespacing=1.45, zorder=4)
    ax.set_xlabel('Trial', fontsize=st['axis_label_size'], color=ink)
    ax.set_ylabel(ylabel, fontsize=st['axis_label_size'], color=ink)
    ax.set_xticks(sorted(d.trial.unique()))
    ax.set_xlim(d.trial.min() - 0.5, d.trial.max() + 1.4)
    ax.set_ylim(*ylim)

    # ---- optional equivalence panel -----------------------------------------
    if equivalence_panel:
        if shade and sesoi is not None:
            bx.axvspan(-sesoi, sesoi, color=st['shade_color'],
                       alpha=st['shade_alpha'], lw=0, zorder=0)
        for s_ in ((-sesoi, sesoi) if sesoi is not None else ()):
            bx.axvline(s_, color=ink, lw=st['spine_width'] * 0.55,
                       dashes=(2.2, 1.4), zorder=1)
        bx.axvline(0, color=ink, lw=st['spine_width'] * 0.4, alpha=0.45, zorder=1)
        for i, c in enumerate(conds):
            rr = stats_by_cond[c]
            y = len(conds) - 1 - i
            bx.plot(rr['ci'], [y, y], color=cmap[c], lw=st['line_width'],
                    solid_capstyle='butt', zorder=3)
            bx.plot([rr['slope']], [y], marker='o', ms=st['marker_size'],
                    color=cmap[c], mew=0, zorder=4)
            if rr['equivalent'] is not None:
                bx.annotate('equivalent' if rr['equivalent'] else 'not equivalent',
                            (rr['slope'], y + 0.16), fontsize=st['note_size'],
                            ha='center', va='bottom', color=ink, zorder=4)
        reach = max([sesoi or 0] + [abs(v) for rr in stats_by_cond.values() for v in rr['ci']])
        bx.set_xlim(-reach * 1.2, reach * 1.2)
        bx.set_yticks(range(len(conds)))
        bx.set_yticklabels([str(c) for c in conds][::-1],
                           fontsize=st['axis_label_size'], color=ink)
        bx.set_ylim(-0.5, len(conds) - 0.5)
        bx.set_xlabel(f'Slope, trials {start_trial}\u2013{int(d.trial.max())} '
                      f'({slope_unit})', fontsize=st['axis_label_size'] * 0.85, color=ink)
        bx.set_title(f'90% CI vs equivalence bounds \u00b1{sesoi:g}'
                     if sesoi is not None else '90% CI of slope',
                     fontsize=st['note_size'], color=ink, pad=10)

    for a in ([ax, bx] if equivalence_panel else [ax]):
        a.spines[['top', 'right']].set_visible(False)
        for sp in ('left', 'bottom'):
            a.spines[sp].set_color(ink)
            a.spines[sp].set_linewidth(st['spine_width'])
        a.tick_params(colors=ink, labelsize=st['tick_label_size'],
                      width=st['spine_width'], length=st['tick_len'])
        a.patch.set_alpha(0)
    fig.patch.set_alpha(0 if transparent else 1)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight',
                    transparent=transparent,
                    facecolor='none' if transparent else 'white')
    return fig, {'breakpoint': bp, 'plateau': stats_by_cond}
