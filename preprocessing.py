"""Data preprocessing (loading, alignment, normalization) for trace-discrimination fiber photometry.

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
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from scipy.stats import ttest_rel, wilcoxon, t
import statsmodels.api as sm


def apply_lowpass(df: pd.DataFrame, cols, cutoff: float, order: int = 2,
                  time_col: str = 'time') -> pd.DataFrame:
    """Zero-phase Butterworth low-pass filter for continuous photometry traces.

    Removes high-frequency photon shot noise above ``cutoff`` Hz while preserving
    GCaMP / GRAB-DA kinetics (which live well below a few Hz). Designed to be run
    ONCE on the continuous session trace, *before* trial segmentation, so there
    are no per-trial edge artifacts. Uses ``filtfilt`` (forward-backward) so there
    is zero phase shift — event timing is not distorted.

    The sampling rate is inferred from ``time_col`` (seconds). If the cutoff is at
    or above Nyquist, or the trace is too short to filter safely, the data is
    returned unchanged with a warning.
    """
    df = df.copy()
    if time_col not in df.columns:
        print(f"⚠️ No '{time_col}' column; skipping low-pass filter.")
        return df

    t = df[time_col].to_numpy(dtype=float)
    if len(t) < 10:
        return df
    dt = np.median(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        print("⚠️ Could not determine sampling rate; skipping low-pass filter.")
        return df

    fs = 1.0 / dt
    nyq = 0.5 * fs
    if cutoff >= nyq:
        print(f"⚠️ Low-pass cutoff {cutoff} Hz ≥ Nyquist {nyq:.2f} Hz "
              f"(fs≈{fs:.1f} Hz); skipping filter.")
        return df

    b, a = butter(order, cutoff / nyq, btype='low')
    padlen = 3 * max(len(a), len(b))

    if isinstance(cols, str):
        cols = [cols]
    for col in cols:
        if col not in df.columns:
            continue
        x = df[col].to_numpy(dtype=float)
        if len(x) <= padlen:
            print(f"⚠️ Trace too short to filter column '{col}'; skipping.")
            continue
        # filtfilt cannot handle NaN — interpolate transient gaps, restore after
        nan_mask = np.isnan(x)
        if nan_mask.all():
            continue
        if nan_mask.any():
            idx = np.arange(len(x))
            x = np.interp(idx, idx[~nan_mask], x[~nan_mask])
        y = filtfilt(b, a, x)
        if nan_mask.any():
            y[nan_mask] = np.nan
        df[col] = y

    print(f"🔉 Low-pass: {order}-order Butterworth @ {cutoff} Hz (fs≈{fs:.1f} Hz)")
    return df


# ---------------------------------------------------------------------------
# OLS vs IRLS reference-regression helpers
#
# The motion-correction step regresses the signal channel (465nm) on the
# isosbestic reference (405nm) and treats the residual as dF/F. `fit_linear`
# does this with ordinary least squares (OLS). `fit_irls` (added to every
# analyzer) does the same with *iteratively reweighted least squares* (a robust
# regression), which repeatedly down-weights samples that sit far from the fit —
# movement transients and large calcium events — so the fitted 405 baseline is
# less pulled around by them. These free functions are the shared math used by
# both the per-analyzer `fit_irls` methods and the `compare_fit_methods`
# diagnostic, so the numbers reported by the diagnostic match the pipeline.
# ---------------------------------------------------------------------------
def _make_robust_norm(norm: str = 'huber', c: Optional[float] = None):
    """Return the statsmodels robust M-estimator norm for IRLS.

    ``c`` is the tuning constant (cutoff, in robust-SD units). None uses the
    statsmodels defaults (HuberT t=1.345, TukeyBiweight c=4.685). Smaller ``c``
    = more aggressive outlier rejection.
    """
    key = (norm or 'huber').lower()
    if key in ('tukey', 'biweight', 'tukeybiweight'):
        return sm.robust.norms.TukeyBiweight(c) if c is not None else sm.robust.norms.TukeyBiweight()
    if key in ('huber', 'hubert', 't'):
        return sm.robust.norms.HuberT(c) if c is not None else sm.robust.norms.HuberT()
    raise ValueError(f"Unknown IRLS norm {norm!r}; use 'huber' or 'tukey'.")


def _fit_reference_regression(y, x, method: str = 'ols', norm: str = 'huber',
                              c: Optional[float] = None):
    """Regress signal ``y`` on reference ``x`` (with intercept).

    Returns ``(pred, slope, intercept)`` where ``pred`` is a numpy array of the
    fitted signal. ``method='ols'`` reproduces ``fit_linear`` exactly;
    ``method='irls'`` uses a robust ``RLM`` fit with the chosen ``norm`` and
    tuning constant ``c`` (None = statsmodels default).
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    X = sm.add_constant(x)
    if method == 'irls':
        res = sm.RLM(y, X, M=_make_robust_norm(norm, c)).fit()
    else:
        res = sm.OLS(y, X).fit()
    pred = np.asarray(res.predict(X), dtype=float)
    intercept = float(res.params[0])
    slope = float(res.params[1]) if len(res.params) > 1 else np.nan
    return pred, slope, intercept


def _compare_fits_on_df(df: pd.DataFrame, animal_id: str, irls_norm: str = 'huber',
                        irls_c: Optional[float] = None,
                        Y_sig: str = '465nm', Y_ref: str = '405nm'):
    """Fit the 465~405 regression both ways on one animal's cleaned trace.

    Returns ``(metrics, detail)``: ``metrics`` is a flat dict summarizing the two
    fits (one row of the summary table), ``detail`` holds arrays for plotting.
    ``irls_c`` is the robust tuning constant (None = statsmodels default).
    """
    y = df[Y_sig].to_numpy(dtype=float)
    x = df[Y_ref].to_numpy(dtype=float)

    ols_pred, ols_slope, ols_int = _fit_reference_regression(y, x, 'ols')
    irls_pred, irls_slope, irls_int = _fit_reference_regression(y, x, 'irls', irls_norm, irls_c)

    # dF/F computed identically to fit_linear / fit_irls
    dff_ols = (y - ols_pred) / ols_pred * 100
    dff_irls = (y - irls_pred) / irls_pred * 100

    finite = np.isfinite(dff_ols) & np.isfinite(dff_irls)
    dff_corr = (float(np.corrcoef(dff_ols[finite], dff_irls[finite])[0, 1])
                if finite.sum() > 2 else np.nan)

    ols_resid = y - ols_pred
    irls_resid = y - irls_pred

    metrics = {
        'animal': animal_id,
        'n': int(len(y)),
        'ols_slope': ols_slope,
        'irls_slope': irls_slope,
        'slope_pct_diff': ((irls_slope - ols_slope) / ols_slope * 100)
                          if ols_slope else np.nan,
        'ols_intercept': ols_int,
        'irls_intercept': irls_int,
        'dff_corr': dff_corr,
        'ols_resid_std': float(np.nanstd(ols_resid, ddof=1)),
        'irls_resid_std': float(np.nanstd(irls_resid, ddof=1)),
        'ols_dff_std': float(np.nanstd(dff_ols, ddof=1)),
        'irls_dff_std': float(np.nanstd(dff_irls, ddof=1)),
        'max_abs_dff_diff': float(np.nanmax(np.abs(dff_ols - dff_irls))),
    }
    detail = {
        'time': (df['time'].to_numpy(dtype=float)
                 if 'time' in df.columns else np.arange(len(y), dtype=float)),
        'x': x, 'y': y,
        'ols_pred': ols_pred, 'irls_pred': irls_pred,
        'dff_ols': dff_ols, 'dff_irls': dff_irls,
    }
    return metrics, detail


def _plot_fit_comparison(summary_df: pd.DataFrame, detail: dict,
                         detail_animal: str, irls_norm: str):
    """4-panel OLS-vs-IRLS diagnostic (see ``compare_fit_methods``)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0) signal-vs-reference scatter with both fit lines, for one animal
    ax = axes[0, 0]
    x, y = detail['x'], detail['y']
    order = np.argsort(x)
    ax.scatter(x, y, s=3, alpha=0.12, color='gray', rasterized=True)
    ax.plot(x[order], detail['ols_pred'][order], color='tab:blue', lw=2, label='OLS')
    ax.plot(x[order], detail['irls_pred'][order], color='tab:red', lw=2,
            label=f'IRLS ({irls_norm})')
    ax.set_xlabel('405nm (reference)')
    ax.set_ylabel('465nm (signal)')
    ax.set_title(f'Reference regression — {detail_animal}')
    ax.legend()

    # (0,1) continuous dF/F from each fit, overlaid
    ax = axes[0, 1]
    tt = detail['time']
    ax.plot(tt, detail['dff_ols'], color='tab:blue', lw=0.6, alpha=0.8, label='OLS dF/F')
    ax.plot(tt, detail['dff_irls'], color='tab:red', lw=0.6, alpha=0.8, label='IRLS dF/F')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('dF/F (%)')
    ax.set_title(f'Continuous dF/F — {detail_animal}')
    ax.legend()

    # (1,0) fit slope by animal
    animals = summary_df['animal'].tolist()
    idx = np.arange(len(animals))
    w = 0.4
    ax = axes[1, 0]
    ax.bar(idx - w / 2, summary_df['ols_slope'], width=w, color='tab:blue', label='OLS')
    ax.bar(idx + w / 2, summary_df['irls_slope'], width=w, color='tab:red', label='IRLS')
    ax.set_xticks(idx)
    ax.set_xticklabels(animals, rotation=45, ha='right')
    ax.set_ylabel('fit slope (465 ~ 405)')
    ax.set_title('Fit slope by animal')
    ax.legend()

    # (1,1) residual scale by animal (lower = tighter fit)
    ax = axes[1, 1]
    ax.bar(idx - w / 2, summary_df['ols_resid_std'], width=w, color='tab:blue', label='OLS')
    ax.bar(idx + w / 2, summary_df['irls_resid_std'], width=w, color='tab:red', label='IRLS')
    ax.set_xticks(idx)
    ax.set_xticklabels(animals, rotation=45, ha='right')
    ax.set_ylabel('residual SD (raw 465 units)')
    ax.set_title('Fit residual scale by animal')
    ax.legend()

    fig.tight_layout()
    plt.show()
    return fig


class PhotometryPreprocessingMixin:
    def __init__(self, column_mapping: Optional[Dict] = None):
        self.column_mapping = column_mapping or {
            'Time(s)': 'time',
            'AIn-1 - Dem (AOut-1)': '405nm',
            'AIn-1 - Dem (AOut-2)': '465nm',
            'DI/O-1': 'ttl'
        }
        

    def load_and_prepare_data(self, file_path: Path, animal_id: str) -> Optional[pd.DataFrame]:
        """Load and standardize a single data file"""
        try:
            df = pd.read_csv(file_path)
            df = df.rename(columns={k:v for k,v in self.column_mapping.items() if k in df.columns})
            df['animal'] = animal_id
            
            # Convert TTL to binary (1 = pulse, 0 = no pulse)
            if 'ttl' in df.columns:
                df['ttl'] = df['ttl'].round().astype(int)
                
            return df
        except Exception as e:
            print(f"Error loading {file_path.name}: {str(e)}")
            return None

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing/invalid data points"""
        for col in ['405nm', '465nm']:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].interpolate(limit=5).ffill().bfill()
        return df.dropna(subset=['405nm', '465nm'])

    def trim_ttl_pulses(self, df: pd.DataFrame, ttl_col: str = 'ttl') -> pd.DataFrame:
        """
        Trim data starting from first falling edge (1->0 transition) of TTL pulse
        and ending at last falling edge.
    
        FIXED: Now includes better handling of trailing data by checking if we're cutting
        off the last trial. Adds additional buffer if the last falling edge is too close
        to the end of the trial structure.
        """
        if ttl_col not in df.columns:
            print(f"No {ttl_col} column found - skipping TTL trimming")
            return df
        
        # Find all falling edges (1->0 transitions)
        ttl_diff = df[ttl_col].diff()
        falling_edges = df.index[ttl_diff == -1].tolist()
    
        if len(falling_edges) < 1:
            print("No falling edges found in TTL signal - skipping trimming")
            return df
        
        first_edge = falling_edges[0]
        last_edge = falling_edges[-1]
    
        # IMPORTANT FIX: Check if last_edge is cutting off trial data
        # Calculate how much data we're losing
        total_samples = len(df)
        samples_after_last_edge = total_samples - last_edge
    
        # If we have less than 10% of total data after last falling edge,
        # we might be cutting off a trial. Use a more conservative approach.
        if samples_after_last_edge < total_samples * 0.1:
            print(f"⚠️ Warning: Last falling edge at sample {last_edge} may be cutting off trial data")
            print(f"  Samples after last edge: {samples_after_last_edge} ({samples_after_last_edge/total_samples*100:.1f}% of total)")
        
            # OPTION 2: Use a more conservative trim - only trim the beginning
            print("  Using conservative trim: only trimming start, keeping all data after first edge")
            trimmed_df = df.loc[first_edge:].copy()
        
            # Reset time to start at 0
            if 'time' in trimmed_df.columns:
                trimmed_df['time'] = trimmed_df['time'] - trimmed_df['time'].iloc[0]
        
            print(f"Trimmed data from {len(df)} to {len(trimmed_df)} samples "
                  f"(first edge at {df.loc[first_edge, 'time']:.2f}s, "
                f"kept all data after first edge)")
        
            return trimmed_df.reset_index(drop=True)
    
        # Original logic with buffer
        buffer = min(100, len(df) - last_edge - 1)  # Increased buffer from 10 to 100 samples
        trimmed_df = df.loc[first_edge:last_edge + buffer].copy()
    
        # Reset time to start at 0
        if 'time' in trimmed_df.columns:
            trimmed_df['time'] = trimmed_df['time'] - trimmed_df['time'].iloc[0]
    
        print(f"Trimmed data from {len(df)} to {len(trimmed_df)} samples "
              f"(first edge at {df.loc[first_edge, 'time']:.2f}s, "
            f"last edge at {df.loc[last_edge, 'time']:.2f}s)")
    
        return trimmed_df.reset_index(drop=True)

    def align_trials_142s_with_baseline(self, photometry_df: pd.DataFrame, trial_schedule_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align trials to 142-second structure with proper pre-tone baseline.
        Includes 20s baseline before each tone onset.
        """
        # Validate inputs
        required_photo_cols = ['time', '465nm', '405nm']
        missing_photo = [c for c in required_photo_cols if c not in photometry_df.columns]
        if missing_photo:
            raise ValueError(f"Missing columns in photometry data: {missing_photo}")
    
        aligned_data = []
    
        # Process baseline separately (only once at beginning: 0-120s)
        baseline_component = trial_schedule_df[trial_schedule_df['component'] == 'baseline']
        if not baseline_component.empty:
            baseline_row = baseline_component.iloc[0]
            baseline_mask = (photometry_df['time'] >= baseline_row['start']) & \
                           (photometry_df['time'] < baseline_row['end'])
            baseline_data = photometry_df[baseline_mask].copy()
            baseline_data['Trial'] = 0
            baseline_data['trial'] = 0
            baseline_data['cs_type'] = 'Baseline'
            baseline_data['aligned_time'] = baseline_data['time'] - baseline_row['start'] - 120
            baseline_data['time_trial'] = baseline_data['aligned_time']
            baseline_data['phase'] = 'Baseline'
            aligned_data.append(baseline_data)
    
        # Process each tone component with 20s pre-tone baseline
        tone_components = trial_schedule_df[trial_schedule_df['component'].str.startswith('tone-')]
    
        print(f"🔍 Found {len(tone_components)} tone components to process")
    
        for _, tone_row in tone_components.iterrows():
            try:
                # Extract trial info with better error handling
                component_name = tone_row['component']
                print(f"Processing component: {component_name}")
            
                # More robust trial number extraction
                if 'CS+-' in component_name:
                    cs_type = 'CS+'
                    # Extract number after last dash
                    trial_str = component_name.split('-')[-1]
                elif 'CS--' in component_name:
                    cs_type = 'CS-'
                    trial_str = component_name.split('-')[-1]
                else:
                    print(f"❓ Unknown component format: {component_name}")
                    continue
            
                # Convert to integer with error handling
                try:
                    trial_num = int(trial_str)
                    print(f"  Trial {trial_num} ({cs_type})")
                except ValueError:
                    print(f"❌ Could not convert '{trial_str}' to integer for component {component_name}")
                    continue
            
                # Include 20s baseline BEFORE tone onset + 142s trial = 162s total
                trial_start = tone_row['start'] - 20  # 20s before tone
                trial_end = tone_row['start'] + 142   # 142s after tone
            
                print(f"  Time range: {trial_start:.2f}s to {trial_end:.2f}s")
            
                # Check if trial times are valid
                if trial_start >= trial_end:
                    print(f"❌ Invalid time range for trial {trial_num}")
                    continue
            
                # Check if trial times are within data bounds
                data_time_min = photometry_df['time'].min()
                data_time_max = photometry_df['time'].max()
            
                if trial_start > data_time_max or trial_end < data_time_min:
                    print(f"❌ Trial {trial_num} outside data range ({data_time_min:.2f}s to {data_time_max:.2f}s)")
                    continue
            
                # Extract data for this trial (162s duration: 20s baseline + 142s trial)
                trial_mask = (photometry_df['time'] >= trial_start) & \
                            (photometry_df['time'] < trial_end)
                trial_data = photometry_df[trial_mask].copy()
            
                if len(trial_data) == 0:
                    print(f"⏭️ No data for trial {trial_num} ({cs_type}) in range {trial_start:.2f}-{trial_end:.2f}")
                    continue
            
                print(f"  ✅ Extracted {len(trial_data)} samples for trial {trial_num}")
            
                # Add metadata
                trial_data['Trial'] = trial_num
                trial_data['trial'] = trial_num
                trial_data['cs_type'] = cs_type
                trial_data['aligned_time'] = trial_data['time'] - tone_row['start']  # 0 = tone onset
                trial_data['time_trial'] = trial_data['aligned_time']
            
                # Label phases including baseline
                conditions = []
                choices = []
            
                # Baseline period (-20 to 0s)
                conditions.append(trial_data['aligned_time'] < 0)
                choices.append('Baseline')
            
                # CS period (0-20s)
                conditions.append(trial_data['aligned_time'] < 20)
                choices.append('CS')
            
                # Trace period (20-40s)
                conditions.append(trial_data['aligned_time'] < 40)
                choices.append('Trace')
            
                # Shock period (40-42s, CS+ only)
                if cs_type == 'CS+':
                    conditions.append(trial_data['aligned_time'] < 42)
                    choices.append('Shock')
                    # ITI period (42-142s for CS+)
                    conditions.append(True)
                    choices.append('ITI')
                else:
                    # ITI period (40-142s for CS-)
                    conditions.append(True)
                    choices.append('ITI')
            
                trial_data['phase'] = np.select(conditions, choices, default='ITI')
                aligned_data.append(trial_data)
            
                print(f"  ✅ Successfully processed trial {trial_num}")
            
            except Exception as e:
                print(f"❌ Error processing {tone_row['component']}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        if not aligned_data:
            raise ValueError("❌ No trials were successfully aligned")
    
        result_df = pd.concat(aligned_data).reset_index(drop=True)
        print(f"✅ Successfully aligned {len(result_df)} total samples across all trials")
    
        return result_df

    def fit_linear(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm') -> pd.DataFrame:
        """Apply linear regression to model fluorescence data"""
        df = df.copy()

        def get_ols_preds(Y, X):
            """Get simple linear regression predictions."""
            mod = sm.OLS(Y, sm.add_constant(X)).fit()
            return mod.predict(sm.add_constant(X))

        # Apply linear regression
        Ypred = get_ols_preds(Y=df[Y_sig], X=df[Y_ref])

        # Calculate dFF
        dFF = (df[Y_sig] - Ypred) / Ypred * 100

        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def fit_irls(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm',
                 norm: str = 'huber', c: Optional[float] = None) -> pd.DataFrame:
        """Robust (IRLS) analogue of `fit_linear`.

        Regresses the signal channel on the reference channel with iteratively
        reweighted least squares (statsmodels ``RLM``) instead of OLS, so movement
        transients / large calcium events are down-weighted rather than allowed to
        tilt the fitted 405 baseline. Writes the SAME columns as `fit_linear`
        (``465nm_pred``, ``465nm_dFF``, ``465nm_dFF_zscore``) so the rest of the
        pipeline is unchanged. ``norm='huber'`` (default) or ``'tukey'``. ``c`` is
        the tuning constant / cutoff in robust-SD units (None = statsmodels default:
        Huber 1.345, Tukey 4.685); smaller = more aggressive outlier rejection.
        """
        df = df.copy()
        pred, _slope, _int = _fit_reference_regression(
            df[Y_sig], df[Y_ref], method='irls', norm=norm, c=c)
        Ypred = pd.Series(pred, index=df.index)
        dFF = (df[Y_sig] - Ypred) / Ypred * 100
        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def compare_fit_methods(self, data_dir: str, exclude_animals: Optional[List[str]] = None,
                            trim_ttl: bool = True, irls_norm: str = 'huber',
                            irls_c: Optional[float] = None,
                            detail_animal: Optional[str] = None, plot: bool = True) -> pd.DataFrame:
        """Compare OLS (`fit_linear`) vs IRLS (`fit_irls`) motion correction per animal.

        Loads each animal exactly as `process_and_plot` does (load → clean →
        optional TTL trim), fits the 465~405 regression BOTH ways, and reports how
        much the choice changes the fit and the resulting dF/F. Returns a per-animal
        summary DataFrame and, when ``plot=True``, draws a 4-panel diagnostic
        (scatter + fit lines, overlaid dF/F, slope by animal, residual scale by
        animal). Large OLS↔IRLS differences flag animals where motion or big
        transients are biasing the linear correction. This is read-only: it does
        not change what `process_and_plot` returns — use ``fit_method='irls'`` there
        to actually run the pipeline with IRLS.
        """
        exclude_animals = [a.lower() for a in (exclude_animals or [])]
        rows, details = [], {}
        for file in sorted(Path(data_dir).glob('*.csv')):
            m = re.search(r'(m\d+)', file.stem.lower())
            if m is None:
                continue
            animal_id = m[0]
            if animal_id in exclude_animals:
                continue
            df = self.load_and_prepare_data(file, animal_id)
            if df is None:
                continue
            df = self.clean_data(df)
            if trim_ttl:
                df = self.trim_ttl_pulses(df)
            metrics, detail = _compare_fits_on_df(df, animal_id, irls_norm=irls_norm, irls_c=irls_c)
            rows.append(metrics)
            details[animal_id] = detail

        if not rows:
            print("⚠️ No animals available to compare.")
            return pd.DataFrame()

        summary = pd.DataFrame(rows).sort_values('animal').reset_index(drop=True)
        print("\n📊 OLS vs IRLS reference-fit comparison")
        print(summary.to_string(index=False))
        print(f"\nMean dF/F correlation OLS↔IRLS: {summary['dff_corr'].mean():.4f}")
        resid_reduction = (1 - summary['irls_resid_std'] / summary['ols_resid_std']).mean() * 100
        print(f"Mean residual-SD reduction (IRLS vs OLS): {resid_reduction:.2f}%")

        if plot:
            da = detail_animal.lower() if detail_animal else summary['animal'].iloc[0]
            if da not in details:
                da = summary['animal'].iloc[0]
            _plot_fit_comparison(summary, details[da], da, irls_norm)

        return summary

    def trial_normalize_with_pre_tone_baseline(
        self,
        df: pd.DataFrame,
        yvar: str,
        baseline_window: tuple = (-20, 0),
        norm_methods: list = ['baseline'],
        trial_col: str = 'trial',
        time_col: str = 'time_trial'
    ) -> pd.DataFrame:
        """
        Normalize to the 20 seconds prior to each tone onset.

        Creates one column per entry in ``norm_methods``, named ``{yvar}_{method}``:

        - ``'baseline'``     : (x - baseline_mean) / baseline_std. Units are BASELINE
          SDs, not percent. Matches fiberphotopy's ``dFF_baseline_norm``.
        - ``'baseline_pct'`` : x - baseline_mean. Units are % dF/F, because ``yvar``
          is already a percent signal. Use this for "% dF/F" axes.
        - ``'zscore'``       : currently identical to ``'baseline'``.
        - ``'percent'``      : (x - baseline_mean) / baseline_mean * 100. Only valid
          when ``yvar`` is a RAW fluorescence channel; meaningless for a dF/F input.
        """
        # Validate inputs
        required_cols = [trial_col, time_col, yvar]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        if not isinstance(norm_methods, list):
            norm_methods = [norm_methods]
        
        normalized_data = {f"{yvar}_{method}": [] for method in norm_methods}
        
        for trial in df[trial_col].unique():
            trial_mask = df[trial_col] == trial
            trial_vals = df.loc[trial_mask, yvar].values
            
            # Find baseline period (20s before tone onset)
            baseline_mask = (df[trial_col] == trial) & \
                           (df[time_col] >= baseline_window[0]) & \
                           (df[time_col] < baseline_window[1])
            
            if baseline_mask.sum() == 0:
                print(f"⚠️ No baseline data found for trial {trial} in window {baseline_window}")
                # Use zeros if no baseline
                baseline_mean = 0
                baseline_std = 1
            else:
                baseline_mean = df.loc[baseline_mask, yvar].mean()
                baseline_std = df.loc[baseline_mask, yvar].std(ddof=1)
                if baseline_std == 0:
                    baseline_std = 1  # Avoid division by zero
            
            for method in norm_methods:
                if method == 'zscore':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline_pct':
                    # Baseline-corrected percent dF/F. `yvar` (465nm_dFF) is ALREADY
                    # (F - Fpred)/Fpred * 100, i.e. percent units, so the trial
                    # baseline is removed by SUBTRACTION, not division. Result is in
                    # % dF/F relative to the pre-tone baseline.
                    norm_vals = trial_vals - baseline_mean
                elif method == 'percent':
                    # Percent-of-baseline. Only valid when `yvar` is a RAW fluorescence
                    # channel (e.g. '465nm'), where baseline_mean is a large positive F0.
                    # For an already-percent dF/F input this divides by a near-zero,
                    # sign-flipping quantity - use 'baseline_pct' instead.
                    if baseline_mean != 0 and abs(baseline_mean) < 1.0:
                        print(f"⚠️ Trial {trial}: 'percent' divides by a baseline mean of "
                              f"{baseline_mean:.3f}. If '{yvar}' is already a dF/F (percent) "
                              f"signal, use norm_methods=['baseline_pct'] instead.")
                    norm_vals = ((trial_vals - baseline_mean) / baseline_mean * 100) if baseline_mean != 0 else np.zeros_like(trial_vals)
                else:
                    norm_vals = trial_vals  # Fallback
                
                normalized_data[f"{yvar}_{method}"].extend(norm_vals)
        
        for col_name, values in normalized_data.items():
            df[col_name] = values
        
        return df

    def process_and_plot(self, data_dir: str, schedule_file: str, 
                        output_dir: Optional[str] = None,
                        norm_methods: List[str] = ['baseline'],
                        signal_col: str = '465nm_dFF_baseline',
                        sigma: float = 2,
                        lowpass_cutoff: Optional[float] = None,
                        lowpass_order: int = 2,
                        trim_ttl: bool = True,
                        exclude_animals: Optional[List[str]] = None,
                        fit_method: str = 'ols',
                        irls_norm: str = 'huber',
                        irls_c: Optional[float] = None,
                        plot_title: Optional[str] = None,
                        exclude_time_window: Optional[Tuple[float, float]] = None,
                        plot_xmax: float = 142):
        """
        Complete processing and plotting pipeline with animal exclusion.

        Parameters:
        - data_dir: Directory containing data files
        - schedule_file: Excel file with trial schedule
        - output_dir: Directory to save results (optional)
        - norm_methods: List of normalization methods
        - signal_col: Column name for signal to plot
        - sigma: Plot-time Gaussian smoothing. Automatically forced to 0 when a
          low-pass filter is active (avoids double-smoothing the figures).
        - lowpass_cutoff: If set (Hz), apply a zero-phase Butterworth low-pass to
          the continuous dF/F before trial segmentation. Improves SNR (esp. peak
          measures). None (default) = off, identical to previous behavior.
          A few Hz (e.g. 2-3) keeps all real GCaMP/GRAB signal.
        - lowpass_order: Butterworth filter order (default 2).
        - trim_ttl: Whether to trim data based on TTL pulses
        - exclude_animals: List of animal IDs to exclude from analysis
        - fit_method: Motion-correction regression of 465nm on 405nm. 'ols'
          (default) = ordinary least squares (fit_linear, unchanged behavior);
          'irls' = robust iteratively-reweighted least squares (fit_irls), which
          down-weights movement transients / large events. Use compare_fit_methods()
          to see how much the two differ before switching.
        - irls_norm: Robust estimator when fit_method='irls': 'huber' (default) or
          'tukey' (more aggressive outlier rejection).
        - plot_title: If set, added as a top title (suptitle) on every plot generated afterward
        - exclude_time_window: (start, end) in seconds from CS onset, e.g. (100, 140).
          dF/F samples with start <= time_trial < end are set to NaN after fitting,
          filtering and normalization, so the returned data and every later plot or
          statistic leave them out and plots show a gap. None (default) = off.
        - plot_xmax: Where this function's plot ends, in seconds from CS onset (default
          142). Display only: the returned data and later statistics are unchanged.
        """
        # Record low-pass state so plot-time smoothing can avoid double-smoothing.
        self._lowpass_cutoff = lowpass_cutoff
        data_files = list(Path(data_dir).glob('*.csv'))
        schedule = pd.read_excel(schedule_file)

        print("📅 Schedule summary:")
        print(f"  Total components: {len(schedule)}")
        print(f"  CS+ trials: {len(schedule[schedule['component'].str.contains('CS+-')])}")
        print(f"  CS- trials: {len(schedule[schedule['component'].str.contains('CS--')])}")

        # Convert exclude_animals to lowercase for case-insensitive matching
        exclude_animals = [animal.lower() for animal in (exclude_animals or [])]
    
        print(f"🚫 Excluding animals: {exclude_animals}")

        all_data = []
        processed_animals = []
        skipped_animals = []
    
        for file in data_files:
            animal_id = re.search(r'(m\d+)', file.stem.lower())[0]
        
            # Skip excluded animals
            if animal_id in exclude_animals:
                print(f"⏭️ Skipping excluded animal: {animal_id}")
                skipped_animals.append(animal_id)
                continue
            
            print(f"🔍 Processing animal: {animal_id}")
            df = self.load_and_prepare_data(file, animal_id)
            if df is None:
                skipped_animals.append(animal_id)
                continue
            
            df = self.clean_data(df)
        
            # Apply precise TTL trimming if requested
            if trim_ttl:
                df = self.trim_ttl_pulses(df)
        
            # Apply linear regression normalization
            if fit_method == 'irls':
                df = self.fit_irls(df, Y_sig='465nm', Y_ref='405nm', norm=irls_norm, c=irls_c)
            else:
                df = self.fit_linear(df, Y_sig='465nm', Y_ref='405nm')

            # Optional low-pass on the continuous dF/F (before trial segmentation)
            if lowpass_cutoff:
                df = apply_lowpass(df, ['465nm_dFF'], cutoff=lowpass_cutoff,
                                   order=lowpass_order)
                if '465nm_dFF_zscore' in df.columns:
                    df['465nm_dFF_zscore'] = stats.zscore(
                        df['465nm_dFF'].to_numpy(), nan_policy='omit', ddof=1)

            # Use the new 142s alignment function
            aligned = self.align_trials_142s_with_baseline(df, schedule)
            if aligned.empty:
                print(f"❌ No valid trials for {animal_id}")
                skipped_animals.append(animal_id)
                continue

            # Check which trials were successfully processed
            processed_trials = aligned[aligned['trial'] != 0]['trial'].unique()
            print(f"  ✅ Successfully processed trials: {sorted(processed_trials)}")
            
            # Apply trial normalization with pre-tone baseline
            normalized = self.trial_normalize_with_pre_tone_baseline(
                aligned, 
                yvar='465nm_dFF',
                baseline_window=(-20, 0),
                norm_methods=norm_methods
            )
            all_data.append(normalized)
            processed_animals.append(animal_id)
    
        # Print processing summary
        print(f"\n📊 PROCESSING SUMMARY:")
        print(f"   ✅ Processed animals: {processed_animals}")
        print(f"   ✅ Total processed: {len(processed_animals)}")
        print(f"   ❌ Excluded/skipped: {skipped_animals}")
        print(f"   ❌ Total excluded: {len(skipped_animals)}")
    
        if not all_data:
            print("❌ No valid data processed after exclusions")
            return None
        
        combined = pd.concat(all_data).reset_index(drop=True)

        # Blank out the excluded window (NaN rather than dropping rows, so plots
        # show a gap instead of interpolating a line across it)
        if exclude_time_window is not None:
            win_start, win_end = exclude_time_window
            win_mask = (combined['trial'] != 0) & \
                       (combined['time_trial'] >= win_start) & \
                       (combined['time_trial'] < win_end)
            dff_cols = [c for c in combined.columns if c.startswith('465nm_dFF')]
            combined.loc[win_mask, dff_cols] = np.nan
            print(f"✂️ Excluded {win_start}-{win_end}s from CS onset: "
                  f"{win_mask.sum()} samples in {dff_cols}")
    
        # Save results
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            combined.to_csv(output_path / "processed_data.csv", index=False)
        
            # Save processing log
            processing_log = {
                'processed_animals': processed_animals,
                'excluded_animals': skipped_animals,
                'total_processed': len(processed_animals),
                'total_excluded': len(skipped_animals),
                'processing_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        
            log_df = pd.DataFrame([processing_log])
            log_df.to_csv(output_path / "processing_log.csv", index=False)
            print(f"💾 Results saved to: {output_path}")
    
        # Apply a shared title to every plot produced from here on.
        # Wrap plt.show once so each figure gets `plot_title` as a suptitle
        # (skips figures that already set their own suptitle).
        self.plot_title = plot_title
        if not getattr(plt.show, '_is_title_wrapper', False):
            _orig_show = plt.show
            _holder = {'analyzer': self}

            def _show_with_title(*args, **kwargs):
                title = getattr(_holder['analyzer'], 'plot_title', None)
                if title:
                    fig = plt.gcf()
                    if getattr(fig, '_suptitle', None) is None and not getattr(fig, '_skip_global_title', False):
                        # lay out the axes first, reserving top room for the title
                        try:
                            fig.tight_layout(rect=[0, 0, 1, 0.92])
                        except Exception:
                            fig.subplots_adjust(top=0.89)
                        # center the title horizontally over the plot's axes
                        # (figure-center would be off because of the y-axis label)
                        _axes = [a for a in fig.axes if a.get_visible()]
                        if _axes:
                            _x0 = min(a.get_position().x0 for a in _axes)
                            _x1 = max(a.get_position().x1 for a in _axes)
                            _xc = 0.5 * (_x0 + _x1)
                        else:
                            _xc = 0.5
                        fig.suptitle(title, x=_xc, y=0.955, fontsize=getattr(_holder['analyzer'], 'plot_title_fontsize', 14), fontweight='bold')
                return _orig_show(*args, **kwargs)

            _show_with_title._is_title_wrapper = True
            _show_with_title._holder = _holder
            plt.show = _show_with_title
        else:
            plt.show._holder['analyzer'] = self

        # Plotting
        if len(processed_animals) > 0:
            self.plot_142s_structure(combined, signal_col, sigma, xmax=plot_xmax)
        else:
            print("⚠️ No animals to plot after exclusions")

        return combined

    # ===== T-TEST PLOTS =====

    def _apply_animal_exclusions(self, df: pd.DataFrame, exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """Apply animal exclusions to DataFrame and return filtered copy"""
        if exclude_animals:
            exclude_animals = [animal.lower() for animal in exclude_animals]
            original_count = len(df['animal'].unique())
            filtered_df = df[~df['animal'].isin(exclude_animals)].copy()
            new_count = len(filtered_df['animal'].unique())
            print(f"📊 Excluded {len(exclude_animals)} animals. Animals remaining: {new_count}")
            return filtered_df
        return df.copy()

    def get_trial_by_trial_data(self, aligned_df: pd.DataFrame,
                            dff_col: str = '465nm_dFF_baseline',
                            return_raw: bool = False):
        """
        Quick method to get trial-by-trial data for further analysis.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - return_raw: If True, return raw trial data instead of metrics
    
        Returns:
        - DataFrame with trial-by-trial data
        """
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if return_raw:
            return trial_df
        else:
            # Return basic trial metrics
            basic_metrics = []
        
            for (animal, trial_num, cs_type), trial_data in trial_df.groupby(['animal', 'trial', 'cs_type']):
                basic_metrics.append({
                    'animal': animal,
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'cs_response_mean': trial_data[trial_data['time_trial'].between(0, 20)][dff_col].mean(),
                    'cs_response_max': trial_data[trial_data['time_trial'].between(0, 20)][dff_col].max(),
                    'baseline_mean': trial_data[trial_data['time_trial'].between(-20, 0)][dff_col].mean()
                })
        
            return pd.DataFrame(basic_metrics)


class ExtinctionPreprocessingMixin:
    def __init__(self, column_mapping: Optional[Dict] = None):
        self.column_mapping = column_mapping or {
            'Time(s)': 'time',
            'AIn-1 - Dem (AOut-1)': '405nm',
            'AIn-1 - Dem (AOut-2)': '465nm',
            'DI/O-1': 'ttl'
        }
        

    def load_and_prepare_data(self, file_path: Path, animal_id: str) -> Optional[pd.DataFrame]:
        """Load and standardize a single data file"""
        try:
            df = pd.read_csv(file_path)
            df = df.rename(columns={k:v for k,v in self.column_mapping.items() if k in df.columns})
            df['animal'] = animal_id
            
            # Convert TTL to binary (1 = pulse, 0 = no pulse)
            if 'ttl' in df.columns:
                df['ttl'] = df['ttl'].round().astype(int)
                
            return df
        except Exception as e:
            print(f"Error loading {file_path.name}: {str(e)}")
            return None

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing/invalid data points"""
        for col in ['405nm', '465nm']:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].interpolate(limit=5).ffill().bfill()
        return df.dropna(subset=['405nm', '465nm'])

    def trim_ttl_pulses(self, df: pd.DataFrame, ttl_col: str = 'ttl') -> pd.DataFrame:
        """
        Conservative TTL trimming that only removes data BEFORE the first TTL pulse,
        but keeps ALL data after it to preserve trial structure.
        This prevents cutting off the last trial.
        """
        if ttl_col not in df.columns:
            print(f"No {ttl_col} column found - skipping TTL trimming")
            return df
        
        # Find all falling edges (1->0 transitions)
        ttl_diff = df[ttl_col].diff()
        falling_edges = df.index[ttl_diff == -1].tolist()
    
        if len(falling_edges) < 1:
            print("No falling edges found in TTL signal - skipping trimming")
            return df
    
        # Diagnostic information
        print(f"🔍 TTL Analysis:")
        print(f"   Found {len(falling_edges)} falling edges")
    
        if 'time' in df.columns and len(falling_edges) > 0:
            first_edge_time = df.loc[falling_edges[0], 'time']
            last_edge_time = df.loc[falling_edges[-1], 'time']
            total_time = df['time'].max()
            time_after_last_edge = total_time - last_edge_time
        
            print(f"   First falling edge at: {first_edge_time:.2f}s")
            print(f"   Last falling edge at: {last_edge_time:.2f}s")
            print(f"   Total recording time: {total_time:.2f}s")
            print(f"   Time after last edge: {time_after_last_edge:.2f}s")
        
            # Check if we have enough time for a complete trial (100s)
            if time_after_last_edge < 80:  # Less than full ITI period
                print(f"   ⚠️ WARNING: Only {time_after_last_edge:.2f}s after last falling edge")
                print(f"   ⚠️ This may cut off trial (needs 80s after tone for complete ITI)")
    
        # Conservative approach: Only trim from the beginning
        # Keep ALL data after the first falling edge
        first_edge = falling_edges[0]
    
        # Only trim the beginning, keep all data after first edge
        trimmed_df = df.loc[first_edge:].copy()
    
        # Reset time to start at 0
        if 'time' in trimmed_df.columns:
            trimmed_df['time'] = trimmed_df['time'] - trimmed_df['time'].iloc[0]
    
        print(f"✅ Conservative trim applied:")
        print(f"   Original: {len(df)} samples")
        print(f"   Trimmed: {len(trimmed_df)} samples")
        print(f"   Removed {len(df) - len(trimmed_df)} samples from beginning")
        print(f"   Kept ALL data after first TTL pulse")
    
        return trimmed_df.reset_index(drop=True)

    def align_extinction_trials(self, photometry_df: pd.DataFrame, trial_schedule_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align extinction trials based on your corrected schedule structure.
        Each trial has: 20s baseline + 20s tone + 60s ITI = 100s total
        """
        print("🔄 Aligning trials based on corrected schedule structure...")
        
        # Validate inputs
        required_photo_cols = ['time', '465nm', '405nm']
        missing_photo = [c for c in required_photo_cols if c not in photometry_df.columns]
        if missing_photo:
            raise ValueError(f"Missing columns in photometry data: {missing_photo}")
        
        aligned_data = []
        
        # Process baseline separately (0-120s)
        baseline_row = trial_schedule_df[trial_schedule_df['component'] == 'baseline'].iloc[0]
        baseline_start = baseline_row['start']
        baseline_end = baseline_row['end']
        
        baseline_mask_data = (photometry_df['time'] >= baseline_start) & \
                           (photometry_df['time'] < baseline_end)
        baseline_data = photometry_df[baseline_mask_data].copy()
        baseline_data['trial'] = 0
        baseline_data['cs_type'] = 'Baseline'
        baseline_data['aligned_time'] = baseline_data['time'] - baseline_start
        baseline_data['time_trial'] = baseline_data['aligned_time']
        baseline_data['phase'] = 'Baseline'
        aligned_data.append(baseline_data)
        print(f"Baseline: {baseline_start}s to {baseline_end}s")
        
        # Process each tone component
        tone_components = trial_schedule_df[trial_schedule_df['component'].str.startswith('tone-')]
        
        print(f"Found {len(tone_components)} tone components")
        
        # Count CS types
        cs_counts = {'CS+': 0, 'CS-': 0}
        
        for _, tone_row in tone_components.iterrows():
            try:
                component_name = tone_row['component']
                tone_start = tone_row['start']
                tone_end = tone_row['end']
                
                # Extract CS type and trial number
                if 'CS+-' in component_name:
                    cs_type = 'CS+'
                    trial_num = int(component_name.split('-')[-1])
                    cs_counts['CS+'] += 1
                elif 'CS--' in component_name:
                    cs_type = 'CS-'
                    trial_num = int(component_name.split('-')[-1])
                    cs_counts['CS-'] += 1
                else:
                    print(f"⚠️ Unknown CS type in {component_name}, defaulting to CS+")
                    cs_type = 'CS+'
                    trial_num = int(component_name.split('-')[-1])
                    cs_counts['CS+'] += 1
                
                # Trial structure: 20s baseline before tone + 20s tone + 60s ITI = 100s total
                trial_start = tone_start - 20  # 20s baseline before tone
                trial_end = tone_start + 80    # 20s tone + 60s ITI = 80s after tone start
                
                # Extract data for this trial
                trial_mask = (photometry_df['time'] >= trial_start) & \
                            (photometry_df['time'] < trial_end)
                trial_data = photometry_df[trial_mask].copy()
                
                if len(trial_data) == 0:
                    print(f"⏭️ No data for trial {trial_num} ({cs_type}) at {trial_start}s-{trial_end}s")
                    continue
                
                # Add metadata
                trial_data['trial'] = trial_num
                trial_data['cs_type'] = cs_type
                trial_data['aligned_time'] = trial_data['time'] - tone_start  # 0 = tone onset
                trial_data['time_trial'] = trial_data['aligned_time']
                
                # Label phases: -20 to 0s = Baseline, 0-20s = Tone, 20-80s = ITI
                conditions = [
                    trial_data['aligned_time'] < 0,      # Baseline (-20 to 0s)
                    trial_data['aligned_time'] < 20,     # Tone (0-20s)
                    trial_data['aligned_time'] >= 20     # ITI (20-80s)
                ]
                choices = ['Baseline', 'Tone', 'ITI']
                trial_data['phase'] = np.select(conditions, choices, default='ITI')
                aligned_data.append(trial_data)
                
                print(f"Trial {trial_num} ({cs_type}): {len(trial_data)} samples, {trial_data['time_trial'].min():.1f}s to {trial_data['time_trial'].max():.1f}s")
                
            except Exception as e:
                print(f"❌ Error processing {component_name}: {str(e)}")
                continue
        
        print(f"\n📊 CS Type Summary:")
        print(f"  CS+ trials: {cs_counts['CS+']}")
        print(f"  CS- trials: {cs_counts['CS-']}")
        
        if not aligned_data:
            raise ValueError("❌ No trials were successfully aligned")
        
        result_df = pd.concat(aligned_data).reset_index(drop=True)
        print(f"✅ Aligned {len(result_df)} total data points")
        return result_df

    def fit_linear(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm') -> pd.DataFrame:
        """Apply linear regression to model fluorescence data"""
        df = df.copy()

        def get_ols_preds(Y, X):
            mod = sm.OLS(Y, sm.add_constant(X)).fit()
            return mod.predict(sm.add_constant(X))

        Ypred = get_ols_preds(Y=df[Y_sig], X=df[Y_ref])
        dFF = (df[Y_sig] - Ypred) / Ypred * 100

        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def fit_irls(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm',
                 norm: str = 'huber', c: Optional[float] = None) -> pd.DataFrame:
        """Robust (IRLS) analogue of `fit_linear`.

        Regresses the signal channel on the reference channel with iteratively
        reweighted least squares (statsmodels ``RLM``) instead of OLS, so movement
        transients / large calcium events are down-weighted rather than allowed to
        tilt the fitted 405 baseline. Writes the SAME columns as `fit_linear`
        (``465nm_pred``, ``465nm_dFF``, ``465nm_dFF_zscore``) so the rest of the
        pipeline is unchanged. ``norm='huber'`` (default) or ``'tukey'``. ``c`` is
        the tuning constant / cutoff in robust-SD units (None = statsmodels default:
        Huber 1.345, Tukey 4.685); smaller = more aggressive outlier rejection.
        """
        df = df.copy()
        pred, _slope, _int = _fit_reference_regression(
            df[Y_sig], df[Y_ref], method='irls', norm=norm, c=c)
        Ypred = pd.Series(pred, index=df.index)
        dFF = (df[Y_sig] - Ypred) / Ypred * 100
        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def compare_fit_methods(self, data_dir: str, exclude_animals: Optional[List[str]] = None,
                            trim_ttl: bool = True, irls_norm: str = 'huber',
                            irls_c: Optional[float] = None,
                            detail_animal: Optional[str] = None, plot: bool = True) -> pd.DataFrame:
        """Compare OLS (`fit_linear`) vs IRLS (`fit_irls`) motion correction per animal.

        Loads each animal exactly as `process_and_plot` does (load → clean →
        optional TTL trim), fits the 465~405 regression BOTH ways, and reports how
        much the choice changes the fit and the resulting dF/F. Returns a per-animal
        summary DataFrame and, when ``plot=True``, draws a 4-panel diagnostic. Use
        ``fit_method='irls'`` in `process_and_plot` to actually run the pipeline
        with IRLS; this method is a read-only comparison.
        """
        exclude_animals = [a.lower() for a in (exclude_animals or [])]
        rows, details = [], {}
        for file in sorted(Path(data_dir).glob('*.csv')):
            m = re.search(r'(m\d+)', file.stem.lower())
            if m is None:
                continue
            animal_id = m[0]
            if animal_id in exclude_animals:
                continue
            df = self.load_and_prepare_data(file, animal_id)
            if df is None:
                continue
            df = self.clean_data(df)
            if trim_ttl:
                df = self.trim_ttl_pulses(df)
            metrics, detail = _compare_fits_on_df(df, animal_id, irls_norm=irls_norm, irls_c=irls_c)
            rows.append(metrics)
            details[animal_id] = detail

        if not rows:
            print("⚠️ No animals available to compare.")
            return pd.DataFrame()

        summary = pd.DataFrame(rows).sort_values('animal').reset_index(drop=True)
        print("\n📊 OLS vs IRLS reference-fit comparison")
        print(summary.to_string(index=False))
        print(f"\nMean dF/F correlation OLS↔IRLS: {summary['dff_corr'].mean():.4f}")
        resid_reduction = (1 - summary['irls_resid_std'] / summary['ols_resid_std']).mean() * 100
        print(f"Mean residual-SD reduction (IRLS vs OLS): {resid_reduction:.2f}%")

        if plot:
            da = detail_animal.lower() if detail_animal else summary['animal'].iloc[0]
            if da not in details:
                da = summary['animal'].iloc[0]
            _plot_fit_comparison(summary, details[da], da, irls_norm)

        return summary

    def trial_normalize_with_pre_tone_baseline(
        self,
        df: pd.DataFrame,
        yvar: str,
        baseline_window: tuple = (-20, 0),
        norm_methods: list = ['baseline'],
        trial_col: str = 'trial',
        time_col: str = 'time_trial'
    ) -> pd.DataFrame:
        """Normalize to the 20 seconds prior to each tone onset.

        Creates one column per entry in ``norm_methods``, named ``{yvar}_{method}``:

        - ``'baseline'``     : (x - baseline_mean) / baseline_std. Units are BASELINE
          SDs, not percent. Matches fiberphotopy's ``dFF_baseline_norm``.
        - ``'baseline_pct'`` : x - baseline_mean. Units are % dF/F, because ``yvar``
          is already a percent signal. Use this for "% dF/F" axes.
        - ``'zscore'``       : currently identical to ``'baseline'``.
        - ``'percent'``      : (x - baseline_mean) / baseline_mean * 100. Only valid
          when ``yvar`` is a RAW fluorescence channel; meaningless for a dF/F input.
        """
        required_cols = [trial_col, time_col, yvar]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        if not isinstance(norm_methods, list):
            norm_methods = [norm_methods]
        
        normalized_data = {f"{yvar}_{method}": [] for method in norm_methods}
        
        for trial in df[trial_col].unique():
            trial_mask = df[trial_col] == trial
            trial_vals = df.loc[trial_mask, yvar].values
            
            baseline_mask = (df[trial_col] == trial) & \
                           (df[time_col] >= baseline_window[0]) & \
                           (df[time_col] < baseline_window[1])
            
            if baseline_mask.sum() == 0:
                baseline_mean = 0
                baseline_std = 1
            else:
                baseline_mean = df.loc[baseline_mask, yvar].mean()
                baseline_std = df.loc[baseline_mask, yvar].std(ddof=1)
                if baseline_std == 0:
                    baseline_std = 1
            
            for method in norm_methods:
                if method == 'zscore':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline_pct':
                    # Baseline-corrected percent dF/F. `yvar` (465nm_dFF) is ALREADY
                    # (F - Fpred)/Fpred * 100, i.e. percent units, so the trial
                    # baseline is removed by SUBTRACTION, not division. Result is in
                    # % dF/F relative to the pre-tone baseline.
                    norm_vals = trial_vals - baseline_mean
                elif method == 'percent':
                    # Percent-of-baseline. Only valid when `yvar` is a RAW fluorescence
                    # channel (e.g. '465nm'), where baseline_mean is a large positive F0.
                    # For an already-percent dF/F input this divides by a near-zero,
                    # sign-flipping quantity - use 'baseline_pct' instead.
                    if baseline_mean != 0 and abs(baseline_mean) < 1.0:
                        print(f"⚠️ Trial {trial}: 'percent' divides by a baseline mean of "
                              f"{baseline_mean:.3f}. If '{yvar}' is already a dF/F (percent) "
                              f"signal, use norm_methods=['baseline_pct'] instead.")
                    norm_vals = ((trial_vals - baseline_mean) / baseline_mean * 100) if baseline_mean != 0 else np.zeros_like(trial_vals)
                else:
                    norm_vals = trial_vals
                
                normalized_data[f"{yvar}_{method}"].extend(norm_vals)
        
        for col_name, values in normalized_data.items():
            df[col_name] = values
        
        return df

    def list_available_animals(self, data_dir: str) -> List[str]:
        """List all animal IDs found in the data directory"""
        data_files = list(Path(data_dir).glob('*.csv'))
        animals = []
        
        for file in data_files:
            match = re.search(r'(m\d+)', file.stem.lower())
            if match:
                animals.append(match[0])
        
        return sorted(set(animals))

    def validate_animal_exclusions(self, animals_to_exclude: List[str], available_animals: List[str]) -> Tuple[List[str], List[str]]:
        """Validate which animals to exclude and return valid/invalid lists"""
        valid_exclusions = []
        invalid_exclusions = []
        
        for animal in animals_to_exclude:
            if animal in available_animals:
                valid_exclusions.append(animal)
            else:
                invalid_exclusions.append(animal)
        
        return valid_exclusions, invalid_exclusions

    def _apply_animal_exclusions(self, df: pd.DataFrame, exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """Apply animal exclusions to DataFrame and return filtered copy"""
        if exclude_animals:
            original_count = len(df['animal'].unique())
            filtered_df = df[~df['animal'].isin(exclude_animals)].copy()
            new_count = len(filtered_df['animal'].unique())
            print(f"📊 Excluded {len(exclude_animals)} animals. Animals remaining: {new_count}")
            return filtered_df
        return df.copy()

    def get_first_cs_data(self, aligned_df: pd.DataFrame,
                        dff_col: str = '465nm_dFF_baseline',
                        exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract and return data for first CS+ and first CS- trials for statistical analysis.
        
        Returns:
        - DataFrame with first trial data for each animal and CS type
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            return pd.DataFrame()
        
        first_trial_data = []
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            # First CS+
            cs_plus_trials = animal_data[animal_data['cs_type'] == 'CS+']
            if not cs_plus_trials.empty:
                first_cs_plus = cs_plus_trials['trial'].min()
                cs_plus_trial_data = animal_data[(animal_data['cs_type'] == 'CS+') & 
                                               (animal_data['trial'] == first_cs_plus)]
                
                # Calculate summary statistics for this trial
                baseline_response = cs_plus_trial_data[cs_plus_trial_data['time_trial'].between(-20, 0)][dff_col].mean()
                tone_response = cs_plus_trial_data[cs_plus_trial_data['time_trial'].between(0, 20)][dff_col].mean()
                peak_tone_response = cs_plus_trial_data[cs_plus_trial_data['time_trial'].between(0, 20)][dff_col].max()
                
                first_trial_data.append({
                    'animal': animal,
                    'cs_type': 'CS+',
                    'trial_number': first_cs_plus,
                    'baseline_response': baseline_response,
                    'tone_response': tone_response,
                    'peak_tone_response': peak_tone_response,
                    'tone_minus_baseline': tone_response - baseline_response
                })
            
            # First CS-
            cs_minus_trials = animal_data[animal_data['cs_type'] == 'CS-']
            if not cs_minus_trials.empty:
                first_cs_minus = cs_minus_trials['trial'].min()
                cs_minus_trial_data = animal_data[(animal_data['cs_type'] == 'CS-') & 
                                                (animal_data['trial'] == first_cs_minus)]
                
                # Calculate summary statistics for this trial
                baseline_response = cs_minus_trial_data[cs_minus_trial_data['time_trial'].between(-20, 0)][dff_col].mean()
                tone_response = cs_minus_trial_data[cs_minus_trial_data['time_trial'].between(0, 20)][dff_col].mean()
                peak_tone_response = cs_minus_trial_data[cs_minus_trial_data['time_trial'].between(0, 20)][dff_col].max()
                
                first_trial_data.append({
                    'animal': animal,
                    'cs_type': 'CS-',
                    'trial_number': first_cs_minus,
                    'baseline_response': baseline_response,
                    'tone_response': tone_response,
                    'peak_tone_response': peak_tone_response,
                    'tone_minus_baseline': tone_response - baseline_response
                })
        
        return pd.DataFrame(first_trial_data)

    def process_and_plot(self, data_dir: str, schedule_file: str, 
                        output_dir: Optional[str] = None,
                        norm_methods: List[str] = ['baseline'],
                        signal_col: str = '465nm_dFF_baseline',
                        sigma: float = 2,
                        lowpass_cutoff: Optional[float] = None,
                        lowpass_order: int = 2,
                        trim_ttl: bool = True,
                        exclude_animals: Optional[List[str]] = None,
                        fit_method: str = 'ols',
                        irls_norm: str = 'huber',
                        irls_c: Optional[float] = None,
                        plot_title: Optional[str] = None,
                        plot_title_fontsize: float = 22):
        """Complete processing and plotting pipeline with animal exclusion.

        lowpass_cutoff (Hz): optional zero-phase Butterworth low-pass on the
        continuous dF/F before segmentation (None = off). Plot-time `sigma` is
        forced to 0 while a low-pass is active to avoid double-smoothing.

        fit_method: 'ols' (default, = fit_linear) or 'irls' (robust fit_irls, which
        down-weights movement transients). irls_norm: 'huber' (default) or 'tukey'.
        Use compare_fit_methods() to preview OLS vs IRLS before switching.
        """
        self._lowpass_cutoff = lowpass_cutoff
        data_files = list(Path(data_dir).glob('*.csv'))
        schedule = pd.read_excel(schedule_file)
        
        # List available animals and validate exclusions
        available_animals = self.list_available_animals(data_dir)
        print(f"🐭 Available animals: {available_animals}")
        
        if exclude_animals:
            valid_exclusions, invalid_exclusions = self.validate_animal_exclusions(exclude_animals, available_animals)
            
            if valid_exclusions:
                print(f"🚫 Excluding animals: {valid_exclusions}")
            if invalid_exclusions:
                print(f"⚠️  These animals not found in data: {invalid_exclusions}")
        
        print("📅 Schedule summary:")
        print(f"  Total components: {len(schedule)}")
        print(f"  CS+ trials: {len(schedule[schedule['component'].str.contains('CS+-')])}")
        print(f"  CS- trials: {len(schedule[schedule['component'].str.contains('CS--')])}")
        
        all_data = []
        processed_animals = []
        
        for file in data_files:
            animal_id = re.search(r'(m\d+)', file.stem.lower())[0]
            
            # Skip excluded animals
            if exclude_animals and animal_id in exclude_animals:
                print(f"🚫 Skipping excluded animal: {animal_id}")
                continue
                
            print(f"\n🐭 Processing {animal_id}...")
            
            df = self.load_and_prepare_data(file, animal_id)
            if df is None:
                continue
                
            df = self.clean_data(df)
            
            if trim_ttl:
                df = self.trim_ttl_pulses(df)
            
            if fit_method == 'irls':
                df = self.fit_irls(df, Y_sig='465nm', Y_ref='405nm', norm=irls_norm, c=irls_c)
            else:
                df = self.fit_linear(df, Y_sig='465nm', Y_ref='405nm')

            if lowpass_cutoff:
                df = apply_lowpass(df, ['465nm_dFF'], cutoff=lowpass_cutoff,
                                   order=lowpass_order)
                if '465nm_dFF_zscore' in df.columns:
                    df['465nm_dFF_zscore'] = stats.zscore(
                        df['465nm_dFF'].to_numpy(), nan_policy='omit', ddof=1)

            aligned = self.align_extinction_trials(df, schedule)
            if aligned.empty:
                print(f"No valid trials for {animal_id}")
                continue
                
            normalized = self.trial_normalize_with_pre_tone_baseline(
                aligned, 
                yvar='465nm_dFF',
                baseline_window=(-20, 0),
                norm_methods=norm_methods
            )
            all_data.append(normalized)
            processed_animals.append(animal_id)
        
        if not all_data:
            print("❌ No valid data processed after exclusions")
            return None
            
        combined = pd.concat(all_data).reset_index(drop=True)
        
        # Print processing summary
        print(f"\n✅ Processing complete:")
        print(f"   Animals processed: {processed_animals}")
        print(f"   Total animals: {len(processed_animals)}")
        if exclude_animals:
            print(f"   Animals excluded: {exclude_animals}")
        
        if output_dir:
            Path(output_dir).mkdir(exist_ok=True)
            output_file = Path(output_dir)/"extinction_processed_data.csv"
            combined.to_csv(output_file, index=False)
            print(f"💾 Data saved to: {output_file}")
        
        # Apply a shared title to every plot produced from here on.
        # Wrap plt.show once so each figure gets `plot_title` as a suptitle
        # (skips figures that already set their own suptitle).
        self.plot_title = plot_title
        self.plot_title_fontsize = plot_title_fontsize
        if not getattr(plt.show, '_is_title_wrapper', False):
            _orig_show = plt.show
            _holder = {'analyzer': self}

            def _show_with_title(*args, **kwargs):
                title = getattr(_holder['analyzer'], 'plot_title', None)
                if title:
                    fig = plt.gcf()
                    if getattr(fig, '_suptitle', None) is None and not getattr(fig, '_skip_global_title', False):
                        # lay out the axes first, reserving top room for the title
                        try:
                            fig.tight_layout(rect=[0, 0, 1, 0.92])
                        except Exception:
                            fig.subplots_adjust(top=0.89)
                        # center the title horizontally over the plot's axes
                        # (figure-center would be off because of the y-axis label)
                        _axes = [a for a in fig.axes if a.get_visible()]
                        if _axes:
                            _x0 = min(a.get_position().x0 for a in _axes)
                            _x1 = max(a.get_position().x1 for a in _axes)
                            _xc = 0.5 * (_x0 + _x1)
                        else:
                            _xc = 0.5
                        fig.suptitle(title, x=_xc, y=0.955, fontsize=getattr(_holder['analyzer'], 'plot_title_fontsize', 14), fontweight='bold')
                return _orig_show(*args, **kwargs)

            _show_with_title._is_title_wrapper = True
            _show_with_title._holder = _holder
            plt.show = _show_with_title
        else:
            plt.show._holder['analyzer'] = self

        # Plotting with exclusions
        self.plot_extinction_structure(combined, signal_col, sigma, exclude_animals=exclude_animals)
        return combined


class HabituationPreprocessingMixin:
    def __init__(self, column_mapping: Optional[Dict] = None):
        self.column_mapping = column_mapping or {
            'Time(s)': 'time',
            'AIn-1 - Dem (AOut-1)': '405nm',
            'AIn-1 - Dem (AOut-2)': '465nm',
            'DI/O-1': 'ttl'
        }
        

    def load_and_prepare_data(self, file_path: Path, animal_id: str = None) -> Optional[pd.DataFrame]:
        """Load and standardize a single data file, extracting ID and sex."""
        try:
            df = pd.read_csv(file_path)
            df = df.rename(columns={k:v for k,v in self.column_mapping.items() if k in df.columns})

            # Parse animal ID and sex from filename
            animal_id, sex = self._parse_animal_info(file_path.stem)
            df['animal'] = animal_id
            df['sex'] = sex

            # Convert TTL to binary (1 = pulse, 0 = no pulse)
            if 'ttl' in df.columns:
                df['ttl'] = df['ttl'].round().astype(int)

            return df
        except Exception as e:
            print(f"Error loading {file_path.name}: {str(e)}")
            return None

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing/invalid data points"""
        for col in ['405nm', '465nm']:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].interpolate(limit=5).ffill().bfill()
        return df.dropna(subset=['405nm', '465nm'])

    def trim_ttl_for_habituation(self, df: pd.DataFrame, ttl_col: str = 'ttl', 
                           expected_trials: int = 8) -> pd.DataFrame:
        """
        Special TTL trimming for habituation experiments (8 trials).
        Only trims the beginning, NEVER trims the end to preserve trial structure.
        """
        if ttl_col not in df.columns:
            print(f"No {ttl_col} column found - skipping TTL trimming")
            return df
    
        # First, run diagnosis
        self.diagnose_ttl_issues(df, ttl_col)
    
        # Find all falling edges (1->0 transitions)
        ttl_diff = df[ttl_col].diff()
        falling_edges = df.index[ttl_diff == -1].tolist()
    
        if len(falling_edges) < 1:
            print("No falling edges found in TTL signal - skipping trimming")
            return df
    
        print(f"\n🔍 Found {len(falling_edges)} falling edges")
        print(f"Expected: {expected_trials} trials = {expected_trials} falling edges")
    
        # For habituation, always use conservative trimming
        # Only trim the beginning, keep ALL data after first falling edge
        first_edge = falling_edges[0]
    
        # Find the minimum edge we need to keep all trials
        # If we have fewer edges than expected, there might be missing trials
        if len(falling_edges) < expected_trials:
            print(f"⚠️ Warning: Only {len(falling_edges)} falling edges found, expected {expected_trials}")
            print("This suggests some trials may be missing or TTL signal is incomplete")
    
        # Calculate how much to trim from beginning
        # We'll keep everything from the first falling edge onward
        trimmed_df = df.loc[first_edge:].copy()
    
        # Reset time to start at 0
        if 'time' in trimmed_df.columns:
            trimmed_df['time'] = trimmed_df['time'] - trimmed_df['time'].iloc[0]
    
        print(f"\n✅ Conservative TTL trimming applied:")
        print(f"  Original samples: {len(df)}")
        print(f"  Trimmed samples: {len(trimmed_df)}")
        print(f"  Trimmed {len(df) - len(trimmed_df)} samples from beginning")
        print(f"  Kept ALL data from first falling edge onward")
        print(f"  New time range: {trimmed_df['time'].min():.2f}s to {trimmed_df['time'].max():.2f}s")
    
        return trimmed_df.reset_index(drop=True)
    

    def _parse_animal_info(self, file_stem: str) -> Tuple[str, str]:
        """
        Extract animal ID (numeric) and sex from file stem.
        Examples: 'm5 female' → ('5', 'Female'), '1 F' → ('1', 'Female')
        """
        stem_lower = file_stem.lower()

        # Determine sex: explicit keywords take precedence
        sex = 'Unknown'
        if 'female' in stem_lower or ' f ' in stem_lower or stem_lower.endswith(' f'):
            sex = 'Female'
        elif 'male' in stem_lower or ' m ' in stem_lower or stem_lower.endswith(' m'):
            sex = 'Male'
        else:
            # Fallback: first character of the animal ID if it is m/f
            pass

        # Extract animal ID: first sequence of digits (with optional m/f prefix)
        match = re.search(r'([mf]?)(\d+)', stem_lower)
        if match:
            digits = match.group(2)
            animal_id = digits          # store only the numeric part
        else:
            animal_id = file_stem       # fallback

        # If sex still unknown, try to infer from the prefix (if present)
        if sex == 'Unknown' and match and match.group(1):
            prefix = match.group(1)
            sex = 'Male' if prefix == 'm' else 'Female'

        return animal_id, sex
    

    def diagnose_ttl_issues(self, df: pd.DataFrame, ttl_col: str = 'ttl'):
        """
        Diagnose TTL issues to understand why trials might be getting cut.
        """
        print("\n" + "="*60)
        print("TTL DIAGNOSIS")
        print("="*60)
    
        if ttl_col not in df.columns:
            print("❌ No TTL column found")
            return
    
        # Basic TTL statistics
        print(f"Total samples: {len(df)}")
        print(f"TTL ON samples: {(df[ttl_col] == 1).sum()} ({(df[ttl_col] == 1).mean()*100:.1f}%)")
        print(f"TTL OFF samples: {(df[ttl_col] == 0).sum()} ({(df[ttl_col] == 0).mean()*100:.1f}%)")
    
        # Find edges
        ttl_diff = df[ttl_col].diff()
        rising_edges = df.index[ttl_diff == 1].tolist()
        falling_edges = df.index[ttl_diff == -1].tolist()
    
        print(f"\nRising edges (0->1): {len(rising_edges)}")
        print(f"Falling edges (1->0): {len(falling_edges)}")
    
        if len(falling_edges) > 0:
            # Calculate time between falling edges (should be ~100s for trials)
            if 'time' in df.columns:
                print(f"\nTime between falling edges:")
                for i in range(min(5, len(falling_edges)-1)):  # Show first 5
                    time1 = df.loc[falling_edges[i], 'time']
                    time2 = df.loc[falling_edges[i+1], 'time']
                    interval = time2 - time1
                    print(f"  Edge {i+1} to {i+2}: {interval:.2f}s")
            
                # Check last edge
                last_edge_time = df.loc[falling_edges[-1], 'time']
                total_time = df['time'].max()
                time_after_last_edge = total_time - last_edge_time
                print(f"\nLast falling edge at: {last_edge_time:.2f}s")
                print(f"Time after last edge: {time_after_last_edge:.2f}s")
            
                if time_after_last_edge < 80:  # Less than full ITI
                    print(f"⚠️ WARNING: Only {time_after_last_edge:.2f}s after last falling edge")
                    print(f"⚠️ This may cut off trial 8 (needs 80s after tone)")
    

    def align_habituation_trials(self, photometry_df: pd.DataFrame, trial_schedule_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align habituation trials based on your specific component file structure.
        Each trial has: 20s baseline + 20s tone + 60s ITI = 100s total
        """
        print("🔄 Aligning trials based on component file structure...")
    
        # Validate inputs
        required_photo_cols = ['time', '465nm', '405nm']
        missing_photo = [c for c in required_photo_cols if c not in photometry_df.columns]
        if missing_photo:
            raise ValueError(f"Missing columns in photometry data: {missing_photo}")
    
        # Print data range for debugging
        print(f"📊 Data time range: {photometry_df['time'].min():.2f}s to {photometry_df['time'].max():.2f}s")
        print(f"📊 Data duration: {photometry_df['time'].max() - photometry_df['time'].min():.2f}s")
    
        aligned_data = []
    
        # Process baseline separately (0-120s)
        baseline_row = trial_schedule_df[trial_schedule_df['component'] == 'baseline'].iloc[0]
        baseline_start = baseline_row['start']
        baseline_end = baseline_row['end']
    
        baseline_mask_data = (photometry_df['time'] >= baseline_start) & \
                           (photometry_df['time'] < baseline_end)
        baseline_data = photometry_df[baseline_mask_data].copy()
        baseline_data['trial'] = 0
        baseline_data['cs_type'] = 'Baseline'
        baseline_data['aligned_time'] = baseline_data['time'] - baseline_start
        baseline_data['time_trial'] = baseline_data['aligned_time']
        baseline_data['phase'] = 'Baseline'
        aligned_data.append(baseline_data)
        print(f"Baseline: {baseline_start}s to {baseline_end}s ({len(baseline_data)} samples)")
    
        # Process each tone component
        tone_components = trial_schedule_df[trial_schedule_df['component'].str.startswith('tone-')]
    
        print(f"Found {len(tone_components)} tone components")
    
        # Count CS types
        cs_counts = {'CS+': 0, 'CS-': 0}
    
        for _, tone_row in tone_components.iterrows():
            try:
                component_name = tone_row['component']
                tone_start = tone_row['start']
                tone_end = tone_row['end']
            
                # Extract CS type and trial number from your component names
                if 'CS+-' in component_name:
                    cs_type = 'CS+'
                    # Extract trial number from names like "tone-CS+-01", "tone-CS+-2", etc.
                    trial_num = int(re.search(r'CS\+-(\d+)', component_name).group(1))
                    cs_counts['CS+'] += 1
                elif 'CS--' in component_name:
                    cs_type = 'CS-'
                    trial_num = int(re.search(r'CS--(\d+)', component_name).group(1))
                    cs_counts['CS-'] += 1
                else:
                    print(f"⚠️ Unknown CS type in {component_name}, defaulting to CS+")
                    cs_type = 'CS+'
                    trial_num = int(re.search(r'tone-.*?(\d+)', component_name).group(1))
                    cs_counts['CS+'] += 1
            
                # Trial structure: 20s baseline before tone + 20s tone + 60s ITI = 100s total
                trial_start = tone_start - 20  # 20s baseline before tone
                trial_end = tone_start + 80    # 20s tone + 60s ITI = 80s after tone start
            
                # DEBUG: Print trial timing
                print(f"\n🔍 Trial {trial_num} ({cs_type}):")
                print(f"  Tone start: {tone_start}s")
                print(f"  Trial range: {trial_start}s to {trial_end}s")
                print(f"  Data available: {photometry_df['time'].min():.2f}s to {photometry_df['time'].max():.2f}s")
            
                # Check if trial times are within data bounds
                data_time_min = photometry_df['time'].min()
                data_time_max = photometry_df['time'].max()
            
                if trial_start > data_time_max:
                    print(f"  ❌ Trial {trial_num} starts after data ends ({trial_start}s > {data_time_max}s)")
                    continue
                if trial_end < data_time_min:
                    print(f"  ❌ Trial {trial_num} ends before data starts ({trial_end}s < {data_time_min}s)")
                    continue
            
                # Check if we have enough data for the full trial
                if trial_end > data_time_max:
                    print(f"  ⚠️ Warning: Trial {trial_num} would end at {trial_end}s but data ends at {data_time_max}s")
                    print(f"  ⚠️ Data shortfall: {trial_end - data_time_max:.2f}s")
                    print(f"  ⚠️ Adjusting trial_end to {data_time_max}s")
                    trial_end = data_time_max
            
                # Extract data for this trial
                trial_mask = (photometry_df['time'] >= trial_start) & \
                            (photometry_df['time'] < trial_end)
                trial_data = photometry_df[trial_mask].copy()
            
                if len(trial_data) == 0:
                    print(f"⏭️ No data for trial {trial_num} ({cs_type}) at {trial_start}s-{trial_end}s")
                    continue
            
                # DEBUG: Check if trial has expected duration
                actual_duration = trial_data['time'].max() - trial_data['time'].min()
                expected_duration = min(100, data_time_max - trial_start)  # Adjust expectation
            
                print(f"  ✅ Extracted {len(trial_data)} samples")
                print(f"  ✅ Actual duration: {actual_duration:.2f}s")
                print(f"  ✅ Expected duration: {expected_duration:.2f}s")
            
                # Check if trial is complete
                if actual_duration < expected_duration * 0.9:  # Less than 90% of expected
                    print(f"  ⚠️ Trial {trial_num} may be incomplete (has {actual_duration:.2f}s, expected {expected_duration:.2f}s)")
            
                # Add metadata
                trial_data['trial'] = trial_num
                trial_data['cs_type'] = cs_type
                trial_data['aligned_time'] = trial_data['time'] - tone_start  # 0 = tone onset
                trial_data['time_trial'] = trial_data['aligned_time']
            
                # Label phases: -20 to 0s = Baseline, 0-20s = Tone, 20-80s = ITI
                conditions = [
                    trial_data['aligned_time'] < 0,      # Baseline (-20 to 0s)
                    trial_data['aligned_time'] < 20,     # Tone (0-20s)
                    trial_data['aligned_time'] >= 20     # ITI (20-80s)
                ]
                choices = ['Baseline', 'Tone', 'ITI']
                trial_data['phase'] = np.select(conditions, choices, default='ITI')
                aligned_data.append(trial_data)
            
                print(f"  ✅ Successfully aligned trial {trial_num}")
            
            except Exception as e:
                print(f"❌ Error processing {component_name}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
    
        print(f"\n📊 CS Type Summary:")
        print(f"  CS+ trials: {cs_counts['CS+']}")
        print(f"  CS- trials: {cs_counts['CS-']}")
    
        if not aligned_data:
            raise ValueError("❌ No trials were successfully aligned")
    
        result_df = pd.concat(aligned_data).reset_index(drop=True)
    
        # Check final trial structure
        print(f"\n📊 Final alignment summary:")
        print(f"  Total samples: {len(result_df)}")
        print(f"  Trials found: {result_df[result_df['trial'] != 0]['trial'].nunique()}")
    
        # Check trial durations
        for trial_num in sorted(result_df[result_df['trial'] != 0]['trial'].unique()):
            trial_data = result_df[result_df['trial'] == trial_num]
            cs_type = trial_data['cs_type'].iloc[0]
            duration = trial_data['time_trial'].max() - trial_data['time_trial'].min()
            print(f"  Trial {trial_num} ({cs_type}): {duration:.2f}s")

        return result_df

    def fit_linear(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm') -> pd.DataFrame:
        """Apply linear regression to model fluorescence data"""
        df = df.copy()

        def get_ols_preds(Y, X):
            mod = sm.OLS(Y, sm.add_constant(X)).fit()
            return mod.predict(sm.add_constant(X))

        Ypred = get_ols_preds(Y=df[Y_sig], X=df[Y_ref])
        dFF = (df[Y_sig] - Ypred) / Ypred * 100

        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def fit_irls(self, df: pd.DataFrame, Y_sig: str = '465nm', Y_ref: str = '405nm',
                 norm: str = 'huber', c: Optional[float] = None) -> pd.DataFrame:
        """Robust (IRLS) analogue of `fit_linear`.

        Regresses the signal channel on the reference channel with iteratively
        reweighted least squares (statsmodels ``RLM``) instead of OLS, so movement
        transients / large calcium events are down-weighted rather than allowed to
        tilt the fitted 405 baseline. Writes the SAME columns as `fit_linear`
        (``465nm_pred``, ``465nm_dFF``, ``465nm_dFF_zscore``) so the rest of the
        pipeline is unchanged. ``norm='huber'`` (default) or ``'tukey'``. ``c`` is
        the tuning constant / cutoff in robust-SD units (None = statsmodels default:
        Huber 1.345, Tukey 4.685); smaller = more aggressive outlier rejection.
        """
        df = df.copy()
        pred, _slope, _int = _fit_reference_regression(
            df[Y_sig], df[Y_ref], method='irls', norm=norm, c=c)
        Ypred = pd.Series(pred, index=df.index)
        dFF = (df[Y_sig] - Ypred) / Ypred * 100
        return df.assign(
            **{
                f"{Y_sig}_pred": Ypred,
                f"{Y_sig}_dFF": dFF,
                f"{Y_sig}_dFF_zscore": stats.zscore(dFF, ddof=1),
            }
        )

    def compare_fit_methods(self, data_dir: str, exclude_animals: Optional[List[str]] = None,
                            trim_ttl: bool = True, ttl_method: str = 'conservative',
                            irls_norm: str = 'huber', irls_c: Optional[float] = None,
                            detail_animal: Optional[str] = None,
                            plot: bool = True) -> pd.DataFrame:
        """Compare OLS (`fit_linear`) vs IRLS (`fit_irls`) motion correction per animal.

        Loads each animal exactly as `process_and_plot` does (load → clean →
        optional TTL trim), fits the 465~405 regression BOTH ways, and reports how
        much the choice changes the fit and the resulting dF/F. Returns a per-animal
        summary DataFrame and, when ``plot=True``, draws a 4-panel diagnostic. Use
        ``fit_method='irls'`` in `process_and_plot` to actually run the pipeline
        with IRLS; this method is a read-only comparison.
        """
        exclude_animals = [a.lower() for a in (exclude_animals or [])]
        rows, details = [], {}
        for file in sorted(Path(data_dir).glob('*.csv')):
            animal_id, _sex = self._parse_animal_info(file.stem)
            if animal_id in exclude_animals:
                continue
            df = self.load_and_prepare_data(file, animal_id)
            if df is None:
                continue
            df = self.clean_data(df)
            if trim_ttl:
                if ttl_method in ('diagnostic', 'conservative'):
                    df = self.trim_ttl_for_habituation(df, expected_trials=8)
                elif hasattr(self, 'trim_ttl_pulses'):
                    df = self.trim_ttl_pulses(df)
            metrics, detail = _compare_fits_on_df(df, animal_id, irls_norm=irls_norm, irls_c=irls_c)
            rows.append(metrics)
            details[animal_id] = detail

        if not rows:
            print("⚠️ No animals available to compare.")
            return pd.DataFrame()

        summary = pd.DataFrame(rows).sort_values('animal').reset_index(drop=True)
        print("\n📊 OLS vs IRLS reference-fit comparison")
        print(summary.to_string(index=False))
        print(f"\nMean dF/F correlation OLS↔IRLS: {summary['dff_corr'].mean():.4f}")
        resid_reduction = (1 - summary['irls_resid_std'] / summary['ols_resid_std']).mean() * 100
        print(f"Mean residual-SD reduction (IRLS vs OLS): {resid_reduction:.2f}%")

        if plot:
            da = detail_animal.lower() if detail_animal else summary['animal'].iloc[0]
            if da not in details:
                da = summary['animal'].iloc[0]
            _plot_fit_comparison(summary, details[da], da, irls_norm)

        return summary

    def trial_normalize_with_pre_tone_baseline(
        self,
        df: pd.DataFrame,
        yvar: str,
        baseline_window: tuple = (-20, 0),
        norm_methods: list = ['baseline'],
        trial_col: str = 'trial',
        time_col: str = 'time_trial'
    ) -> pd.DataFrame:
        """Normalize to the 20 seconds prior to each tone onset.

        Creates one column per entry in ``norm_methods``, named ``{yvar}_{method}``:

        - ``'baseline'``     : (x - baseline_mean) / baseline_std. Units are BASELINE
          SDs, not percent. Matches fiberphotopy's ``dFF_baseline_norm``.
        - ``'baseline_pct'`` : x - baseline_mean. Units are % dF/F, because ``yvar``
          is already a percent signal. Use this for "% dF/F" axes.
        - ``'zscore'``       : currently identical to ``'baseline'``.
        - ``'percent'``      : (x - baseline_mean) / baseline_mean * 100. Only valid
          when ``yvar`` is a RAW fluorescence channel; meaningless for a dF/F input.
        """
        required_cols = [trial_col, time_col, yvar]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        if not isinstance(norm_methods, list):
            norm_methods = [norm_methods]
        
        normalized_data = {f"{yvar}_{method}": [] for method in norm_methods}
        
        for trial in df[trial_col].unique():
            trial_mask = df[trial_col] == trial
            trial_vals = df.loc[trial_mask, yvar].values
            
            baseline_mask = (df[trial_col] == trial) & \
                           (df[time_col] >= baseline_window[0]) & \
                           (df[time_col] < baseline_window[1])
            
            if baseline_mask.sum() == 0:
                baseline_mean = 0
                baseline_std = 1
            else:
                baseline_mean = df.loc[baseline_mask, yvar].mean()
                baseline_std = df.loc[baseline_mask, yvar].std(ddof=1)
                if baseline_std == 0:
                    baseline_std = 1
            
            for method in norm_methods:
                if method == 'zscore':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline':
                    norm_vals = (trial_vals - baseline_mean) / baseline_std if baseline_std != 0 else np.zeros_like(trial_vals)
                elif method == 'baseline_pct':
                    # Baseline-corrected percent dF/F. `yvar` (465nm_dFF) is ALREADY
                    # (F - Fpred)/Fpred * 100, i.e. percent units, so the trial
                    # baseline is removed by SUBTRACTION, not division. Result is in
                    # % dF/F relative to the pre-tone baseline.
                    norm_vals = trial_vals - baseline_mean
                elif method == 'percent':
                    # Percent-of-baseline. Only valid when `yvar` is a RAW fluorescence
                    # channel (e.g. '465nm'), where baseline_mean is a large positive F0.
                    # For an already-percent dF/F input this divides by a near-zero,
                    # sign-flipping quantity - use 'baseline_pct' instead.
                    if baseline_mean != 0 and abs(baseline_mean) < 1.0:
                        print(f"⚠️ Trial {trial}: 'percent' divides by a baseline mean of "
                              f"{baseline_mean:.3f}. If '{yvar}' is already a dF/F (percent) "
                              f"signal, use norm_methods=['baseline_pct'] instead.")
                    norm_vals = ((trial_vals - baseline_mean) / baseline_mean * 100) if baseline_mean != 0 else np.zeros_like(trial_vals)
                else:
                    norm_vals = trial_vals
                
                normalized_data[f"{yvar}_{method}"].extend(norm_vals)
        
        for col_name, values in normalized_data.items():
            df[col_name] = values
        
        return df

    def process_and_plot(self, data_dir: str, schedule_file: str,
                    output_dir: Optional[str] = None,
                    norm_methods: List[str] = ['baseline'],
                    signal_col: str = '465nm_dFF_baseline',
                    sigma: float = 2,
                    lowpass_cutoff: Optional[float] = None,
                    lowpass_order: int = 2,
                    trim_ttl: bool = True,
                    ttl_method: str = 'conservative',
                    exclude_animals: List[str] = None,
                    ylim=None,
                    fit_method: str = 'ols',
                    irls_norm: str = 'huber',
                    irls_c: Optional[float] = None,
                    plot_title: Optional[str] = None):
        """Complete processing and plotting pipeline with animal exclusion and sex.

        lowpass_cutoff (Hz): optional zero-phase Butterworth low-pass on the
        continuous dF/F before segmentation (None = off). Plot-time `sigma` is
        forced to 0 while a low-pass is active to avoid double-smoothing.

        fit_method: 'ols' (default, = fit_linear) or 'irls' (robust fit_irls, which
        down-weights movement transients). irls_norm: 'huber' (default) or 'tukey'.
        Use compare_fit_methods() to preview OLS vs IRLS before switching.
        """
        self._lowpass_cutoff = lowpass_cutoff
        data_files = list(Path(data_dir).glob('*.csv'))
        schedule = pd.read_excel(schedule_file)

        print("📅 Schedule summary:")
        print(f"  Total components: {len(schedule)}")
        print(f"  CS+ trials: {len(schedule[schedule['component'].str.contains('CS+-')])}")
        print(f"  CS- trials: {len(schedule[schedule['component'].str.contains('CS--')])}")

        # Normalise exclude list: strip leading m/f to match numeric animal IDs
        norm_exclude = []
        if exclude_animals:
            for a in exclude_animals:
                a_str = str(a).lower()
                if a_str and a_str[0] in ('m', 'f'):
                    a_str = a_str[1:]
                norm_exclude.append(a_str)
        print(f"🚫 Excluding animals (numeric): {norm_exclude}")

        all_data = []
        processed_animals = []
        for file in data_files:
            # Parse animal ID and sex from filename
            animal_id, sex = self._parse_animal_info(file.stem)

            # Skip excluded animals
            if animal_id in norm_exclude:
                print(f"⏭️ Skipping excluded animal: {animal_id} ({file.name})")
                continue

            print(f"\n🐭 Processing {animal_id} (sex: {sex})...")
            df = self.load_and_prepare_data(file, animal_id)   # now sets animal and sex
            if df is None:
                continue

            # Manual override for sex (guarantees correct assignment)
            fn_lower = file.stem.lower()
            if 'female' in fn_lower or ' f ' in fn_lower or fn_lower.endswith(' f'):
                df['sex'] = 'Female'
            elif 'male' in fn_lower or ' m ' in fn_lower or fn_lower.endswith(' m'):
                df['sex'] = 'Male'

            df = self.clean_data(df)

            if trim_ttl:
                if ttl_method == 'diagnostic':
                    self.diagnose_ttl_issues(df)
                    df = self.trim_ttl_for_habituation(df, expected_trials=8)
                elif ttl_method == 'conservative':
                    df = self.trim_ttl_for_habituation(df, expected_trials=8)
                else:
                    # original method (not defined here; keep if exists)
                    df = self.trim_ttl_pulses(df) if hasattr(self, 'trim_ttl_pulses') else df

            if fit_method == 'irls':
                df = self.fit_irls(df, Y_sig='465nm', Y_ref='405nm', norm=irls_norm, c=irls_c)
            else:
                df = self.fit_linear(df, Y_sig='465nm', Y_ref='405nm')

            if lowpass_cutoff:
                df = apply_lowpass(df, ['465nm_dFF'], cutoff=lowpass_cutoff,
                                   order=lowpass_order)
                if '465nm_dFF_zscore' in df.columns:
                    df['465nm_dFF_zscore'] = stats.zscore(
                        df['465nm_dFF'].to_numpy(), nan_policy='omit', ddof=1)

            aligned = self.align_habituation_trials(df, schedule)
            if aligned.empty:
                print(f"No valid trials for {animal_id}")
                continue

            normalized = self.trial_normalize_with_pre_tone_baseline(
                aligned,
                yvar='465nm_dFF',
                baseline_window=(-20, 0),
                norm_methods=norm_methods
            )
            all_data.append(normalized)
            processed_animals.append(animal_id)

        if not all_data:
            print("No valid data processed")
            return None

        combined = pd.concat(all_data).reset_index(drop=True)

        if output_dir:
            Path(output_dir).mkdir(exist_ok=True)
            combined.to_csv(Path(output_dir)/"habituation_processed_data.csv", index=False)

        # Apply a shared title to every plot produced from here on.
        # Wrap plt.show once so each figure gets `plot_title` as a suptitle
        # (skips figures that already set their own suptitle).
        self.plot_title = plot_title
        if not getattr(plt.show, '_is_title_wrapper', False):
            _orig_show = plt.show
            _holder = {'analyzer': self}

            def _show_with_title(*args, **kwargs):
                title = getattr(_holder['analyzer'], 'plot_title', None)
                if title:
                    fig = plt.gcf()
                    if getattr(fig, '_suptitle', None) is None and not getattr(fig, '_skip_global_title', False):
                        # lay out the axes first, reserving top room for the title
                        try:
                            fig.tight_layout(rect=[0, 0, 1, 0.92])
                        except Exception:
                            fig.subplots_adjust(top=0.89)
                        # center the title horizontally over the plot's axes
                        # (figure-center would be off because of the y-axis label)
                        _axes = [a for a in fig.axes if a.get_visible()]
                        if _axes:
                            _x0 = min(a.get_position().x0 for a in _axes)
                            _x1 = max(a.get_position().x1 for a in _axes)
                            _xc = 0.5 * (_x0 + _x1)
                        else:
                            _xc = 0.5
                        fig.suptitle(title, x=_xc, y=0.955, fontsize=getattr(_holder['analyzer'], 'plot_title_fontsize', 14), fontweight='bold')
                return _orig_show(*args, **kwargs)

            _show_with_title._is_title_wrapper = True
            _show_with_title._holder = _holder
            plt.show = _show_with_title
        else:
            plt.show._holder['analyzer'] = self

        # Plotting (original method)
        self.plot_habituation_structure(combined, signal_col, sigma, ylim=ylim)
        return combined
    

    def _apply_animal_exclusions(self, df: pd.DataFrame, exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """Apply animal exclusions to DataFrame and return filtered copy"""
        if exclude_animals:
            exclude_animals = [animal.lower() for animal in exclude_animals]
            original_count = len(df['animal'].unique())
            filtered_df = df[~df['animal'].isin(exclude_animals)].copy()
            new_count = len(filtered_df['animal'].unique())
            print(f"📊 Excluded {len(exclude_animals)} animals. Animals remaining: {new_count}")
            return filtered_df
        return df.copy()
