"""Statistical analysis (t-tests, pre/post, trial statistics) for trace-discrimination fiber photometry.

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
from scipy.stats import ttest_rel, wilcoxon, t
import statsmodels.api as sm


class PhotometryStatsMixin:
    def compare_cs_plus_vs_minus_ttest(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      time_window: tuple = (0, 20),
                                      test_type: str = 'paired',
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True,
                                      save_path: Optional[str] = None, agg: str = 'mean',
                                      plot_title: Optional[str] = None) -> Dict:
        """
        Perform t-test comparing CS+ vs CS- CS presentations.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - time_window: Time window to analyze (seconds from CS onset)
        - test_type: 'paired' (if animals have both CS+ and CS-) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot a bar graph of results
        - save_path: Optional path to save the figure
        - plot_title: Optional title drawn above the bar graph
        
        Returns:
        - Dictionary with t-test results and summary statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data and extract CS period
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        cs_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                              (trial_data['time_trial'] < time_window[1])]
        
        if cs_data.empty:
            print(f"❌ No CS data found in time window {time_window}")
            return {}
        
        print(f"\n📊 CS+ vs CS- T-Test Analysis")
        print("=" * 50)
        print(f"Time window: {time_window[0]} to {time_window[1]}s")
        print(f"Test type: {test_type}")
        
        # Calculate mean CS response for each animal and CS type
        summary_data = []
        
        for animal in cs_data['animal'].unique():
            animal_data = cs_data[cs_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                if not cs_trials.empty:
                    # Calculate mean response across all trials for this CS type
                    mean_response = cs_trials.groupby('trial')[dff_col].agg(agg).mean()
                    
                    summary_data.append({
                        'animal': animal,
                        'cs_type': cs_type,
                        'mean_cs_response': mean_response,
                        'n_trials': cs_trials['trial'].nunique()
                    })
        
        summary_df = pd.DataFrame(summary_data)
        
        if summary_df.empty:
            print("❌ No data available for analysis")
            return {}
        
        # Pivot to wide format for paired test
        wide_df = summary_df.pivot_table(index='animal', columns='cs_type', 
                                        values='mean_cs_response', aggfunc='mean')
        
        # Handle missing data
        wide_df = wide_df.dropna()
        
        if len(wide_df) == 0:
            print("❌ No animals have both CS+ and CS- data for paired test")
            print("Falling back to independent t-test")
            test_type = 'independent'
        
        # Perform t-test
        if test_type == 'paired' and len(wide_df) > 1:
            cs_plus_values = wide_df['CS+'].dropna().values
            cs_minus_values = wide_df['CS-'].dropna().values
            
            # Paired t-test
            t_stat, p_value = stats.ttest_rel(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Paired T-Test Results:")
            print(f"  Animals with both CS types: {len(wide_df)}")
            print(f"  t({len(wide_df)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
            
        else:  # Independent t-test
            cs_plus_values = summary_df[summary_df['cs_type'] == 'CS+']['mean_cs_response'].values
            cs_minus_values = summary_df[summary_df['cs_type'] == 'CS-']['mean_cs_response'].values
            
            # Independent t-test (assuming equal variance)
            t_stat, p_value = stats.ttest_ind(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Independent T-Test Results:")
            print(f"  CS+ animals: {len(cs_plus_values)}")
            print(f"  CS- animals: {len(cs_minus_values)}")
            print(f"  t({len(cs_plus_values) + len(cs_minus_values) - 2}) = {t_stat:.3f}, p = {p_value:.4f}")
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(cs_plus_values) + np.var(cs_minus_values)) / 2)
        cohens_d = (np.mean(cs_plus_values) - np.mean(cs_minus_values)) / pooled_std if pooled_std != 0 else 0
        
        # Determine significance
        if p_value < 0.001:
            significance = "***"
        elif p_value < 0.01:
            significance = "**"
        elif p_value < 0.05:
            significance = "*"
        else:
            significance = "ns"
        
        print(f"\n📊 Summary Statistics:")
        print(f"  CS+ mean: {np.mean(cs_plus_values):.3f} ± {np.std(cs_plus_values)/np.sqrt(len(cs_plus_values)):.3f} %")
        print(f"  CS- mean: {np.mean(cs_minus_values):.3f} ± {np.std(cs_minus_values)/np.sqrt(len(cs_minus_values)):.3f} %")
        print(f"  Difference: {np.mean(cs_plus_values) - np.mean(cs_minus_values):.3f} %")
        print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
        print(f"  Significance: {significance}")
        
        # Plot results if requested
        if plot_results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_cs_comparison_bar(cs_plus_values, cs_minus_values, 
                                        p_value, significance, 
                                        time_window, save_path, metric=('Max' if agg == 'max' else 'Mean'),
                                        plot_title=plot_title)
        
        # Prepare results dictionary
        results = {
            'test_type': test_type,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significance': significance,
            'cs_plus_mean': float(np.mean(cs_plus_values)),
            'cs_plus_sem': float(np.std(cs_plus_values) / np.sqrt(len(cs_plus_values))),
            'cs_minus_mean': float(np.mean(cs_minus_values)),
            'cs_minus_sem': float(np.std(cs_minus_values) / np.sqrt(len(cs_minus_values))),
            'n_cs_plus': len(cs_plus_values),
            'n_cs_minus': len(cs_minus_values),
            'cs_plus_values': cs_plus_values.tolist(),
            'cs_minus_values': cs_minus_values.tolist(),
            'summary_df': summary_df
        }
        
        return results

    def compare_shock_period_ttest(self, aligned_df: pd.DataFrame,
                              dff_col: str = '465nm_dFF_baseline',
                              shock_window: tuple = (40, 42),
                              test_type: str = 'paired',
                              exclude_animals: Optional[List[str]] = None,
                              plot_results: bool = True,
                              save_path: Optional[str] = None,
                              plot_title: Optional[str] = None) -> Dict:
        """
        Perform t-test comparing shock period in CS+ vs equivalent period in CS- trials.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - shock_window: Time window for shock period (default: 40-42s)
        - test_type: 'paired' (if animals have both CS+ and CS-) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot a bar graph of results
        - save_path: Optional path to save the figure
        - plot_title: Optional title drawn above the bar graph
    
        Returns:
        - Dictionary with t-test results and summary statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
    
        # Filter out baseline data and extract shock/control period
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        shock_data = trial_data[(trial_data['time_trial'] >= shock_window[0]) & 
                               (trial_data['time_trial'] < shock_window[1])]
    
        if shock_data.empty:
            print(f"❌ No data found in shock window {shock_window}")
            return {}
    
        print(f"\n📊 Shock Period T-Test Analysis (CS+ vs CS- equivalent period)")
        print("=" * 70)
        print(f"Time window: {shock_window[0]} to {shock_window[1]}s")
        print(f"Test type: {test_type}")
    
        # Calculate mean shock/control response for each animal and CS type
        summary_data = []
    
        for animal in shock_data['animal'].unique():
            animal_data = shock_data[shock_data['animal'] == animal]
        
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
            
                if not cs_trials.empty:
                    # Calculate mean response across all trials for this CS type
                    mean_response = cs_trials.groupby('trial')[dff_col].mean().mean()
                
                    summary_data.append({
                        'animal': animal,
                        'cs_type': cs_type,
                        'mean_response': mean_response,
                        'n_trials': cs_trials['trial'].nunique()
                    })
    
        summary_df = pd.DataFrame(summary_data)
    
        if summary_df.empty:
            print("❌ No data available for analysis")
            return {}
    
        # Pivot to wide format for paired test
        wide_df = summary_df.pivot_table(index='animal', columns='cs_type', 
                                        values='mean_response', aggfunc='mean')
    
        # Handle missing data
        wide_df = wide_df.dropna()
    
        if len(wide_df) == 0:
            print("❌ No animals have both CS+ and CS- data for paired test")
            print("Falling back to independent t-test")
            test_type = 'independent'
    
        # Perform t-test
        if test_type == 'paired' and len(wide_df) > 1:
            cs_plus_values = wide_df['CS+'].dropna().values
            cs_minus_values = wide_df['CS-'].dropna().values
        
            # Paired t-test
            t_stat, p_value = stats.ttest_rel(cs_plus_values, cs_minus_values)
        
            print(f"\n📈 Paired T-Test Results:")
            print(f"  Animals with both CS types: {len(wide_df)}")
            print(f"  t({len(wide_df)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
        
        else:  # Independent t-test
            cs_plus_values = summary_df[summary_df['cs_type'] == 'CS+']['mean_response'].values
            cs_minus_values = summary_df[summary_df['cs_type'] == 'CS-']['mean_response'].values
        
            # Independent t-test (assuming equal variance)
            t_stat, p_value = stats.ttest_ind(cs_plus_values, cs_minus_values)
        
            print(f"\n📈 Independent T-Test Results:")
            print(f"  CS+ animals: {len(cs_plus_values)}")
            print(f"  CS- animals: {len(cs_minus_values)}")
            print(f"  t({len(cs_plus_values) + len(cs_minus_values) - 2}) = {t_stat:.3f}, p = {p_value:.4f}")
    
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(cs_plus_values) + np.var(cs_minus_values)) / 2)
        cohens_d = (np.mean(cs_plus_values) - np.mean(cs_minus_values)) / pooled_std if pooled_std != 0 else 0
    
        # Determine significance
        if p_value < 0.001:
            significance = "***"
        elif p_value < 0.01:
            significance = "**"
        elif p_value < 0.05:
            significance = "*"
        else:
            significance = "ns"
    
        print(f"\n📊 Summary Statistics:")
        print(f"  CS+ (Shock) mean: {np.mean(cs_plus_values):.3f} ± {np.std(cs_plus_values)/np.sqrt(len(cs_plus_values)):.3f} %")
        print(f"  CS- (Control) mean: {np.mean(cs_minus_values):.3f} ± {np.std(cs_minus_values)/np.sqrt(len(cs_minus_values)):.3f} %")
        print(f"  Difference: {np.mean(cs_plus_values) - np.mean(cs_minus_values):.3f} %")
        print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
        print(f"  Significance: {significance}")
    
        # Plot results if requested
        if plot_results:
            self._plot_shock_comparison_bar(cs_plus_values, cs_minus_values, 
                                           p_value, significance, 
                                           shock_window, save_path,
                                           plot_title=plot_title)
    
        # Prepare results dictionary
        results = {
            'test_type': test_type,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significance': significance,
            'cs_plus_mean': float(np.mean(cs_plus_values)),
            'cs_plus_sem': float(np.std(cs_plus_values) / np.sqrt(len(cs_plus_values))),
            'cs_minus_mean': float(np.mean(cs_minus_values)),
            'cs_minus_sem': float(np.std(cs_minus_values) / np.sqrt(len(cs_minus_values))),
            'n_cs_plus': len(cs_plus_values),
            'n_cs_minus': len(cs_minus_values),
            'cs_plus_values': cs_plus_values.tolist(),
            'cs_minus_values': cs_minus_values.tolist(),
            'summary_df': summary_df
        }
    
        return results

    def analyze_cs_comparison_by_phase(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      phases: List[str] = None,
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True) -> Dict:
            """
            Compare CS+ vs CS- responses across different trial phases.
        
            Parameters:
            - aligned_df: DataFrame with aligned trial data
            - dff_col: Column name for dFF values
            - phases: List of phases to analyze (default: Baseline, CS, Trace, Shock, ITI)
            - exclude_animals: Optional list of animals to exclude
            - plot_results: Whether to plot results
        
            Returns:
            - Dictionary with results for each phase
            """
            # Default phases for 142-second trials
            if phases is None:
                phases = ['Baseline', 'CS', 'Trace', 'Shock', 'ITI']
        
            # Apply animal exclusions
            aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
            # Filter out baseline data
            trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
            if trial_data.empty:
                print("❌ No trial data found")
                return {}
        
            print(f"\n📊 CS+ vs CS- Comparison by Phase")
            print("=" * 50)
        
            # Define time windows for each phase (for 142-second trials) with lower case keys
            phase_windows = {
                'baseline': (-20, 0),
                'cs': (0, 20),
                'trace': (20, 40),
                'shock': (40, 42),
                'iti': (42, 142)
            }
        
            results = {}
        
            for phase in phases:
                # Convert phase to lower case for case-insensitive matching
                phase_key = phase.lower()
            
                if phase_key not in phase_windows:
                    print(f"⚠️ Unknown phase: {phase}, skipping")
                    continue
            
                time_window = phase_windows[phase_key]
            
                # Filter data for this phase
                phase_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                                       (trial_data['time_trial'] < time_window[1])]
            
                if phase_data.empty:
                    print(f"  No data for {phase_key} phase")
                    continue
            
                # For shock phase, use the shock-specific method if you want a custom plot
                if phase_key == 'shock':
                    # Use the new shock comparison method
                    phase_results = self.compare_shock_period_ttest(
                        aligned_df, dff_col, time_window, 
                        test_type='paired', exclude_animals=exclude_animals,
                        plot_results=False
                    )
                else:
                    # Use the general method for other phases
                    phase_results = self.compare_cs_plus_vs_minus_ttest(
                        aligned_df, dff_col, time_window, 
                        test_type='paired', exclude_animals=exclude_animals,
                        plot_results=False
                    )
            
                results[phase] = phase_results  # Store with the original phase string (e.g., 'shock')
        
            # Plot summary if requested
            if plot_results and results:
                self._dff_col = dff_col   # lets the plot label its y-axis units
                self._plot_phase_comparison_summary(results)
        
            return results

    def get_detailed_trial_statistics(self, aligned_df: pd.DataFrame,
                                     dff_col: str = '465nm_dFF_baseline',
                                     exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract detailed statistics for each trial for further analysis.
        
        Returns:
        - DataFrame with detailed trial-by-trial statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            return pd.DataFrame()
        
        detailed_stats = []
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                for trial_num in cs_trials['trial'].unique():
                    trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                    
                    if len(trial_subset) < 10:  # Skip trials with insufficient data
                        continue
                    
                    # Calculate statistics for different time windows
                    stats_dict = {
                        'animal': animal,
                        'cs_type': cs_type,
                        'trial': trial_num,
                        'n_samples': len(trial_subset)
                    }
                    
                    # Baseline period (-20 to 0s)
                    baseline_mask = trial_subset['time_trial'].between(-20, 0)
                    if baseline_mask.sum() > 0:
                        baseline_data = trial_subset[baseline_mask][dff_col]
                        stats_dict.update({
                            'baseline_mean': baseline_data.mean(),
                            'baseline_std': baseline_data.std(),
                            'baseline_min': baseline_data.min(),
                            'baseline_max': baseline_data.max()
                        })
                    
                    # CS period (0-20s)
                    cs_mask = trial_subset['time_trial'].between(0, 20)
                    if cs_mask.sum() > 0:
                        cs_data = trial_subset[cs_mask][dff_col]
                        stats_dict.update({
                            'cs_mean': cs_data.mean(),
                            'cs_std': cs_data.std(),
                            'cs_min': cs_data.min(),
                            'cs_max': cs_data.max(),
                            'cs_auc': np.trapz(cs_data)  # Area under curve
                        })
                    
                    # Trace period (20-40s)
                    trace_mask = trial_subset['time_trial'].between(20, 40)
                    if trace_mask.sum() > 0:
                        trace_data = trial_subset[trace_mask][dff_col]
                        stats_dict.update({
                            'trace_mean': trace_data.mean(),
                            'trace_std': trace_data.std(),
                            'trace_min': trace_data.min(),
                            'trace_max': trace_data.max()
                        })
                    
                    # Shock period (40-42s, CS+ only)
                    if cs_type == 'CS+':
                        shock_mask = trial_subset['time_trial'].between(40, 42)
                        if shock_mask.sum() > 0:
                            shock_data = trial_subset[shock_mask][dff_col]
                            stats_dict.update({
                                'shock_mean': shock_data.mean(),
                                'shock_std': shock_data.std(),
                                'shock_min': shock_data.min(),
                                'shock_max': shock_data.max()
                            })
                    
                    # ITI period (42-142s)
                    iti_mask = trial_subset['time_trial'].between(42, 142)
                    if iti_mask.sum() > 0:
                        iti_data = trial_subset[iti_mask][dff_col]
                        stats_dict.update({
                            'iti_mean': iti_data.mean(),
                            'iti_std': iti_data.std(),
                            'iti_min': iti_data.min(),
                            'iti_max': iti_data.max()
                        })
                    
                    # Calculate differences
                    if 'baseline_mean' in stats_dict and 'cs_mean' in stats_dict:
                        stats_dict['cs_minus_baseline'] = stats_dict['cs_mean'] - stats_dict['baseline_mean']
                        stats_dict['normalized_cs_response'] = stats_dict['cs_minus_baseline'] / (stats_dict['baseline_std'] + 1e-6)
                    
                    detailed_stats.append(stats_dict)
        
        return pd.DataFrame(detailed_stats)

    def compare_early_vs_late_trials(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                cs_window: Tuple[float, float] = (0, 20),
                                early_trials_count: int = 3,
                                late_trials_count: int = 3,
                                test_type: str = 'paired',
                                exclude_animals: Optional[List[str]] = None,
                                plot_results: bool = True, agg: str = 'mean',
                                share_y: bool = True,
                                ylim: Optional[Tuple[float, float]] = None) -> Dict:
        """
        Compare CS responses from first three trials vs last three trials.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - cs_window: Time window for CS period (start, end) in seconds
        - early_trials_count: Number of early trials to analyze
        - late_trials_count: Number of late trials to analyze
        - test_type: 'paired' (within animal) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot the comparison
        - share_y: Put CS+ and CS- plots on a common y-axis (False = autoscale each)
        - ylim: Explicit (bottom, top) y-limits applied to every CS type

        Returns:
        - Dictionary with statistical results
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
    
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found for analysis")
            return {}
    
        # Extract CS period data
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_data = trial_df[cs_mask].copy()
    
        if cs_data.empty:
            print(f"No CS data found in window {cs_window}")
            return {}
    
        print(f"\n📊 Early vs Late Trials Comparison")
        print("=" * 50)
        print(f"Early trials: first {early_trials_count} trials")
        print(f"Late trials: last {late_trials_count} trials")
        print(f"CS window: {cs_window[0]}-{cs_window[1]}s")
    
        results = {}
    
        for cs_type in ['CS+', 'CS-']:
            cs_type_data = cs_data[cs_data['cs_type'] == cs_type]
        
            if cs_type_data.empty:
                print(f"No data for {cs_type}")
                continue
        
            animal_early_values = []
            animal_late_values = []
            animal_info = []
        
            for animal in cs_type_data['animal'].unique():
                animal_data = cs_type_data[cs_type_data['animal'] == animal]
            
                # Get unique trials for this animal and sort them
                animal_trials = sorted(animal_data['trial'].unique())
            
                if len(animal_trials) >= (early_trials_count + late_trials_count):
                    early_trials = animal_trials[:early_trials_count]
                    late_trials = animal_trials[-late_trials_count:]
                
                    # Calculate mean CS response for early trials
                    early_data = animal_data[animal_data['trial'].isin(early_trials)]
                    early_mean = early_data.groupby('trial')[dff_col].agg(agg).mean()
                
                    # Calculate mean CS response for late trials
                    late_data = animal_data[animal_data['trial'].isin(late_trials)]
                    late_mean = late_data.groupby('trial')[dff_col].agg(agg).mean()
                
                    animal_early_values.append(early_mean)
                    animal_late_values.append(late_mean)
                    animal_info.append({
                        'animal': animal,
                        'early_trials': early_trials,
                        'late_trials': late_trials,
                        'early_mean': early_mean,
                        'late_mean': late_mean,
                        'change': late_mean - early_mean
                    })
        
            if len(animal_early_values) > 1 and len(animal_late_values) > 1:
                print(f"\n{cs_type}:")
                print(f"  Animals with sufficient trials: {len(animal_early_values)}")
                print(f"  Early trials mean: {np.mean(animal_early_values):.3f} ± {np.std(animal_early_values)/np.sqrt(len(animal_early_values)):.3f}")
                print(f"  Late trials mean: {np.mean(animal_late_values):.3f} ± {np.std(animal_late_values)/np.sqrt(len(animal_late_values)):.3f}")
            
                # Perform statistical test
                if test_type == 'paired' and len(animal_early_values) == len(animal_late_values):
                    t_stat, p_value = stats.ttest_rel(animal_early_values, animal_late_values)
                    print(f"  Paired t-test: t({len(animal_early_values)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
                else:
                    t_stat, p_value = stats.ttest_ind(animal_early_values, animal_late_values)
                    print(f"  Independent t-test: t({len(animal_early_values)+len(animal_late_values)-2}) = {t_stat:.3f}, p = {p_value:.4f}")
            
                # Calculate effect size
                pooled_std = np.sqrt((np.var(animal_early_values) + np.var(animal_late_values)) / 2)
                cohens_d = (np.mean(animal_late_values) - np.mean(animal_early_values)) / pooled_std if pooled_std != 0 else 0
            
                # Determine significance
                if p_value < 0.001:
                    significance = "***"
                elif p_value < 0.01:
                    significance = "**"
                elif p_value < 0.05:
                    significance = "*"
                else:
                    significance = "ns"
            
                print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
                print(f"  Significance: {significance}")
            
                # Store results
                results[cs_type] = {
                    'test_type': test_type,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'cohens_d': cohens_d,
                    'significance': significance,
                    'early_mean': float(np.mean(animal_early_values)),
                    'early_sem': float(np.std(animal_early_values) / np.sqrt(len(animal_early_values))),
                    'late_mean': float(np.mean(animal_late_values)),
                    'late_sem': float(np.std(animal_late_values) / np.sqrt(len(animal_late_values))),
                    'n_animals': len(animal_early_values),
                    'animal_info': animal_info,
                    'agg': agg
                }
    
        # Plot results if requested
        if plot_results and results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_early_vs_late_comparison(results, share_y=share_y, ylim=ylim)
    
        return results

    def calc_pre_post(
    self,
    df: pd.DataFrame,
    event: str,
    t_pre: Tuple[float, float],
    t_post: Tuple[float, float],
    measure: str = "mean",
    yvar: str = "465nm_dFF_baseline"
) -> pd.DataFrame:
        """
        Compute the average over a defined pre and post period.

        Args:
            df (DataFrame): Pandas DataFrame to calculate pre-post event data.
            event (str): Name of event to calculate pre-post for.
            t_pre (tuple): Time points for pre-event period (start, end)
            t_post (tuple): Time points for post-event period (start, end)
            measure (str, optional): Specify metric used to calculate pre-post. Defaults to 'mean'.
            yvar (str, optional): Column name for the signal to analyze. Defaults to "465nm_dFF_baseline".

        Returns:
            DataFrame: Averaged data across the given t_pre and t_post
        """
        df = df.copy()
        df_pre = df[df["time_trial"].between(t_pre[0], t_pre[1])].reset_index(drop=True)
        df_post = df[df["time_trial"].between(t_post[0], t_post[1])].reset_index(drop=True)
    
        # add `epoch` column
        df_pre["epoch"] = f"pre-{event}"
        df_post["epoch"] = f"post-{event}"
    
        # recombine values and groupby new epoch var
        df_prepost = pd.concat([df_pre, df_post])

        if measure == "mean":
            df_prepost_groupby = (
                df_prepost.groupby(["animal", "epoch", "cs_type", "trial"])[yvar].mean().reset_index()
            )
        elif measure == "max":
            df_prepost_trial = (
                df_prepost.groupby(["animal", "time_trial", "epoch", "cs_type", "trial"])[yvar]
                .mean()
                .reset_index()
            )
            df_prepost_groupby = (
                df_prepost_trial.groupby(["animal", "epoch", "cs_type", "trial"])[yvar]
                .max()
                .reset_index()
            )

        return df_prepost_groupby

    def pre_post_stats(self, df_prepost: pd.DataFrame, yvar: str = "465nm_dFF_baseline") -> pd.DataFrame:
        """
        Compute paired t-tests for pre and post event by CS type.

        Args:
            df_prepost (DataFrame): Output of `calc_pre_post`
            yvar (str): Name of dependent variable. Defaults to "465nm_dFF_baseline".

        Returns:
            DataFrame: Statistics for each CS type
        """
        results = []
    
        for cs_type in df_prepost['cs_type'].unique():
            cs_data = df_prepost[df_prepost['cs_type'] == cs_type]
        
            # Get unique epoch names for this CS type
            epochs = cs_data['epoch'].unique()
            pre_epochs = [epoch for epoch in epochs if 'pre-' in epoch]
            post_epochs = [epoch for epoch in epochs if 'post-' in epoch]
        
            if not pre_epochs or not post_epochs:
                print(f"Warning: No pre/post epochs found for {cs_type}")
                continue
            
            pre_epoch = pre_epochs[0]
            post_epoch = post_epochs[0]
        
            # Pivot to get pre and post values for each animal/trial
            pivot_df = cs_data.pivot_table(
                index=['animal', 'trial'], 
                columns='epoch', 
                values=yvar
            ).reset_index()
        
            # Check if we have both pre and post columns
            if pre_epoch not in pivot_df.columns or post_epoch not in pivot_df.columns:
                print(f"Warning: Missing pre/post columns for {cs_type}")
                continue
        
            # Drop rows with missing pre or post values
            pivot_df = pivot_df.dropna(subset=[pre_epoch, post_epoch])
        
            if len(pivot_df) > 1:  # Need at least 2 pairs for t-test
                pre_vals = pivot_df[pre_epoch]
                post_vals = pivot_df[post_epoch]
            
                # Paired t-test
                t_stat, p_val = stats.ttest_rel(pre_vals, post_vals)
            
                # Calculate effect size (Cohen's d)
                differences = post_vals - pre_vals
                cohens_d = np.mean(differences) / np.std(differences, ddof=1) if np.std(differences, ddof=1) != 0 else 0
            
                results.append({
                    'cs_type': cs_type,
                    'n_pairs': len(pivot_df),
                    'pre_mean': pre_vals.mean(),
                    'post_mean': post_vals.mean(),
                    'mean_difference': differences.mean(),
                    't_statistic': t_stat,
                    'p_value': p_val,
                    'cohens_d': cohens_d,
                    'significant': p_val < 0.05
                })
            
                print(f"{cs_type}: {len(pivot_df)} pairs, pre: {pre_vals.mean():.3f}, post: {post_vals.mean():.3f}")
            else:
                results.append({
                    'cs_type': cs_type,
                    'n_pairs': len(pivot_df),
                    'pre_mean': np.nan,
                    'post_mean': np.nan,
                    'mean_difference': np.nan,
                    't_statistic': np.nan,
                    'p_value': np.nan,
                    'cohens_d': np.nan,
                    'significant': False
                })
                print(f"{cs_type}: Only {len(pivot_df)} pairs - insufficient for stats")
    
        return pd.DataFrame(results)

    def analyze_trial_by_trial_group_data(self, aligned_df: pd.DataFrame,
                                    dff_col: str = '465nm_dFF_baseline',
                                    analysis_windows: Dict[str, Tuple[float, float]] = None,
                                    output_dir: Optional[str] = None):
        """
        Analyze group data across every trial for CS+ and CS- conditions.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - analysis_windows: Dictionary of analysis windows with names and time ranges
        - output_dir: Directory to save results
        """
        if analysis_windows is None:
            analysis_windows = {
                'Baseline': (-20, 0),
                'CS': (0, 20),
                'Trace': (20, 40),
                'Shock': (40, 42),
                'Early_ITI': (42, 60),
                'Late_ITI': (100, 120)
            }
    
        # Remove baseline trials (trial 0)
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found for analysis")
            return None
    
        print("ANALYZING TRIAL-BY-TRIAL GROUP DATA")
        print("=" * 60)
    
        # 1. Calculate metrics for each trial and analysis window
        trial_metrics = []
    
        for (animal, trial_num, cs_type), trial_data in trial_df.groupby(['animal', 'trial', 'cs_type']):
            trial_metric = {
                'animal': animal,
                'trial': trial_num,
                'cs_type': cs_type
            }
        
            # Calculate metrics for each analysis window
            for window_name, (start, end) in analysis_windows.items():
                window_mask = (trial_data['time_trial'] >= start) & (trial_data['time_trial'] < end)
                window_data = trial_data[window_mask]
            
                if len(window_data) > 0:
                    trial_metric[f'{window_name}_mean'] = window_data[dff_col].mean()
                    trial_metric[f'{window_name}_max'] = window_data[dff_col].max()
                    trial_metric[f'{window_name}_min'] = window_data[dff_col].min()
                    trial_metric[f'{window_name}_auc'] = window_data[dff_col].sum()  # Area Under Curve
                    trial_metric[f'{window_name}_std'] = window_data[dff_col].std()
                else:
                    trial_metric[f'{window_name}_mean'] = np.nan
                    trial_metric[f'{window_name}_max'] = np.nan
                    trial_metric[f'{window_name}_min'] = np.nan
                    trial_metric[f'{window_name}_auc'] = np.nan
                    trial_metric[f'{window_name}_std'] = np.nan
        
            trial_metrics.append(trial_metric)
    
        metrics_df = pd.DataFrame(trial_metrics)
    
        # 2. Generate summary statistics
        summary_results = self._generate_trial_summary_statistics(metrics_df, analysis_windows)
    
        # 3. Create visualizations
        self._plot_trial_by_trial_analysis(metrics_df, analysis_windows, output_dir)
    
        # 4. Perform statistical comparisons
        stats_results = self._perform_trial_statistical_analysis(metrics_df, analysis_windows)
    
        # 5. Save results
        if output_dir:
            self._save_trial_analysis_results(metrics_df, summary_results, stats_results, output_dir)
    
        return {
            'metrics_df': metrics_df,
            'summary_results': summary_results,
            'stats_results': stats_results
        }

    def _generate_trial_summary_statistics(self, metrics_df: pd.DataFrame, 
                                         analysis_windows: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
        """Generate summary statistics for trial-by-trial data."""
        summary_data = []
    
        for cs_type in ['CS+', 'CS-']:
            cs_data = metrics_df[metrics_df['cs_type'] == cs_type]
        
            if cs_data.empty:
                continue
        
            for window in analysis_windows.keys():
                mean_col = f'{window}_mean'
                max_col = f'{window}_max'
                auc_col = f'{window}_auc'
            
                if mean_col in cs_data.columns:
                    # Calculate statistics across trials
                    summary_data.append({
                        'cs_type': cs_type,
                        'window': window,
                        'n_trials': len(cs_data),
                        'n_animals': cs_data['animal'].nunique(),
                        'mean_response': cs_data[mean_col].mean(),
                        'sem_response': cs_data[mean_col].sem(),
                        'max_response_mean': cs_data[max_col].mean(),
                        'max_response_sem': cs_data[max_col].sem(),
                        'auc_mean': cs_data[auc_col].mean(),
                        'auc_sem': cs_data[auc_col].sem(),
                        'trial_range': f"{cs_data['trial'].min()}-{cs_data['trial'].max()}"
                    })
    
        return pd.DataFrame(summary_data)

    def _perform_trial_statistical_analysis(self, metrics_df: pd.DataFrame,
                                        analysis_windows: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
        """Perform statistical analysis on trial-by-trial data."""
        stats_results = []
    
        # Compare CS+ vs CS- for each window
        for window in analysis_windows.keys():
            mean_col = f'{window}_mean'
        
            if mean_col not in metrics_df.columns:
                continue
        
            cs_plus_data = metrics_df[metrics_df['cs_type'] == 'CS+'][mean_col].dropna()
            cs_minus_data = metrics_df[metrics_df['cs_type'] == 'CS-'][mean_col].dropna()
        
            if len(cs_plus_data) > 1 and len(cs_minus_data) > 1:
                # Independent t-test
                t_stat, p_value = stats.ttest_ind(cs_plus_data, cs_minus_data, equal_var=False)
            
                # Calculate effect size (Cohen's d)
                mean_diff = cs_plus_data.mean() - cs_minus_data.mean()
                pooled_std = np.sqrt((cs_plus_data.std()**2 + cs_minus_data.std()**2) / 2)
                cohens_d = mean_diff / pooled_std if pooled_std != 0 else 0
            
                stats_results.append({
                    'window': window,
                    'comparison': 'CS+ vs CS-',
                    'cs_plus_mean': cs_plus_data.mean(),
                    'cs_plus_sem': cs_plus_data.sem(),
                    'cs_minus_mean': cs_minus_data.mean(),
                    'cs_minus_sem': cs_minus_data.sem(),
                    'mean_difference': mean_diff,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'cohens_d': cohens_d,
                    'n_cs_plus': len(cs_plus_data),
                    'n_cs_minus': len(cs_minus_data),
                    'significant': p_value < 0.05
                })
    
        # Analyze learning effects (early vs late trials)
        if len(metrics_df['trial'].unique()) >= 6:
            early_trials = sorted(metrics_df['trial'].unique())[:3]  # First 3 trials
            late_trials = sorted(metrics_df['trial'].unique())[-3:]  # Last 3 trials
        
            for cs_type in ['CS+', 'CS-']:
                for window in ['CS_mean', 'Trace_mean']:
                    if window not in metrics_df.columns:
                        continue
                
                    early_data = metrics_df[(metrics_df['cs_type'] == cs_type) & 
                                        (metrics_df['trial'].isin(early_trials))][window].dropna()
                    late_data = metrics_df[(metrics_df['cs_type'] == cs_type) & 
                                        (metrics_df['trial'].isin(late_trials))][window].dropna()
                
                    if len(early_data) > 1 and len(late_data) > 1:
                        t_stat, p_value = stats.ttest_ind(early_data, late_data, equal_var=False)
                    
                        mean_diff = late_data.mean() - early_data.mean()
                        pooled_std = np.sqrt((early_data.std()**2 + late_data.std()**2) / 2)
                        cohens_d = mean_diff / pooled_std if pooled_std != 0 else 0
                    
                        stats_results.append({
                            'window': window,
                            'comparison': f'Late vs Early {cs_type}',
                            'cs_plus_mean': f"Early: {early_data.mean():.3f}, Late: {late_data.mean():.3f}",
                            'cs_plus_sem': '',
                            'cs_minus_mean': '',
                            'cs_minus_sem': '',
                            'mean_difference': mean_diff,
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'cohens_d': cohens_d,
                            'n_cs_plus': len(early_data) + len(late_data),
                            'n_cs_minus': 0,
                            'significant': p_value < 0.05
                        })
    
        return pd.DataFrame(stats_results)

    def _save_trial_analysis_results(self, metrics_df: pd.DataFrame,
                                summary_results: pd.DataFrame,
                                stats_results: pd.DataFrame,
                                output_dir: str):
        """Save all trial analysis results to files."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
    
        # Save metrics data
        metrics_df.to_csv(output_path / "trial_by_trial_metrics.csv", index=False)
    
        # Save summary statistics
        summary_results.to_csv(output_path / "trial_summary_statistics.csv", index=False)
    
        # Save statistical results
        stats_results.to_csv(output_path / "trial_statistical_analysis.csv", index=False)
    
        # Create a summary report
        self._create_trial_analysis_report(metrics_df, summary_results, stats_results, output_path)
    
        print(f"Trial-by-trial analysis results saved to: {output_path}")

    def _create_trial_analysis_report(self, metrics_df: pd.DataFrame,
                                    summary_results: pd.DataFrame,
                                    stats_results: pd.DataFrame,
                                    output_path: Path):
        """Create a text summary report of the trial analysis."""
        report_path = output_path / "trial_analysis_report.txt"
    
        with open(report_path, 'w') as f:
            f.write("TRIAL-BY-TRIAL GROUP DATA ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
        
            f.write("DATASET OVERVIEW:\n")
            f.write(f"Total trials analyzed: {len(metrics_df)}\n")
            f.write(f"CS+ trials: {len(metrics_df[metrics_df['cs_type'] == 'CS+'])}\n")
            f.write(f"CS- trials: {len(metrics_df[metrics_df['cs_type'] == 'CS-'])}\n")
            f.write(f"Animals: {metrics_df['animal'].nunique()}\n")
            f.write(f"Trial range: {metrics_df['trial'].min()} to {metrics_df['trial'].max()}\n\n")
        
            f.write("KEY FINDINGS:\n")
            f.write("-" * 20 + "\n")
        
            # Add key statistical findings
            significant_results = stats_results[stats_results['significant'] == True]
            if not significant_results.empty:
                f.write("Significant differences found:\n")
                for _, result in significant_results.iterrows():
                    f.write(f"- {result['window']}: {result['comparison']} (p={result['p_value']:.4f}, d={result['cohens_d']:.3f})\n")
            else:
                f.write("No significant differences found at p < 0.05 level\n")
        
            f.write("\nSUMMARY STATISTICS:\n")
            f.write("-" * 20 + "\n")
            f.write(summary_results.to_string(index=False))
        
            f.write("\n\nSTATISTICAL ANALYSIS:\n")
            f.write("-" * 20 + "\n")
            f.write(stats_results.to_string(index=False))
    
        print(f"Analysis report saved to: {report_path}")

    def _repeated_measures_anova(self, data, dv, subject='animal', within=None, label=''):
        """Run a repeated-measures ANOVA on per-trial signal values and print it.

        Tests the within-subject factors in ``within`` (e.g. CS type and
        sequential trial). Uses pingouin if available (with Greenhouse-Geisser
        sphericity correction); otherwise falls back to statsmodels AnovaRM.
        Subjects missing any within-cell are dropped, because RM-ANOVA requires
        complete, balanced data. Returns the ANOVA results table, or None.
        """
        within = [w for w in (within or []) if w in data.columns and data[w].nunique() > 1]
        if not within:
            print("\n  [RM-ANOVA] Need a within factor with >1 level; skipped.")
            return None

        # One value per subject x within-cell
        cell = data.groupby([subject] + within, as_index=False)[dv].mean()

        # Keep only subjects with a complete (balanced) set of cells
        n_cells = 1
        for w in within:
            n_cells *= cell[w].nunique()
        counts = cell.groupby(subject)[dv].count()
        complete = counts[counts == n_cells].index
        dropped = [s for s in counts.index if s not in complete]
        cell = cell[cell[subject].isin(complete)]
        if dropped:
            print(f"\n  [RM-ANOVA] Dropped {len(dropped)} subject(s) with incomplete data: {list(dropped)}")
        if cell[subject].nunique() < 2:
            print("  [RM-ANOVA] Not enough complete subjects to run; skipped.")
            return None

        print(f"\nREPEATED-MEASURES ANOVA{(' - ' + label) if label else ''}")
        print("=" * 50)
        print(f"  DV: {dv} | subject: {subject} | within: {' x '.join(within)} | n = {cell[subject].nunique()} subjects")

        # Preferred: pingouin
        try:
            import pingouin as pg
            # correction=True always reports the Greenhouse-Geisser p-value.
            # Without it, pingouin's default correction='auto' gates the
            # correction on Mauchly's test, which is undefined (and returns
            # impossible values such as W > 1) whenever the number of subjects
            # is <= the number of within levels -- exactly the case for
            # trial-by-trial designs with few animals.
            aov = pg.rm_anova(data=cell, dv=dv, within=within, subject=subject,
                              detailed=True, effsize='np2', correction=True)
            cols = [c for c in ['Source', 'DF', 'ddof1', 'ddof2', 'F', 'p-unc', 'p-GG-corr', 'np2', 'eps'] if c in aov.columns]
            with pd.option_context('display.float_format', lambda v: f'{v:.4f}'):
                print(aov[cols].to_string(index=False))

            # Warn when the covariance matrix is singular, so the sphericity
            # diagnostics printed above cannot be trusted.
            n_sub = cell[subject].nunique()
            n_lvl = 1
            for w in within:
                n_lvl *= cell[w].nunique()
            if n_sub <= n_lvl:
                print(f"  [RM-ANOVA] WARNING: {n_sub} subjects <= {n_lvl} within-cells; "
                      "the covariance matrix is singular, so Mauchly's test is not\n"
                      "             interpretable. Use p-GG-corr, and prefer a trend "
                      "contrast or fewer levels (blocking) for the primary test.")
            return aov
        except ImportError:
            pass
        except Exception as e:
            print(f"  [RM-ANOVA] pingouin failed ({e}); trying statsmodels...")

        # Fallback: statsmodels AnovaRM (needs fully balanced data)
        try:
            from statsmodels.stats.anova import AnovaRM
            aov = AnovaRM(data=cell, depvar=dv, subject=subject, within=within).fit()
            print(aov.anova_table.to_string())
            return aov.anova_table
        except Exception as e:
            print(f"  [RM-ANOVA] Could not run (install 'pingouin' for best results). Reason: {e}")
            return None

    def _cs_effect_pvalue(self, anova):
        """Extract the CS-type main-effect p-value from an RM-ANOVA result
        (pingouin DataFrame or statsmodels AnovaRM table); None if unavailable."""
        if anova is None:
            return None
        try:
            cols = list(getattr(anova, 'columns', []))
            if 'Source' in cols:
                row = anova[anova['Source'] == 'cs_type']
                if len(row):
                    # Prefer the Greenhouse-Geisser p-value when one exists;
                    # fall back to the uncorrected value only if it does not.
                    for c in ('p-GG-corr', 'p-unc', 'p'):
                        if c in row.columns and pd.notna(row[c].iloc[0]):
                            return float(row[c].iloc[0])
            if 'cs_type' in list(getattr(anova, 'index', [])):
                for c in ('Pr > F', 'p-unc'):
                    if c in cols:
                        return float(anova.loc['cs_type', c])
        except Exception:
            return None
        return None

    def _get_trial_average_statistics(self, trial_df: pd.DataFrame, 
                                    unique_trials: List[int],
                                    dff_col: str) -> pd.DataFrame:
        """Calculate statistics for trial averages."""
        stats_data = []
    
        for trial_num in unique_trials:
            for cs_type in ['CS+', 'CS-']:
                trial_cs_data = trial_df[(trial_df['trial'] == trial_num) & 
                                    (trial_df['cs_type'] == cs_type)]
            
                if not trial_cs_data.empty:
                    # Calculate CS period response (0-20s)
                    cs_data = trial_cs_data[trial_cs_data['time_trial'].between(0, 20)]
                
                    if not cs_data.empty:
                        animals_in_trial = cs_data['animal'].nunique()
                        mean_response = cs_data.groupby('animal')[dff_col].mean().mean()
                        sem_response = cs_data.groupby('animal')[dff_col].mean().sem()
                    
                        stats_data.append({
                            'trial': trial_num,
                            'cs_type': cs_type,
                            'n_animals': animals_in_trial,
                            'mean_cs_response': mean_response,
                            'sem_cs_response': sem_response,
                            'max_response': cs_data.groupby('animal')[dff_col].max().mean(),
                            'min_response': cs_data.groupby('animal')[dff_col].min().mean()
                        })
    
        stats_df = pd.DataFrame(stats_data)
    
        # Print summary
        print("\nTRIAL AVERAGE STATISTICS:")
        print("=" * 50)
        for trial_num in unique_trials:
            trial_stats = stats_df[stats_df['trial'] == trial_num]
            if not trial_stats.empty:
                print(f"\nTrial {trial_num}:")
                for _, row in trial_stats.iterrows():
                    print(f"  {row['cs_type']}: {row['n_animals']} animals, "
                        f"CS response: {row['mean_cs_response']:.3f} ± {row['sem_cs_response']:.3f}%")
    
        return stats_df

    def analyze_cs_response_from_baseline(self, aligned_df: pd.DataFrame,
                                    baseline_window: Tuple[float, float] = (-5, 0),
                                    cs_window: Tuple[float, float] = (0, 20),
                                    dff_col: str = '465nm_dFF_baseline'):
        """Calculate CS response as change from that trial's specific baseline."""
    
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        response_data = []
        for (animal, trial_num, cs_type), trial_data in trial_df.groupby(['animal', 'trial', 'cs_type']):
            # Get baseline for THIS specific trial
            baseline_data = trial_data[trial_data['time_trial'].between(baseline_window[0], baseline_window[1])]
            baseline_mean = baseline_data[dff_col].mean() if len(baseline_data) > 0 else 0
        
            # Get CS response for THIS specific trial
            cs_data = trial_data[trial_data['time_trial'].between(cs_window[0], cs_window[1])]
            cs_mean = cs_data[dff_col].mean() if len(cs_data) > 0 else 0
        
            # Calculate change from this trial's baseline
            change_from_baseline = cs_mean - baseline_mean
        
            response_data.append({
                'animal': animal,
                'trial': trial_num,
                'cs_type': cs_type,
                'baseline': baseline_mean,
                'cs_response': cs_mean,
                'change_from_baseline': change_from_baseline
            })
    
        response_df = pd.DataFrame(response_data)
    
        # Plot the results
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        # Plot 1: Baselines
        baseline_data_to_plot = []
        for cs_type in ['CS+', 'CS-']:
            data = response_df[response_df['cs_type'] == cs_type]['baseline'].values
            if len(data) > 0:
                baseline_data_to_plot.append(data)
    
        if baseline_data_to_plot:
            bp1 = ax1.boxplot(baseline_data_to_plot, positions=[0, 1], labels=['CS+', 'CS-'], 
                            patch_artist=True, widths=0.6)
            for patch, cs_type in zip(bp1['boxes'], ['CS+', 'CS-']):
                patch.set_facecolor(colors[cs_type])
                patch.set_alpha(0.7)
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax1.set_ylabel('Baseline ΔF/F (%)')
        ax1.set_title('Pre-CS Baseline Levels')
        ax1.grid(False)
    
        # Plot 2: Raw CS responses
        cs_data_to_plot = []
        for cs_type in ['CS+', 'CS-']:
            data = response_df[response_df['cs_type'] == cs_type]['cs_response'].values
            if len(data) > 0:
                cs_data_to_plot.append(data)
    
        if cs_data_to_plot:
            bp2 = ax2.boxplot(cs_data_to_plot, positions=[0, 1], labels=['CS+', 'CS-'], 
                            patch_artist=True, widths=0.6)
            for patch, cs_type in zip(bp2['boxes'], ['CS+', 'CS-']):
                patch.set_facecolor(colors[cs_type])
                patch.set_alpha(0.7)
        ax2.set_ylabel('Raw CS Response ΔF/F (%)')
        ax2.set_title('Raw CS Responses')
        ax2.grid(False)
    
        # Plot 3: Change from baseline
        change_data_to_plot = []
        for cs_type in ['CS+', 'CS-']:
            data = response_df[response_df['cs_type'] == cs_type]['change_from_baseline'].values
            if len(data) > 0:
                change_data_to_plot.append(data)
    
        if change_data_to_plot:
            bp3 = ax3.boxplot(change_data_to_plot, positions=[0, 1], labels=['CS+', 'CS-'], 
                            patch_artist=True, widths=0.6)
            for patch, cs_type in zip(bp3['boxes'], ['CS+', 'CS-']):
                patch.set_facecolor(colors[cs_type])
                patch.set_alpha(0.7)
        ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax3.set_ylabel('Change from Baseline ΔF/F (%)')
        ax3.set_title('CS Response - Baseline')
        ax3.grid(False)
    
        plt.tight_layout()
        plt.show()
    
        # Print statistics
        print("RESPONSE ANALYSIS (Corrected for Baseline Differences):")
        print("=" * 60)
        for cs_type in ['CS+', 'CS-']:
            cs_data = response_df[response_df['cs_type'] == cs_type]
            if not cs_data.empty:
                print(f"\n{cs_type}:")
                print(f"  Baseline: {cs_data['baseline'].mean():.3f} ± {cs_data['baseline'].sem():.3f}%")
                print(f"  CS Response: {cs_data['cs_response'].mean():.3f} ± {cs_data['cs_response'].sem():.3f}%")
                print(f"  Change from baseline: {cs_data['change_from_baseline'].mean():.3f} ± {cs_data['change_from_baseline'].sem():.3f}%")
    
        # Statistical test on change scores
        cs_plus_change = response_df[response_df['cs_type'] == 'CS+']['change_from_baseline'].dropna()
        cs_minus_change = response_df[response_df['cs_type'] == 'CS-']['change_from_baseline'].dropna()
    
        if len(cs_plus_change) > 1 and len(cs_minus_change) > 1:
            t_stat, p_val = stats.ttest_ind(cs_plus_change, cs_minus_change, equal_var=False)
            print(f"\nStatistical Comparison (Change from Baseline):")
            print(f"  t = {t_stat:.3f}, p = {p_val:.4f}")
            if p_val < 0.05:
                print("  *** SIGNIFICANT DIFFERENCE ***")
            else:
                print("  No significant difference")
    
        return response_df

    def check_baseline_patterns(self, aligned_df: pd.DataFrame,
                            baseline_window: Tuple[float, float] = (-5, 0),
                            dff_col: str = '465nm_dFF_baseline'):
        """Check if baseline differences follow any pattern."""
    
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
        baseline_data = trial_df[trial_df['time_trial'].between(baseline_window[0], baseline_window[1])]
    
        # Calculate baseline by trial
        baseline_by_trial = baseline_data.groupby(['animal', 'trial', 'cs_type'])[dff_col].mean().reset_index()
    
        # Plot baseline evolution across trials
        plt.figure(figsize=(12, 5))
    
        colors = {'CS+': 'blue', 'CS-': 'red'}
    
        for cs_type in ['CS+', 'CS-']:
            cs_data = baseline_by_trial[baseline_by_trial['cs_type'] == cs_type]
            if not cs_data.empty:
                # Calculate mean ± SEM by trial
                trial_stats = cs_data.groupby('trial')[dff_col].agg(['mean', 'sem']).reset_index()
                plt.errorbar(trial_stats['trial'], trial_stats['mean'], yerr=trial_stats['sem'],
                            marker='o', color=colors[cs_type], label=cs_type, alpha=0.8, capsize=3)
    
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        plt.xlabel('Trial Number')
        plt.ylabel('Baseline ΔF/F (%)')
        plt.title('Baseline Levels by Trial and CS Type')
        plt.legend()
        plt.grid(False)
        plt.show()
    
        # Print baseline statistics by trial block
        print("BASELINE ANALYSIS BY TRIAL BLOCKS:")
        print("=" * 40)
    
        # Define trial blocks
        all_trials = sorted(baseline_by_trial['trial'].unique())
        early_trials = all_trials[:5]  # First 5 trials
        late_trials = all_trials[-5:]  # Last 5 trials
    
        for block_name, trial_nums in [('Early (1-5)', early_trials), ('Late (last 5)', late_trials)]:
            print(f"\n{block_name}:")
            block_data = baseline_by_trial[baseline_by_trial['trial'].isin(trial_nums)]
            for cs_type in ['CS+', 'CS-']:
                cs_block_data = block_data[block_data['cs_type'] == cs_type]
                if not cs_block_data.empty:
                    print(f"  {cs_type}: {cs_block_data[dff_col].mean():.3f} ± {cs_block_data[dff_col].sem():.3f}%")
    
        return baseline_by_trial

    def analyze_tone_response_stats(self, aligned_df: pd.DataFrame,
                              dff_col: str = '465nm_dFF_baseline',
                              tone_window: Tuple[float, float] = (0, 20),
                              test_type: str = 'paired',
                              alpha: float = 0.05):
        """
        Perform statistical comparison of average and max F/F during tone period
        between CS+ and CS- conditions.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - tone_window: Time window for tone period (start, end) in seconds
        - test_type: 'paired' for paired t-test or 'independent' for independent t-test
        - alpha: Significance level
    
        Returns:
        - Dictionary with statistical results
        """
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found for analysis")
            return None
    
        # Extract tone period data
        tone_mask = (trial_df['time_trial'] >= tone_window[0]) & (trial_df['time_trial'] < tone_window[1])
        tone_data = trial_df[tone_mask].copy()
    
        if tone_data.empty:
            print(f"No data found in tone window {tone_window}")
            return None
    
        # Calculate average and max signal for each trial
        trial_stats = []
    
        for (animal, trial_num, cs_type), trial_tone_data in tone_data.groupby(['animal', 'trial', 'cs_type']):
            if len(trial_tone_data) > 0:
                trial_stats.append({
                    'animal': animal,
                    'trial': trial_num,
                    'cs_type': cs_type,
                    'tone_mean': trial_tone_data[dff_col].mean(),
                    'tone_max': trial_tone_data[dff_col].max(),
                    'tone_auc': trial_tone_data[dff_col].sum(),  # Area under curve
                    'tone_std': trial_tone_data[dff_col].std()
                })
    
        if not trial_stats:
            print("No tone period data calculated")
            return None
    
        stats_df = pd.DataFrame(trial_stats)
    
        # Prepare data for statistical tests
        results = {
            'test_type': test_type,
            'tone_window': tone_window,
            'alpha': alpha,
            'n_trials_cs_plus': len(stats_df[stats_df['cs_type'] == 'CS+']),
            'n_trials_cs_minus': len(stats_df[stats_df['cs_type'] == 'CS-']),
            'n_animals_cs_plus': stats_df[stats_df['cs_type'] == 'CS+']['animal'].nunique(),
            'n_animals_cs_minus': stats_df[stats_df['cs_type'] == 'CS-']['animal'].nunique()
        }
    
        if test_type == 'paired':
            # For paired test, we need to match trials by animal
            animal_stats = stats_df.groupby(['animal', 'cs_type']).agg({
                'tone_mean': 'mean',
                'tone_max': 'mean',
                'tone_auc': 'mean'
            }).reset_index()
        
            # Pivot to get CS+ and CS- values for each animal
            animal_pivot = animal_stats.pivot(index='animal', columns='cs_type', 
                                            values=['tone_mean', 'tone_max'])
        
            # Extract paired data - FIXED: Handle missing columns gracefully
            cs_plus_mean_paired = animal_pivot.get(('tone_mean', 'CS+'), pd.Series(dtype=float)).dropna()
            cs_minus_mean_paired = animal_pivot.get(('tone_mean', 'CS-'), pd.Series(dtype=float)).dropna()
            cs_plus_max_paired = animal_pivot.get(('tone_max', 'CS+'), pd.Series(dtype=float)).dropna()
            cs_minus_max_paired = animal_pivot.get(('tone_max', 'CS-'), pd.Series(dtype=float)).dropna()
        
            # FIXED: Convert sets to lists for pandas indexing
            common_animals_mean = list(set(cs_plus_mean_paired.index) & set(cs_minus_mean_paired.index))
            common_animals_max = list(set(cs_plus_max_paired.index) & set(cs_minus_max_paired.index))
        
            if len(common_animals_mean) > 1 and len(common_animals_max) > 1:
                # Use the intersection of both
                common_animals = list(set(common_animals_mean) & set(common_animals_max))
            
                if len(common_animals) > 1:
                    # FIXED: Use list for indexing
                    cs_plus_mean_paired = cs_plus_mean_paired.loc[common_animals]
                    cs_minus_mean_paired = cs_minus_mean_paired.loc[common_animals]
                    cs_plus_max_paired = cs_plus_max_paired.loc[common_animals]
                    cs_minus_max_paired = cs_minus_max_paired.loc[common_animals]
                
                    # Paired t-test for mean response
                    t_stat_mean, p_value_mean = ttest_rel(cs_plus_mean_paired.values, cs_minus_mean_paired.values)
                    # Wilcoxon signed-rank test for mean response
                    try:
                        wilcoxon_stat_mean, wilcoxon_p_mean = wilcoxon(cs_plus_mean_paired.values, cs_minus_mean_paired.values)
                    except:
                        wilcoxon_stat_mean, wilcoxon_p_mean = np.nan, np.nan
                
                    # Paired t-test for max response
                    t_stat_max, p_value_max = ttest_rel(cs_plus_max_paired.values, cs_minus_max_paired.values)
                    # Wilcoxon signed-rank test for max response
                    try:
                        wilcoxon_stat_max, wilcoxon_p_max = wilcoxon(cs_plus_max_paired.values, cs_minus_max_paired.values)
                    except:
                        wilcoxon_stat_max, wilcoxon_p_max = np.nan, np.nan
                
                    results.update({
                        'mean_tone_response': {
                            'cs_plus_mean': cs_plus_mean_paired.mean(),
                            'cs_plus_sem': cs_plus_mean_paired.sem(),
                            'cs_minus_mean': cs_minus_mean_paired.mean(),
                            'cs_minus_sem': cs_minus_mean_paired.sem(),
                            'mean_difference': cs_plus_mean_paired.mean() - cs_minus_mean_paired.mean(),
                            't_statistic': t_stat_mean,
                            'p_value': p_value_mean,
                            'wilcoxon_statistic': wilcoxon_stat_mean,
                            'wilcoxon_p_value': wilcoxon_p_mean,
                            'significant': p_value_mean < alpha,
                            'n_pairs': len(common_animals)
                        },
                        'max_tone_response': {
                            'cs_plus_mean': cs_plus_max_paired.mean(),
                            'cs_plus_sem': cs_plus_max_paired.sem(),
                            'cs_minus_mean': cs_minus_max_paired.mean(),
                            'cs_minus_sem': cs_minus_max_paired.sem(),
                            'mean_difference': cs_plus_max_paired.mean() - cs_minus_max_paired.mean(),
                            't_statistic': t_stat_max,
                            'p_value': p_value_max,
                            'wilcoxon_statistic': wilcoxon_stat_max,
                            'wilcoxon_p_value': wilcoxon_p_max,
                            'significant': p_value_max < alpha,
                            'n_pairs': len(common_animals)
                        }
                    })
                else:
                    print("Insufficient common animals for paired analysis")
                    return None
            else:
                print("Insufficient paired data for statistical tests")
                return None
            
        else:  # independent test
            cs_plus_mean = stats_df[stats_df['cs_type'] == 'CS+']['tone_mean'].values
            cs_minus_mean = stats_df[stats_df['cs_type'] == 'CS-']['tone_mean'].values
            cs_plus_max = stats_df[stats_df['cs_type'] == 'CS+']['tone_max'].values
            cs_minus_max = stats_df[stats_df['cs_type'] == 'CS-']['tone_max'].values
        
            if len(cs_plus_mean) > 1 and len(cs_minus_mean) > 1:
                # Independent t-test for mean response
                t_stat_mean, p_value_mean = ttest_ind(cs_plus_mean, cs_minus_mean, equal_var=False)
                # Mann-Whitney U test for mean response
                try:
                    mw_stat_mean, mw_p_mean = stats.mannwhitneyu(cs_plus_mean, cs_minus_mean)
                except:
                    mw_stat_mean, mw_p_mean = np.nan, np.nan
            
                # Independent t-test for max response
                t_stat_max, p_value_max = ttest_ind(cs_plus_max, cs_minus_max, equal_var=False)
                # Mann-Whitney U test for max response
                try:
                    mw_stat_max, mw_p_max = stats.mannwhitneyu(cs_plus_max, cs_minus_max)
                except:
                    mw_stat_max, mw_p_max = np.nan, np.nan
            
                results.update({
                    'mean_tone_response': {
                        'cs_plus_mean': cs_plus_mean.mean(),
                        'cs_plus_sem': stats.sem(cs_plus_mean),
                        'cs_minus_mean': cs_minus_mean.mean(),
                        'cs_minus_sem': stats.sem(cs_minus_mean),
                        'mean_difference': cs_plus_mean.mean() - cs_minus_mean.mean(),
                        't_statistic': t_stat_mean,
                        'p_value': p_value_mean,
                        'mann_whitney_statistic': mw_stat_mean,
                        'mann_whitney_p_value': mw_p_mean,
                        'significant': p_value_mean < alpha,
                        'n_cs_plus': len(cs_plus_mean),
                        'n_cs_minus': len(cs_minus_mean)
                    },
                    'max_tone_response': {
                        'cs_plus_mean': cs_plus_max.mean(),
                        'cs_plus_sem': stats.sem(cs_plus_max),
                        'cs_minus_mean': cs_minus_max.mean(),
                        'cs_minus_sem': stats.sem(cs_minus_max),
                        'mean_difference': cs_plus_max.mean() - cs_minus_max.mean(),
                        't_statistic': t_stat_max,
                        'p_value': p_value_max,
                        'mann_whitney_statistic': mw_stat_max,
                        'mann_whitney_p_value': mw_p_max,
                        'significant': p_value_max < alpha,
                        'n_cs_plus': len(cs_plus_max),
                        'n_cs_minus': len(cs_minus_max)
                    }
                })
            else:
                print("Insufficient data for independent statistical tests")
                return None
    
        return results

    def _print_tone_response_summary(self, stats_results: dict):
        """Print a formatted summary of tone response statistics."""
        print("TONE RESPONSE STATISTICAL COMPARISON")
        print("=" * 60)
        print(f"Test type: {stats_results.get('test_type', 'N/A')}")
        print(f"Tone window: {stats_results.get('tone_window', (0, 20))[0]}-{stats_results.get('tone_window', (0, 20))[1]}s")
        print(f"Significance level: α = {stats_results.get('alpha', 0.05)}")
        print(f"CS+ trials: {stats_results.get('n_trials_cs_plus', 'N/A')}")
        print(f"CS- trials: {stats_results.get('n_trials_cs_minus', 'N/A')}")
        print(f"CS+ animals: {stats_results.get('n_animals_cs_plus', 'N/A')}")
        print(f"CS- animals: {stats_results.get('n_animals_cs_minus', 'N/A')}")
    
        mean_results = stats_results.get('mean_tone_response', {})
        max_results = stats_results.get('max_tone_response', {})
    
        if mean_results:
            print("\nAVERAGE TONE RESPONSE:")
            print("-" * 40)
            print(f"CS+ mean: {mean_results.get('cs_plus_mean', 'N/A'):.3f} ± {mean_results.get('cs_plus_sem', 'N/A'):.3f}%")
            print(f"CS- mean: {mean_results.get('cs_minus_mean', 'N/A'):.3f} ± {mean_results.get('cs_minus_sem', 'N/A'):.3f}%")
            print(f"Difference: {mean_results.get('mean_difference', 'N/A'):+.3f}%")
            print(f"t-statistic: {mean_results.get('t_statistic', 'N/A'):.3f}")
            print(f"p-value: {mean_results.get('p_value', 'N/A'):.4f}")
        
            if 'wilcoxon_statistic' in mean_results and not np.isnan(mean_results['wilcoxon_statistic']):
                print(f"Wilcoxon statistic: {mean_results['wilcoxon_statistic']:.3f}")
                print(f"Wilcoxon p-value: {mean_results['wilcoxon_p_value']:.4f}")
            elif 'mann_whitney_statistic' in mean_results and not np.isnan(mean_results['mann_whitney_statistic']):
                print(f"Mann-Whitney U: {mean_results['mann_whitney_statistic']:.3f}")
                print(f"Mann-Whitney p-value: {mean_results['mann_whitney_p_value']:.4f}")
        
            significance = "SIGNIFICANT" if mean_results.get('significant', False) else "NOT SIGNIFICANT"
            print(f"Result: {significance}")
    
        if max_results:
            print("\nMAXIMUM TONE RESPONSE:")
            print("-" * 40)
            print(f"CS+ max: {max_results.get('cs_plus_mean', 'N/A'):.3f} ± {max_results.get('cs_plus_sem', 'N/A'):.3f}%")
            print(f"CS- max: {max_results.get('cs_minus_mean', 'N/A'):.3f} ± {max_results.get('cs_minus_sem', 'N/A'):.3f}%")
            print(f"Difference: {max_results.get('mean_difference', 'N/A'):+.3f}%")
            print(f"t-statistic: {max_results.get('t_statistic', 'N/A'):.3f}")
            print(f"p-value: {max_results.get('p_value', 'N/A'):.4f}")
        
            if 'wilcoxon_statistic' in max_results and not np.isnan(max_results['wilcoxon_statistic']):
                print(f"Wilcoxon statistic: {max_results['wilcoxon_statistic']:.3f}")
                print(f"Wilcoxon p-value: {max_results['wilcoxon_p_value']:.4f}")
            elif 'mann_whitney_statistic' in max_results and not np.isnan(max_results['mann_whitney_statistic']):
                print(f"Mann-Whitney U: {max_results['mann_whitney_statistic']:.3f}")
                print(f"Mann-Whitney p-value: {max_results['mann_whitney_p_value']:.4f}")
        
            significance = "SIGNIFICANT" if max_results.get('significant', False) else "NOT SIGNIFICANT"
            print(f"Result: {significance}")


class ExtinctionStatsMixin:
    def _print_first_cs_statistics(self, all_first_cs_plus: List[np.ndarray], 
                                 all_first_cs_minus: List[np.ndarray], 
                                 time_points: np.ndarray):
        """Print statistics for first CS+ and CS- comparison"""
        print(f"\n📊 First CS Trial Statistics:")
        print("=" * 50)
        
        if all_first_cs_plus:
            # Calculate mean tone response for CS+ (0-20s)
            tone_mask = (time_points >= 0) & (time_points < 20)
            cs_plus_tone_responses = [trial[tone_mask].mean() for trial in all_first_cs_plus]
            
            mean_cs_plus = np.mean(cs_plus_tone_responses)
            sem_cs_plus = np.std(cs_plus_tone_responses) / np.sqrt(len(cs_plus_tone_responses))
            
            print(f"First CS+ (n={len(all_first_cs_plus)}):")
            print(f"  Mean tone response: {mean_cs_plus:.3f} ± {sem_cs_plus:.3f} %")
            print(f"  Range: {min(cs_plus_tone_responses):.3f} to {max(cs_plus_tone_responses):.3f} %")
        
        if all_first_cs_minus:
            # Calculate mean tone response for CS- (0-20s)
            tone_mask = (time_points >= 0) & (time_points < 20)
            cs_minus_tone_responses = [trial[tone_mask].mean() for trial in all_first_cs_minus]
            
            mean_cs_minus = np.mean(cs_minus_tone_responses)
            sem_cs_minus = np.std(cs_minus_tone_responses) / np.sqrt(len(cs_minus_tone_responses))
            
            print(f"First CS- (n={len(all_first_cs_minus)}):")
            print(f"  Mean tone response: {mean_cs_minus:.3f} ± {sem_cs_minus:.3f} %")
            print(f"  Range: {min(cs_minus_tone_responses):.3f} to {max(cs_minus_tone_responses):.3f} %")
        
        if all_first_cs_plus and all_first_cs_minus:
            # Statistical comparison
            from scipy import stats
            
            cs_plus_tone = [trial[(time_points >= 0) & (time_points < 20)].mean() 
                          for trial in all_first_cs_plus]
            cs_minus_tone = [trial[(time_points >= 0) & (time_points < 20)].mean() 
                           for trial in all_first_cs_minus]
            
            t_stat, p_value = stats.ttest_ind(cs_plus_tone, cs_minus_tone)
            
            print(f"\nStatistical Comparison:")
            print(f"  Independent t-test: t = {t_stat:.3f}, p = {p_value:.4f}")
            
            if p_value < 0.001:
                significance = "***"
            elif p_value < 0.01:
                significance = "**"
            elif p_value < 0.05:
                significance = "*"
            else:
                significance = "ns"
            
            print(f"  Significance: {significance}")

    def _print_individual_animal_stats(self, animal_data: pd.DataFrame, 
                                     dff_col: str, animal_id: str):
        """Print detailed statistics for individual animal"""
        
        trial_data = animal_data[animal_data['trial'] != 0]
        
        if trial_data.empty:
            return
        
        print(f"\n📊 Detailed Statistics for {animal_id}:")
        print("=" * 50)
        
        for cs_type in ['CS+', 'CS-']:
            cs_trials = trial_data[trial_data['cs_type'] == cs_type]
            
            if cs_trials.empty:
                continue
                
            tone_responses = []
            baseline_responses = []
            trial_numbers = []
            
            for trial_num in sorted(cs_trials['trial'].unique()):
                trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                
                # Baseline response (-20 to 0s)
                baseline_mask = (trial_subset['time_trial'] >= -20) & (trial_subset['time_trial'] < 0)
                baseline_response = trial_subset[baseline_mask][dff_col].mean() if baseline_mask.sum() > 0 else np.nan
                
                # Tone response (0-20s)
                tone_mask = (trial_subset['time_trial'] >= 0) & (trial_subset['time_trial'] < 20)
                tone_response = trial_subset[tone_mask][dff_col].mean() if tone_mask.sum() > 0 else np.nan
                
                if not np.isnan(tone_response) and not np.isnan(baseline_response):
                    tone_responses.append(tone_response)
                    baseline_responses.append(baseline_response)
                    trial_numbers.append(trial_num)
            
            if tone_responses:
                mean_tone = np.mean(tone_responses)
                sem_tone = np.std(tone_responses) / np.sqrt(len(tone_responses))
                mean_baseline = np.mean(baseline_responses)
                mean_difference = mean_tone - mean_baseline
                
                print(f"\n{cs_type} Trials (n={len(tone_responses)}):")
                print(f"  Mean Tone Response: {mean_tone:.3f} ± {sem_tone:.3f} %")
                print(f"  Mean Baseline: {mean_baseline:.3f} %")
                print(f"  Tone - Baseline: {mean_difference:.3f} %")
                print(f"  Trial-by-trial responses:")
                for i, (trial_num, response) in enumerate(zip(trial_numbers, tone_responses)):
                    baseline = baseline_responses[i]
                    print(f"    Trial {trial_num}: {response:.3f} % (baseline: {baseline:.3f} %)")

    # ========== NEW METHODS FOR CS+ vs CS- T-TEST ==========

    def compare_cs_plus_vs_minus_ttest(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      time_window: tuple = (0, 20),
                                      test_type: str = 'paired',
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True,
                                      save_path: Optional[str] = None, agg: str = 'mean',
                                      plot_title: Optional[str] = None) -> Dict:
        """
        Perform t-test comparing CS+ vs CS- tone presentations.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - time_window: Time window to analyze (seconds from tone onset)
        - test_type: 'paired' (if animals have both CS+ and CS-) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot a bar graph of results
        - save_path: Optional path to save the figure
        - plot_title: Optional title drawn above the bar graph
        
        Returns:
        - Dictionary with t-test results and summary statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data and extract tone period
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        tone_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                              (trial_data['time_trial'] < time_window[1])]
        
        if tone_data.empty:
            print(f"❌ No tone data found in time window {time_window}")
            return {}
        
        print(f"\n📊 CS+ vs CS- T-Test Analysis")
        print("=" * 50)
        print(f"Time window: {time_window[0]} to {time_window[1]}s")
        print(f"Test type: {test_type}")
        
        # Calculate mean tone response for each animal and CS type
        summary_data = []
        
        for animal in tone_data['animal'].unique():
            animal_data = tone_data[tone_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                if not cs_trials.empty:
                    # Calculate mean response across all trials for this CS type
                    mean_response = cs_trials.groupby('trial')[dff_col].agg(agg).mean()
                    
                    summary_data.append({
                        'animal': animal,
                        'cs_type': cs_type,
                        'mean_tone_response': mean_response,
                        'n_trials': cs_trials['trial'].nunique()
                    })
        
        summary_df = pd.DataFrame(summary_data)
        
        if summary_df.empty:
            print("❌ No data available for analysis")
            return {}
        
        # Pivot to wide format for paired test
        wide_df = summary_df.pivot_table(index='animal', columns='cs_type', 
                                        values='mean_tone_response', aggfunc='mean')
        
        # Handle missing data
        wide_df = wide_df.dropna()
        
        if len(wide_df) == 0:
            print("❌ No animals have both CS+ and CS- data for paired test")
            print("Falling back to independent t-test")
            test_type = 'independent'
        
        # Perform t-test
        if test_type == 'paired' and len(wide_df) > 1:
            cs_plus_values = wide_df['CS+'].dropna().values
            cs_minus_values = wide_df['CS-'].dropna().values
            
            # Paired t-test
            t_stat, p_value = stats.ttest_rel(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Paired T-Test Results:")
            print(f"  Animals with both CS types: {len(wide_df)}")
            print(f"  t({len(wide_df)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
            
        else:  # Independent t-test
            cs_plus_values = summary_df[summary_df['cs_type'] == 'CS+']['mean_tone_response'].values
            cs_minus_values = summary_df[summary_df['cs_type'] == 'CS-']['mean_tone_response'].values
            
            # Independent t-test (assuming equal variance)
            t_stat, p_value = stats.ttest_ind(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Independent T-Test Results:")
            print(f"  CS+ animals: {len(cs_plus_values)}")
            print(f"  CS- animals: {len(cs_minus_values)}")
            print(f"  t({len(cs_plus_values) + len(cs_minus_values) - 2}) = {t_stat:.3f}, p = {p_value:.4f}")
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(cs_plus_values) + np.var(cs_minus_values)) / 2)
        cohens_d = (np.mean(cs_plus_values) - np.mean(cs_minus_values)) / pooled_std if pooled_std != 0 else 0
        
        # Determine significance
        if p_value < 0.001:
            significance = "***"
        elif p_value < 0.01:
            significance = "**"
        elif p_value < 0.05:
            significance = "*"
        else:
            significance = "ns"
        
        print(f"\n📊 Summary Statistics:")
        print(f"  CS+ mean: {np.mean(cs_plus_values):.3f} ± {np.std(cs_plus_values)/np.sqrt(len(cs_plus_values)):.3f} %")
        print(f"  CS- mean: {np.mean(cs_minus_values):.3f} ± {np.std(cs_minus_values)/np.sqrt(len(cs_minus_values)):.3f} %")
        print(f"  Difference: {np.mean(cs_plus_values) - np.mean(cs_minus_values):.3f} %")
        print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
        print(f"  Significance: {significance}")
        
        # Plot results if requested
        if plot_results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_cs_comparison_bar(cs_plus_values, cs_minus_values, 
                                        p_value, significance, 
                                        time_window, save_path, metric=('Max' if agg == 'max' else 'Mean'),
                                        plot_title=plot_title)
        
        # Prepare results dictionary
        results = {
            'test_type': test_type,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significance': significance,
            'cs_plus_mean': float(np.mean(cs_plus_values)),
            'cs_plus_sem': float(np.std(cs_plus_values) / np.sqrt(len(cs_plus_values))),
            'cs_minus_mean': float(np.mean(cs_minus_values)),
            'cs_minus_sem': float(np.std(cs_minus_values) / np.sqrt(len(cs_minus_values))),
            'n_cs_plus': len(cs_plus_values),
            'n_cs_minus': len(cs_minus_values),
            'cs_plus_values': cs_plus_values.tolist(),
            'cs_minus_values': cs_minus_values.tolist(),
            'summary_df': summary_df
        }
        
        return results

    def analyze_cs_comparison_by_phase(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      phases: List[str] = ['Baseline', 'Tone', 'ITI'],
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True) -> Dict:
        """
        Compare CS+ vs CS- responses across different trial phases.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - phases: List of phases to analyze
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot results
        
        Returns:
        - Dictionary with results for each phase
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            print("❌ No trial data found")
            return {}
        
        print(f"\n📊 CS+ vs CS- Comparison by Phase")
        print("=" * 50)
        
        results = {}
        
        for phase in phases:
            print(f"\nPhase: {phase}")
            
            # Define time window for each phase
            if phase == 'Baseline':
                time_window = (-20, 0)
            elif phase == 'Tone':
                time_window = (0, 20)
            elif phase == 'ITI':
                time_window = (20, 80)
            else:
                print(f"⚠️ Unknown phase: {phase}, skipping")
                continue
            
            # Filter data for this phase
            phase_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                                   (trial_data['time_trial'] < time_window[1])]
            
            if phase_data.empty:
                print(f"  No data for {phase} phase")
                continue
            
            # Perform t-test for this phase
            phase_results = self.compare_cs_plus_vs_minus_ttest(
                aligned_df, dff_col, time_window, 
                test_type='paired', exclude_animals=exclude_animals,
                plot_results=False
            )
            
            results[phase] = phase_results
        
        # Plot summary if requested
        if plot_results and results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_phase_comparison_summary(results)
        
        return results

    def get_detailed_trial_statistics(self, aligned_df: pd.DataFrame,
                                     dff_col: str = '465nm_dFF_baseline',
                                     exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract detailed statistics for each trial for further analysis.
        
        Returns:
        - DataFrame with detailed trial-by-trial statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            return pd.DataFrame()
        
        detailed_stats = []
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                for trial_num in cs_trials['trial'].unique():
                    trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                    
                    if len(trial_subset) < 10:  # Skip trials with insufficient data
                        continue
                    
                    # Calculate statistics for different time windows
                    stats_dict = {
                        'animal': animal,
                        'cs_type': cs_type,
                        'trial': trial_num,
                        'n_samples': len(trial_subset)
                    }
                    
                    # Baseline period (-20 to 0s)
                    baseline_mask = trial_subset['time_trial'].between(-20, 0)
                    if baseline_mask.sum() > 0:
                        baseline_data = trial_subset[baseline_mask][dff_col]
                        stats_dict.update({
                            'baseline_mean': baseline_data.mean(),
                            'baseline_std': baseline_data.std(),
                            'baseline_min': baseline_data.min(),
                            'baseline_max': baseline_data.max()
                        })
                    
                    # Tone period (0-20s)
                    tone_mask = trial_subset['time_trial'].between(0, 20)
                    if tone_mask.sum() > 0:
                        tone_data = trial_subset[tone_mask][dff_col]
                        stats_dict.update({
                            'tone_mean': tone_data.mean(),
                            'tone_std': tone_data.std(),
                            'tone_min': tone_data.min(),
                            'tone_max': tone_data.max(),
                            'tone_auc': np.trapz(tone_data)  # Area under curve
                        })
                    
                    # ITI period (20-80s)
                    iti_mask = trial_subset['time_trial'].between(20, 80)
                    if iti_mask.sum() > 0:
                        iti_data = trial_subset[iti_mask][dff_col]
                        stats_dict.update({
                            'iti_mean': iti_data.mean(),
                            'iti_std': iti_data.std(),
                            'iti_min': iti_data.min(),
                            'iti_max': iti_data.max()
                        })
                    
                    # Calculate differences
                    if 'baseline_mean' in stats_dict and 'tone_mean' in stats_dict:
                        stats_dict['tone_minus_baseline'] = stats_dict['tone_mean'] - stats_dict['baseline_mean']
                        stats_dict['normalized_tone_response'] = stats_dict['tone_minus_baseline'] / (stats_dict['baseline_std'] + 1e-6)
                    
                    detailed_stats.append(stats_dict)
        
        return pd.DataFrame(detailed_stats)
    

    def _get_trial_average_statistics(self, trial_df: pd.DataFrame, 
                                    unique_trials: List[int],
                                    dff_col: str) -> pd.DataFrame:
        """Calculate statistics for trial averages."""
        stats_data = []
    
        for trial_num in unique_trials:
            for cs_type in ['CS+', 'CS-']:
                trial_cs_data = trial_df[(trial_df['trial'] == trial_num) & 
                                    (trial_df['cs_type'] == cs_type)]
            
                if not trial_cs_data.empty:
                    # Calculate CS period response (0-20s)
                    cs_data = trial_cs_data[trial_cs_data['time_trial'].between(0, 20)]
                
                    if not cs_data.empty:
                        animals_in_trial = cs_data['animal'].nunique()
                        mean_response = cs_data.groupby('animal')[dff_col].mean().mean()
                        sem_response = cs_data.groupby('animal')[dff_col].mean().sem()
                    
                        stats_data.append({
                            'trial': trial_num,
                            'cs_type': cs_type,
                            'n_animals': animals_in_trial,
                            'mean_cs_response': mean_response,
                            'sem_cs_response': sem_response,
                            'max_response': cs_data.groupby('animal')[dff_col].max().mean(),
                            'min_response': cs_data.groupby('animal')[dff_col].min().mean()
                        })
    
        stats_df = pd.DataFrame(stats_data)
    
        # Print summary
        print("\nTRIAL AVERAGE STATISTICS:")
        print("=" * 50)
        for trial_num in unique_trials:
            trial_stats = stats_df[stats_df['trial'] == trial_num]
            if not trial_stats.empty:
                print(f"\nTrial {trial_num}:")
                for _, row in trial_stats.iterrows():
                    print(f"  {row['cs_type']}: {row['n_animals']} animals, "
                        f"CS response: {row['mean_cs_response']:.3f} ± {row['sem_cs_response']:.3f}%")
    
        return stats_df
    

    def compare_early_vs_late_trials(self, aligned_df: pd.DataFrame,
                                dff_col: str = '465nm_dFF_baseline',
                                cs_window: Tuple[float, float] = (0, 20),
                                early_trials_count: int = 3,
                                late_trials_count: int = 3,
                                test_type: str = 'paired',
                                exclude_animals: Optional[List[str]] = None,
                                plot_results: bool = True, agg: str = 'mean',
                                share_y: bool = True,
                                ylim: Optional[Tuple[float, float]] = None) -> Dict:
        """
        Compare CS responses from first three trials vs last three trials.
    
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - cs_window: Time window for CS period (start, end) in seconds
        - early_trials_count: Number of early trials to analyze
        - late_trials_count: Number of late trials to analyze
        - test_type: 'paired' (within animal) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot the comparison
        - share_y: Put CS+ and CS- plots on a common y-axis (False = autoscale each)
        - ylim: Explicit (bottom, top) y-limits applied to every CS type

        Returns:
        - Dictionary with statistical results
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
    
        # Remove baseline trials
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
    
        if trial_df.empty:
            print("No trial data found for analysis")
            return {}
    
        # Extract CS period data
        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_data = trial_df[cs_mask].copy()
    
        if cs_data.empty:
            print(f"No CS data found in window {cs_window}")
            return {}
    
        print(f"\n📊 Early vs Late Trials Comparison")
        print("=" * 50)
        print(f"Early trials: first {early_trials_count} trials")
        print(f"Late trials: last {late_trials_count} trials")
        print(f"CS window: {cs_window[0]}-{cs_window[1]}s")
    
        results = {}
    
        for cs_type in ['CS+', 'CS-']:
            cs_type_data = cs_data[cs_data['cs_type'] == cs_type]
        
            if cs_type_data.empty:
                print(f"No data for {cs_type}")
                continue
        
            animal_early_values = []
            animal_late_values = []
            animal_info = []
        
            for animal in cs_type_data['animal'].unique():
                animal_data = cs_type_data[cs_type_data['animal'] == animal]
            
                # Get unique trials for this animal and sort them
                animal_trials = sorted(animal_data['trial'].unique())
            
                if len(animal_trials) >= (early_trials_count + late_trials_count):
                    early_trials = animal_trials[:early_trials_count]
                    late_trials = animal_trials[-late_trials_count:]
                
                    # Calculate mean CS response for early trials
                    early_data = animal_data[animal_data['trial'].isin(early_trials)]
                    early_mean = early_data.groupby('trial')[dff_col].agg(agg).mean()
                
                    # Calculate mean CS response for late trials
                    late_data = animal_data[animal_data['trial'].isin(late_trials)]
                    late_mean = late_data.groupby('trial')[dff_col].agg(agg).mean()
                
                    animal_early_values.append(early_mean)
                    animal_late_values.append(late_mean)
                    animal_info.append({
                        'animal': animal,
                        'early_trials': early_trials,
                        'late_trials': late_trials,
                        'early_mean': early_mean,
                        'late_mean': late_mean,
                        'change': late_mean - early_mean
                    })
        
            if len(animal_early_values) > 1 and len(animal_late_values) > 1:
                print(f"\n{cs_type}:")
                print(f"  Animals with sufficient trials: {len(animal_early_values)}")
                print(f"  Early trials mean: {np.mean(animal_early_values):.3f} ± {np.std(animal_early_values)/np.sqrt(len(animal_early_values)):.3f}")
                print(f"  Late trials mean: {np.mean(animal_late_values):.3f} ± {np.std(animal_late_values)/np.sqrt(len(animal_late_values)):.3f}")
            
                # Perform statistical test
                if test_type == 'paired' and len(animal_early_values) == len(animal_late_values):
                    t_stat, p_value = stats.ttest_rel(animal_early_values, animal_late_values)
                    print(f"  Paired t-test: t({len(animal_early_values)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
                else:
                    t_stat, p_value = stats.ttest_ind(animal_early_values, animal_late_values)
                    print(f"  Independent t-test: t({len(animal_early_values)+len(animal_late_values)-2}) = {t_stat:.3f}, p = {p_value:.4f}")
            
                # Calculate effect size
                pooled_std = np.sqrt((np.var(animal_early_values) + np.var(animal_late_values)) / 2)
                cohens_d = (np.mean(animal_late_values) - np.mean(animal_early_values)) / pooled_std if pooled_std != 0 else 0
            
                # Determine significance
                if p_value < 0.001:
                    significance = "***"
                elif p_value < 0.01:
                    significance = "**"
                elif p_value < 0.05:
                    significance = "*"
                else:
                    significance = "ns"
            
                print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
                print(f"  Significance: {significance}")
            
                # Store results
                results[cs_type] = {
                    'test_type': test_type,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'cohens_d': cohens_d,
                    'significance': significance,
                    'early_mean': float(np.mean(animal_early_values)),
                    'early_sem': float(np.std(animal_early_values) / np.sqrt(len(animal_early_values))),
                    'late_mean': float(np.mean(animal_late_values)),
                    'late_sem': float(np.std(animal_late_values) / np.sqrt(len(animal_late_values))),
                    'n_animals': len(animal_early_values),
                    'animal_info': animal_info,
                    'agg': agg
                }
    
        # Plot results if requested
        if plot_results and results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_early_vs_late_comparison(results, share_y=share_y, ylim=ylim)
    
        return results


class HabituationStatsMixin:
    def compare_sex_differences(self, aligned_df: pd.DataFrame,
                            dff_col: str = '465nm_dFF_baseline',
                            cs_window: Tuple[float, float] = (0, 20),
                            plot_results: bool = True) -> Dict:
        """
        Compare CS responses between males and females for CS+ and CS- separately.
        """
        trial_df = aligned_df[aligned_df['trial'] != 0].copy()
        if trial_df.empty:
            print("No trial data found")
            return {}

        cs_mask = (trial_df['time_trial'] >= cs_window[0]) & (trial_df['time_trial'] < cs_window[1])
        cs_data = trial_df[cs_mask].copy()
        if cs_data.empty:
            print(f"No data in CS window {cs_window}")
            return {}

        animal_means = cs_data.groupby(['animal', 'sex', 'cs_type'])[dff_col].mean().reset_index()
        results = {}

        for cs_type in ['CS+', 'CS-']:
            cs_typedata = animal_means[animal_means['cs_type'] == cs_type]
            if cs_typedata.empty:
                continue

            male_data = cs_typedata[cs_typedata['sex'] == 'Male'][dff_col].values
            female_data = cs_typedata[cs_typedata['sex'] == 'Female'][dff_col].values

            if len(male_data) < 2 or len(female_data) < 2:
                print(f"Insufficient animals for {cs_type}: Males={len(male_data)}, Females={len(female_data)}")
                continue

            t_stat, p_value = stats.ttest_ind(male_data, female_data, equal_var=False)
            mean_diff = np.mean(male_data) - np.mean(female_data)
            pooled_std = np.sqrt((np.var(male_data) + np.var(female_data)) / 2)
            cohens_d = mean_diff / pooled_std if pooled_std != 0 else 0

            stars = '***' if p_value < 0.001 else ('**' if p_value < 0.01 else ('*' if p_value < 0.05 else 'ns'))

            results[cs_type] = {
                'male_mean': np.mean(male_data),
                'male_sem': stats.sem(male_data),
                'female_mean': np.mean(female_data),
                'female_sem': stats.sem(female_data),
                'mean_difference': mean_diff,
                't_statistic': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'significance': stars,
                'n_male': len(male_data),
                'n_female': len(female_data)
            }

            print(f"\n{cs_type} - Male vs Female")
            print(f"  Male: {results[cs_type]['male_mean']:.3f}±{results[cs_type]['male_sem']:.3f}% (n={len(male_data)})")
            print(f"  Female: {results[cs_type]['female_mean']:.3f}±{results[cs_type]['female_sem']:.3f}% (n={len(female_data)})")
            print(f"  t = {t_stat:.3f}, p = {p_value:.4f}, d = {cohens_d:.3f} {stars}")

        if plot_results and results:
            self._plot_sex_comparison_bar(results, cs_window)

        return results

    def compare_cs_plus_vs_minus_ttest(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      time_window: tuple = (0, 20),
                                      test_type: str = 'paired',
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True,
                                      save_path: Optional[str] = None, agg: str = 'mean',
                                      plot_title: Optional[str] = None) -> Dict:
        """
        Perform t-test comparing CS+ vs CS- CS presentations.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for the dFF signal
        - time_window: Time window to analyze (seconds from CS onset)
        - test_type: 'paired' (if animals have both CS+ and CS-) or 'independent'
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot a bar graph of results
        - save_path: Optional path to save the figure
        - plot_title: Optional title drawn above the bar graph
        
        Returns:
        - Dictionary with t-test results and summary statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data and extract CS period
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        cs_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                              (trial_data['time_trial'] < time_window[1])]
        
        if cs_data.empty:
            print(f"❌ No CS data found in time window {time_window}")
            return {}
        
        print(f"\n📊 CS+ vs CS- T-Test Analysis")
        print("=" * 50)
        print(f"Time window: {time_window[0]} to {time_window[1]}s")
        print(f"Test type: {test_type}")
        
        # Calculate mean CS response for each animal and CS type
        summary_data = []
        
        for animal in cs_data['animal'].unique():
            animal_data = cs_data[cs_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                if not cs_trials.empty:
                    # Calculate mean response across all trials for this CS type
                    mean_response = cs_trials.groupby('trial')[dff_col].agg(agg).mean()
                    
                    summary_data.append({
                        'animal': animal,
                        'cs_type': cs_type,
                        'mean_cs_response': mean_response,
                        'n_trials': cs_trials['trial'].nunique()
                    })
        
        summary_df = pd.DataFrame(summary_data)
        
        if summary_df.empty:
            print("❌ No data available for analysis")
            return {}
        
        # Pivot to wide format for paired test
        wide_df = summary_df.pivot_table(index='animal', columns='cs_type', 
                                        values='mean_cs_response', aggfunc='mean')
        
        # Handle missing data
        wide_df = wide_df.dropna()
        
        if len(wide_df) == 0:
            print("❌ No animals have both CS+ and CS- data for paired test")
            print("Falling back to independent t-test")
            test_type = 'independent'
        
        # Perform t-test
        if test_type == 'paired' and len(wide_df) > 1:
            cs_plus_values = wide_df['CS+'].dropna().values
            cs_minus_values = wide_df['CS-'].dropna().values
            
            # Paired t-test
            t_stat, p_value = stats.ttest_rel(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Paired T-Test Results:")
            print(f"  Animals with both CS types: {len(wide_df)}")
            print(f"  t({len(wide_df)-1}) = {t_stat:.3f}, p = {p_value:.4f}")
            
        else:  # Independent t-test
            cs_plus_values = summary_df[summary_df['cs_type'] == 'CS+']['mean_cs_response'].values
            cs_minus_values = summary_df[summary_df['cs_type'] == 'CS-']['mean_cs_response'].values
            
            # Independent t-test (assuming equal variance)
            t_stat, p_value = stats.ttest_ind(cs_plus_values, cs_minus_values)
            
            print(f"\n📈 Independent T-Test Results:")
            print(f"  CS+ animals: {len(cs_plus_values)}")
            print(f"  CS- animals: {len(cs_minus_values)}")
            print(f"  t({len(cs_plus_values) + len(cs_minus_values) - 2}) = {t_stat:.3f}, p = {p_value:.4f}")
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(cs_plus_values) + np.var(cs_minus_values)) / 2)
        cohens_d = (np.mean(cs_plus_values) - np.mean(cs_minus_values)) / pooled_std if pooled_std != 0 else 0
        
        # Determine significance
        if p_value < 0.001:
            significance = "***"
        elif p_value < 0.01:
            significance = "**"
        elif p_value < 0.05:
            significance = "*"
        else:
            significance = "ns"
        
        print(f"\n📊 Summary Statistics:")
        print(f"  CS+ mean: {np.mean(cs_plus_values):.3f} ± {np.std(cs_plus_values)/np.sqrt(len(cs_plus_values)):.3f} %")
        print(f"  CS- mean: {np.mean(cs_minus_values):.3f} ± {np.std(cs_minus_values)/np.sqrt(len(cs_minus_values)):.3f} %")
        print(f"  Difference: {np.mean(cs_plus_values) - np.mean(cs_minus_values):.3f} %")
        print(f"  Effect size (Cohen's d): {cohens_d:.3f}")
        print(f"  Significance: {significance}")
        
        # Plot results if requested
        if plot_results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_cs_comparison_bar(cs_plus_values, cs_minus_values, 
                                        p_value, significance, 
                                        time_window, save_path, metric=('Max' if agg == 'max' else 'Mean'),
                                        plot_title=plot_title)
        
        # Prepare results dictionary
        results = {
            'test_type': test_type,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significance': significance,
            'cs_plus_mean': float(np.mean(cs_plus_values)),
            'cs_plus_sem': float(np.std(cs_plus_values) / np.sqrt(len(cs_plus_values))),
            'cs_minus_mean': float(np.mean(cs_minus_values)),
            'cs_minus_sem': float(np.std(cs_minus_values) / np.sqrt(len(cs_minus_values))),
            'n_cs_plus': len(cs_plus_values),
            'n_cs_minus': len(cs_minus_values),
            'cs_plus_values': cs_plus_values.tolist(),
            'cs_minus_values': cs_minus_values.tolist(),
            'summary_df': summary_df
        }
        
        return results

    def analyze_cs_comparison_by_phase(self, aligned_df: pd.DataFrame,
                                      dff_col: str = '465nm_dFF_baseline',
                                      phases: List[str] = None,
                                      exclude_animals: Optional[List[str]] = None,
                                      plot_results: bool = True) -> Dict:
        """
        Compare CS+ vs CS- responses across different trial phases.
        
        Parameters:
        - aligned_df: DataFrame with aligned trial data
        - dff_col: Column name for dFF values
        - phases: List of phases to analyze (default: Baseline, CS, ITI for habituation)
        - exclude_animals: Optional list of animals to exclude
        - plot_results: Whether to plot results
        
        Returns:
        - Dictionary with results for each phase
        """
        # Default phases for habituation trials (100-second trials)
        if phases is None:
            phases = ['Baseline', 'CS', 'ITI']
        
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            print("❌ No trial data found")
            return {}
        
        print(f"\n📊 CS+ vs CS- Comparison by Phase")
        print("=" * 50)
        
        # Define time windows for each phase (for 100-second habituation trials)
        phase_windows = {
            'Baseline': (-20, 0),
            'CS': (0, 20),
            'ITI': (20, 80)
        }
        
        results = {}
        
        for phase in phases:
            print(f"\nPhase: {phase}")
            
            if phase not in phase_windows:
                print(f"⚠️ Unknown phase: {phase}, skipping")
                continue
            
            time_window = phase_windows[phase]
            
            # Filter data for this phase
            phase_data = trial_data[(trial_data['time_trial'] >= time_window[0]) & 
                                   (trial_data['time_trial'] < time_window[1])]
            
            if phase_data.empty:
                print(f"  No data for {phase} phase")
                continue
            
            # Perform t-test for this phase
            phase_results = self.compare_cs_plus_vs_minus_ttest(
                aligned_df, dff_col, time_window, 
                test_type='paired', exclude_animals=exclude_animals,
                plot_results=False
            )
            
            results[phase] = phase_results
        
        # Plot summary if requested
        if plot_results and results:
            self._dff_col = dff_col   # lets the plot label its y-axis units
            self._plot_phase_comparison_summary(results)
        
        return results

    def get_detailed_trial_statistics(self, aligned_df: pd.DataFrame,
                                     dff_col: str = '465nm_dFF_baseline',
                                     exclude_animals: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract detailed statistics for each trial for further analysis.
        
        Returns:
        - DataFrame with detailed trial-by-trial statistics
        """
        # Apply animal exclusions
        aligned_df = self._apply_animal_exclusions(aligned_df, exclude_animals)
        
        # Filter out baseline data
        trial_data = aligned_df[aligned_df['trial'] != 0].copy()
        
        if trial_data.empty:
            return pd.DataFrame()
        
        detailed_stats = []
        
        for animal in trial_data['animal'].unique():
            animal_data = trial_data[trial_data['animal'] == animal]
            
            for cs_type in ['CS+', 'CS-']:
                cs_trials = animal_data[animal_data['cs_type'] == cs_type]
                
                for trial_num in cs_trials['trial'].unique():
                    trial_subset = cs_trials[cs_trials['trial'] == trial_num]
                    
                    if len(trial_subset) < 10:  # Skip trials with insufficient data
                        continue
                    
                    # Calculate statistics for different time windows
                    stats_dict = {
                        'animal': animal,
                        'cs_type': cs_type,
                        'trial': trial_num,
                        'n_samples': len(trial_subset)
                    }
                    
                    # Baseline period (-20 to 0s)
                    baseline_mask = trial_subset['time_trial'].between(-20, 0)
                    if baseline_mask.sum() > 0:
                        baseline_data = trial_subset[baseline_mask][dff_col]
                        stats_dict.update({
                            'baseline_mean': baseline_data.mean(),
                            'baseline_std': baseline_data.std(),
                            'baseline_min': baseline_data.min(),
                            'baseline_max': baseline_data.max()
                        })
                    
                    # CS period (0-20s)
                    cs_mask = trial_subset['time_trial'].between(0, 20)
                    if cs_mask.sum() > 0:
                        cs_data = trial_subset[cs_mask][dff_col]
                        stats_dict.update({
                            'cs_mean': cs_data.mean(),
                            'cs_std': cs_data.std(),
                            'cs_min': cs_data.min(),
                            'cs_max': cs_data.max(),
                            'cs_auc': np.trapz(cs_data)  # Area under curve
                        })
                    
                    # ITI period (20-80s)
                    iti_mask = trial_subset['time_trial'].between(20, 80)
                    if iti_mask.sum() > 0:
                        iti_data = trial_subset[iti_mask][dff_col]
                        stats_dict.update({
                            'iti_mean': iti_data.mean(),
                            'iti_std': iti_data.std(),
                            'iti_min': iti_data.min(),
                            'iti_max': iti_data.max()
                        })
                    
                    # Calculate differences
                    if 'baseline_mean' in stats_dict and 'cs_mean' in stats_dict:
                        stats_dict['cs_minus_baseline'] = stats_dict['cs_mean'] - stats_dict['baseline_mean']
                        stats_dict['normalized_cs_response'] = stats_dict['cs_minus_baseline'] / (stats_dict['baseline_std'] + 1e-6)
                    
                    detailed_stats.append(stats_dict)
        
        return pd.DataFrame(detailed_stats)

    def _get_trial_average_statistics(self, trial_df: pd.DataFrame, 
                                    unique_trials: List[int],
                                    dff_col: str) -> pd.DataFrame:
        """Calculate statistics for trial averages."""
        stats_data = []
    
        for trial_num in unique_trials:
            for cs_type in ['CS+', 'CS-']:
                trial_cs_data = trial_df[(trial_df['trial'] == trial_num) & 
                                    (trial_df['cs_type'] == cs_type)]
            
                if not trial_cs_data.empty:
                    # Calculate CS period response (0-20s)
                    cs_data = trial_cs_data[trial_cs_data['time_trial'].between(0, 20)]
                
                    if not cs_data.empty:
                        animals_in_trial = cs_data['animal'].nunique()
                        mean_response = cs_data.groupby('animal')[dff_col].mean().mean()
                        sem_response = cs_data.groupby('animal')[dff_col].mean().sem()
                    
                        stats_data.append({
                            'trial': trial_num,
                            'cs_type': cs_type,
                            'n_animals': animals_in_trial,
                            'mean_cs_response': mean_response,
                            'sem_cs_response': sem_response,
                            'max_response': cs_data.groupby('animal')[dff_col].max().mean(),
                            'min_response': cs_data.groupby('animal')[dff_col].min().mean()
                        })
    
        stats_df = pd.DataFrame(stats_data)
    
        # Print summary
        print("\nTRIAL AVERAGE STATISTICS:")
        print("=" * 50)
        for trial_num in unique_trials:
            trial_stats = stats_df[stats_df['trial'] == trial_num]
            if not trial_stats.empty:
                print(f"\nTrial {trial_num}:")
                for _, row in trial_stats.iterrows():
                    print(f"  {row['cs_type']}: {row['n_animals']} animals, "
                        f"CS response: {row['mean_cs_response']:.3f} ± {row['sem_cs_response']:.3f}%")
    
        return stats_df


# ---------------------------------------------------------------------------
# Plateau / asymptote analysis
#
# A repeated-measures ANOVA with a main effect of trial shows only that a
# measure changed somewhere across the session; it stays significant on the
# strength of the initial rise alone. Claiming a plateau means claiming that
# nothing further changed, which needs positive evidence for a null. The
# functions below supply that: find_plateau() locates where the rise stops,
# test_plateau() gives equivalence and Bayes-factor evidence for stability
# afterwards, and compare_trajectories() tests whether two measures (e.g.
# dopamine and freezing) diverge over the same trials.
#
# Long-format input throughout: one row per subject per trial.
# ---------------------------------------------------------------------------

def find_plateau(df, value_col, subject_col='animal', trial_col='trial',
                 n_boot: int = 2000, step: float = 0.5, seed: int = 0) -> Dict:
    """Locate the trial at which a rising curve levels off.

    Fits a continuous two-segment (piecewise-linear) model with subject fixed
    effects at every candidate breakpoint and keeps the best-fitting one, then
    bootstraps over subjects for a confidence interval.

    Returns a dict with ``breakpoint``, ``ci`` (2.5th/97.5th bootstrap
    percentiles), ``slope_before`` and ``slope_after`` (units per trial).
    """
    import statsmodels.formula.api as smf

    d = df[[subject_col, trial_col, value_col]].dropna().copy()
    d.columns = ['subj', 'trial', 'y']
    lo, hi = d.trial.min() + step, d.trial.max() - step

    def _fit(data):
        best = None
        for k in np.arange(lo, hi + 1e-9, step):
            data = data.assign(seg=np.maximum(data.trial - k, 0))
            try:
                m = smf.ols('y ~ trial + seg + C(subj)', data).fit()
            except Exception:
                continue
            if best is None or m.ssr < best[1]:
                best = (k, m.ssr, m)
        return best

    k, _, m = _fit(d)
    rng = np.random.default_rng(seed)
    subjects = d.subj.unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, len(subjects), replace=True)
        bs = pd.concat([d[d.subj == s].assign(subj=f'{s}_{i}')
                        for i, s in enumerate(pick)])
        b = _fit(bs)
        if b:
            boots.append(b[0])

    return {'breakpoint': float(k),
            'ci': (float(np.percentile(boots, 2.5)),
                   float(np.percentile(boots, 97.5))) if boots else (np.nan, np.nan),
            'slope_before': float(m.params['trial']),
            'slope_after': float(m.params['trial'] + m.params['seg']),
            'n_subjects': int(len(subjects))}


def test_plateau(df, value_col, start_trial, sesoi=None, subject_col='animal',
                 trial_col='trial', alpha: float = 0.05, verbose: bool = True) -> Dict:
    """Positive evidence that a measure is stable from ``start_trial`` onward.

    ``sesoi`` is the smallest effect size of interest: the per-trial change you
    would call meaningful. Set it from prior work or from what is behaviorally
    meaningful, never from this dataset, or the test is circular. Leave it as
    ``None`` to skip the equivalence test and report the slope and its 90%
    confidence interval only.

    Runs three complementary tests on the post-``start_trial`` data:

    1. Repeated-measures ANOVA restricted to those trials. A null result here is
       supporting but not sufficient on its own.
    2. Two one-sided tests (TOST) on the slope of a mixed model with a random
       intercept per subject. A significant result is positive evidence that the
       slope lies inside +/- ``sesoi`` (Lakens, 2017).
    3. A BIC-approximated Bayes factor comparing a trial model against an
       intercept-only model (Wagenmakers, 2007). ``bf01`` above 3 favours
       stability.

    Also reports ``min_bound``, the narrowest equivalence bound this data would
    support, and ``detectable``, the slope the design could detect at 80% power.
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import AnovaRM

    d = df[[subject_col, trial_col, value_col]].dropna().copy()
    d.columns = ['subj', 'trial', 'y']
    late = d[d.trial >= start_trial]

    try:
        tbl = AnovaRM(late, 'y', 'subj', within=['trial']).fit().anova_table
        anova = {'F': float(tbl.loc['trial', 'F Value']),
                 'p': float(tbl.loc['trial', 'Pr > F']),
                 'df': (float(tbl.loc['trial', 'Num DF']), float(tbl.loc['trial', 'Den DF']))}
    except Exception as e:
        anova = {'error': str(e)}

    m = smf.mixedlm('y ~ trial', late, groups=late.subj).fit(reml=True)
    b, se, dfree = m.params['trial'], m.bse['trial'], m.df_resid
    crit = t.ppf(1 - alpha, dfree)
    lo, hi = b - crit * se, b + crit * se
    if sesoi is None:
        p_tost = None
    else:
        p_tost = float(max(1 - t.cdf((b + sesoi) / se, dfree),
                           t.cdf((b - sesoi) / se, dfree)))

    m0 = smf.mixedlm('y ~ 1', late, groups=late.subj).fit(reml=False)
    m1 = smf.mixedlm('y ~ trial', late, groups=late.subj).fit(reml=False)
    n = len(late)
    _bic = lambda mod: -2 * mod.llf + np.log(n) * mod.df_modelwc
    bf01 = float(np.exp((_bic(m1) - _bic(m0)) / 2))

    span = late.trial.max() - start_trial
    out = {'anova': anova, 'slope': float(b), 'se': float(se),
           'ci': (float(lo), float(hi)), 'ci_level': 1 - 2 * alpha,
           'sesoi': None if sesoi is None else float(sesoi), 'p_tost': p_tost,
           'equivalent': None if p_tost is None else bool(p_tost < alpha),
           'bf01': bf01,
           'min_bound': float(max(abs(lo), abs(hi))),
           'detectable': float(2.8 * se),
           'total_change': float(b * span),
           'n_subjects': int(late.subj.nunique())}

    if verbose:
        a = out['anova']
        print(f"Plateau test on {value_col}, trials {start_trial}-{int(late.trial.max())} "
              f"(n = {out['n_subjects']})")
        if 'F' in a:
            print(f"  RM-ANOVA           F({a['df'][0]:.0f},{a['df'][1]:.0f}) = {a['F']:.2f}, "
                  f"p = {a['p']:.3f}")
        print(f"  slope              {b:+.3f} per trial, "
              f"{out['ci_level']*100:.0f}% CI [{lo:+.3f}, {hi:+.3f}]")
        print(f"  total change       {out['total_change']:+.1f} across the block")
        if p_tost is not None:
            print(f"  TOST vs +/-{sesoi:g}      p = {p_tost:.4f} "
                  f"{'EQUIVALENT' if out['equivalent'] else 'not equivalent'}")
        print(f"  Bayes factor       BF01 = {bf01:.1f} "
              f"{'(favours stability)' if bf01 > 3 else '(inconclusive)'}")
        print(f"  narrowest bound supported: +/-{out['min_bound']:.2f} per trial")
        print(f"  detectable at 80% power:   +/-{out['detectable']:.2f} per trial")
    return out


def compare_trajectories(df, value_col, measure_col, start_trial=None,
                         subject_col='animal', trial_col='trial',
                         standardize: bool = True, verbose: bool = True) -> Dict:
    """Test whether two measures change differently across trials.

    Use this when the claim is that one measure kept changing while another had
    levelled off, e.g. shock-evoked dopamine against freezing. A measure-by-trial
    interaction is positive evidence of divergence, so unlike a plateau test it
    does not ask a reader to accept a null.

    ``standardize`` z-scores within each measure so the two share a scale; leave
    it on unless the measures already have common units.
    """
    import statsmodels.formula.api as smf

    d = df[[subject_col, trial_col, measure_col, value_col]].dropna().copy()
    d.columns = ['subj', 'trial', 'measure', 'y']
    if start_trial is not None:
        d = d[d.trial >= start_trial]
    if standardize:
        d['y'] = d.groupby('measure').y.transform(lambda v: (v - v.mean()) / v.std())

    m = smf.mixedlm('y ~ measure * trial', d, groups=d.subj).fit(reml=False)
    term = [p for p in m.params.index if ':' in p and 'trial' in p]
    if not term:
        raise ValueError('No interaction term fitted; check measure_col has two levels.')
    term = term[0]
    out = {'term': term, 'estimate': float(m.params[term]), 'se': float(m.bse[term]),
           'z': float(m.tvalues[term]), 'p': float(m.pvalues[term]),
           'levels': sorted(d.measure.unique().tolist()),
           'n_subjects': int(d.subj.nunique())}
    if verbose:
        print(f"Trajectory divergence: {' vs '.join(map(str, out['levels']))}"
              + (f", trials {start_trial} onward" if start_trial else ""))
        print(f"  measure x trial    b = {out['estimate']:+.4f}, SE = {out['se']:.4f}, "
              f"z = {out['z']:.2f}, p = {out['p']:.4f}")
        print(f"  {'slopes differ' if out['p'] < .05 else 'no reliable difference in slopes'}")
    return out
