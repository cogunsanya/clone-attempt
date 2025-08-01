# Import necessary libraries for tensor operations and data handling
import numpy as np
import pandas as pd
from pathlib import Path
import re
import matplotlib.pyplot as plt
from bioservices import KEGG

# --- Data import and preprocessing ---
DATA_DIR = Path("/cis/home/iessien1/Documents/MES_FLUX/For Ime")
BASIC_DATA_FILE = "Cumulative Enrollment Data - Pilot Le updated Nov 2022 - Copy sent to Reyhan deidentified (1).xlsx"
TIMEPOINTS_FILE = "All timepoints MES.xlsx"

# Load basic data and timepoint sheets
basic_data = pd.read_excel(DATA_DIR / BASIC_DATA_FILE)
timepoints_file = DATA_DIR / TIMEPOINTS_FILE
all_sheets = pd.ExcelFile(timepoints_file).sheet_names
timepoints = {sheet: pd.read_excel(timepoints_file, sheet_name=sheet) for sheet in all_sheets}
metabolite_labels = list(next(iter(timepoints.values())).iloc[3:, 0].values)

# Improved timepoint sorting: 'Baseline' first, then by numeric value in minutes (e.g., '25 min', '55 min', ...), then any non-numeric at the end
def extract_minutes(tp):
    if tp.strip().lower() == 'baseline':
        return -1
    match = re.match(r"(\d+)\s*min", tp.strip(), re.IGNORECASE)
    if match:
        return int(match.group(1))
    return float('inf')

def timepoint_sort_key(tp):
    if tp.strip().lower() == 'baseline':
        return (0, -1)
    minutes = extract_minutes(tp)
    if minutes != float('inf'):
        return (1, minutes)
    return (2, tp)

timepoint_labels = sorted(timepoints.keys(), key=timepoint_sort_key)

# Build long-format dataframe for all isotopes and timepoints
all_isotope_data = []
for timepoint in timepoint_labels:
    df = timepoints[timepoint]
    mes_cols = [col for col in df.columns if 'MES' in col]
    subset = df.iloc[3:, [0] + [df.columns.get_loc(col) for col in mes_cols]]
    subset.columns = ['metabolite'] + mes_cols
    melted = pd.melt(
        subset,
        id_vars=['metabolite'],
        value_vars=mes_cols,
        var_name='patient_code',
        value_name='value'
    )
    melted['value'] = pd.to_numeric(melted['value'], errors='coerce')
    melted['patient_id'] = melted['patient_code'].str.extract(r'MES(\d+)')[0].astype('Int64')
    melted = melted.dropna(subset=['patient_id'])
    melted['patient_id'] = melted['patient_id'].astype(int)
    melted['timepoint'] = timepoint
    melted['isotope'] = melted['patient_code'].str.extract(r'M\+?(\d+)')[0].astype(str)
    melted['metabolite_isotope'] = melted['metabolite'] + '_M' + melted['isotope']
    all_isotope_data.append(melted)

combined_data = pd.concat(all_isotope_data, ignore_index=True)
# Ensure timepoint column is categorical with the correct order
combined_data['timepoint'] = pd.Categorical(combined_data['timepoint'], categories=timepoint_labels, ordered=True)
combined_data = combined_data.sort_values(['patient_id', 'timepoint'])

# Wide format: each row is a unique (patient_id, timepoint), columns are metabolite_isotope
wide_data = combined_data.pivot_table(
    index=['patient_id', 'timepoint'],
    columns='metabolite_isotope',
    values='value'
).reset_index()

# Merge frailty category as numeric code (cat code)
basic_data = basic_data.sort_values('Participant')
wide_data['patient_id'] = wide_data['patient_id'].astype(int)
wide_data = wide_data.sort_values('patient_id')
wide_data = wide_data.merge(
    basic_data[['Participant', 'Frailty category']].rename(columns={'Participant': 'patient_id'}),
    on='patient_id',
    how='left'
)

# Convert 'Frailty category' to categorical and use cat.codes (0 for Non-frail, 1 for Frail)
wide_data['Frailty category'] = pd.Categorical(wide_data['Frailty category'])
wide_data['Frailty category'] = wide_data['Frailty category'].cat.codes

# Reorder columns: patient_id, Frailty category, timepoint, metabolites...
cols = wide_data.columns.tolist()
frailty_col = 'Frailty category'
if frailty_col in cols:
    cols.remove(frailty_col)
patient_id_index = cols.index('patient_id')
cols.insert(patient_id_index + 1, frailty_col)
wide_data = wide_data[cols]
# Ensure timepoint column is categorical with the correct order
wide_data['timepoint'] = pd.Categorical(wide_data['timepoint'], categories=timepoint_labels, ordered=True)
wide_data = wide_data.sort_values(['patient_id', 'timepoint'])

# Remove metabolites with >50% missingness (NaN or zero)
metabolite_cols = [col for col in wide_data.columns if col not in ['patient_id', 'timepoint', 'Frailty category']]
cols_to_remove = []
for col in metabolite_cols:
    values = wide_data[col]
    n_total = len(values)
    n_blank = values.isna().sum() + (values == 0).sum()
    if n_blank / n_total > 0.5:
        cols_to_remove.append(col)
if cols_to_remove:
    wide_data = wide_data.drop(columns=cols_to_remove)
metabolite_cols = [col for col in wide_data.columns if col not in ['patient_id', 'timepoint', 'Frailty category']]

# Impute missing/zero values as 1/5 of the limit of detection (LOD) for each metabolite,
# but only after the first detected (non-missing) time point for each metabolite in each patient
def impute_after_first_detected(df, metabolite_cols):
    imputed = df.copy()
    for col in metabolite_cols:
        values = imputed[col]
        min_nonzero = values[(values > 0) & (~values.isna())].min()
        lod = min_nonzero / 5 if pd.notna(min_nonzero) and min_nonzero > 0 else 0
        for pid in imputed['patient_id'].unique():
            patient_mask = imputed['patient_id'] == pid
            patient_series = imputed.loc[patient_mask, col]
            first_valid_idx = patient_series.first_valid_index()
            if first_valid_idx is not None:
                after_first = patient_series.index.get_loc(first_valid_idx) + 1
                idx_to_impute = patient_series.index[after_first:]
                for idx in idx_to_impute:
                    val = imputed.at[idx, col]
                    if pd.isna(val) or val == 0:
                        imputed.at[idx, col] = lod
    return imputed

wide_data = impute_after_first_detected(wide_data, metabolite_cols)

# Log10 transformation of metabolite columns
for col in metabolite_cols:
    wide_data[col] = np.log10(wide_data[col].replace(0, np.nan))

# Extract frailty info for group_data as needed for TCAM analysis (as numeric code)
group_data = wide_data[['patient_id', 'Frailty category']].drop_duplicates().set_index('patient_id')

# Define color mappings for frailty categories (numeric codes: 0=Non-frail, 1=Frail)
group_colors = {0: '#66B2FF', 1: '#FF9999'}


def get_base_metabolite_name(metabolite):
    return metabolite.split('_')[0]

def standardize_metabolite_name(metabolite):
    return metabolite.replace('-', '').replace(' ', '').lower()

def map_metabolites_to_kegg_ids(metabolite_cols, k):
    metabolite_kegg_ids = {}
    unmapped_metabolites = []
    for metabolite in metabolite_cols:
        cleaned_metabolite = metabolite.replace(',', ' ').replace('  ', ' ').strip()
        std_metabolite = standardize_metabolite_name(metabolite)
        kegg_id = None
        base_metabolite = get_base_metabolite_name(metabolite)
        try:
            result = k.find("compound", base_metabolite)
            if result and isinstance(result, str) and result.strip():
                first_line = result.strip().split('\n')[0]
                if '\t' in first_line:
                    kegg_id = first_line.split('\t')[0]
                    if kegg_id.startswith('cpd:'):
                        kegg_id = kegg_id.replace('cpd:', '')
        except Exception:
            pass
        if not kegg_id and cleaned_metabolite != metabolite:
            base_cleaned_metabolite = get_base_metabolite_name(cleaned_metabolite)
            try:
                result = k.find("compound", base_cleaned_metabolite)
                if result and isinstance(result, str) and result.strip():
                    first_line = result.strip().split('\n')[0]
                    if '\t' in first_line:
                        kegg_id = first_line.split('\t')[0]
                        if kegg_id.startswith('cpd:'):
                            kegg_id = kegg_id.replace('cpd:', '')
            except Exception:
                pass
        if not kegg_id and ',' in metabolite:
            parts = [part.strip() for part in metabolite.split(',')]
            for part in parts:
                if part and len(part) > 3:
                    try:
                        result = k.find("compound", part)
                        if result and isinstance(result, str) and result.strip():
                            first_line = result.strip().split('\n')[0]
                            if '\t' in first_line:
                                kegg_id = first_line.split('\t')[0]
                                if kegg_id.startswith('cpd:'):
                                    kegg_id = kegg_id.replace('cpd:', '')
                                if kegg_id:
                                    break
                    except Exception:
                        continue
        if kegg_id:
            metabolite_kegg_ids[metabolite] = kegg_id
        else:
            unmapped_metabolites.append(metabolite)
    if unmapped_metabolites:
        print(f"Could not map {len(unmapped_metabolites)} metabolites: {unmapped_metabolites}")
    return metabolite_kegg_ids, unmapped_metabolites


# --- Pathway mapping and enrichment with metabolite count in pathway ---
print("\nQuerying KEGG pathways for mapped metabolites...")
metabolite_to_pathways = {}
pathway_to_metabolites = {}
pathway_names = {}

kegg_service = KEGG()
kegg_service.organism = "hsa"
metabolite_kegg_ids, unmapped_metabolites = map_metabolites_to_kegg_ids(metabolite_cols, kegg_service)
for metabolite, kegg_id in metabolite_kegg_ids.items():
    try:
        compound_info = kegg_service.get(kegg_id)
        if not isinstance(compound_info, str):
            continue
        lines = compound_info.split('\n')
        parsing_pathways = False
        for line in lines:
            if line.startswith('PATHWAY'):
                parsing_pathways = True
                pathway_line = line.replace('PATHWAY', '').strip()
                if pathway_line:
                    parts = pathway_line.split()
                    if parts:
                        pathway_id = parts[0]
                        pathway_name = " ".join(parts[1:]) if len(parts) > 1 else ""
                        metabolite_to_pathways.setdefault(metabolite, []).append(pathway_id)
                        pathway_to_metabolites.setdefault(pathway_id, set()).add(metabolite)
                        if pathway_id not in pathway_names:
                            pathway_names[pathway_id] = pathway_name
            elif parsing_pathways and line.startswith(' '):
                pathway_line = line.strip()
                if pathway_line:
                    parts = pathway_line.split()
                    if parts:
                        pathway_id = parts[0]
                        pathway_name = " ".join(parts[1:]) if len(parts) > 1 else ""
                        metabolite_to_pathways.setdefault(metabolite, []).append(pathway_id)
                        pathway_to_metabolites.setdefault(pathway_id, set()).add(metabolite)
                        if pathway_id not in pathway_names:
                            pathway_names[pathway_id] = pathway_name
            elif parsing_pathways and not line.startswith(' '):
                break
    except Exception as e:
        continue

# Show pathway summary with metabolite count
print("\nPathway summary (with metabolite count in pathway):")
for pid, mets in pathway_to_metabolites.items():
    pname = pathway_names.get(pid, "")
    print(f"{pid} ({pname}): {len(mets)} mapped metabolites")


def get_baseline_timepoint(wide_data):
    timepoints = sorted(wide_data['timepoint'].unique())
    for tp in timepoints:
        if 'baseline' in str(tp).lower():
            return tp, timepoints
    return timepoints[0], timepoints

def compute_deltas_from_baseline(wide_data, metabolite_cols, timepoints, baseline_tp):
    delta_records = []
    for tp in timepoints:
        if tp == baseline_tp:
            continue
        for pid in wide_data['patient_id'].unique():
            baseline_row = wide_data[(wide_data['patient_id'] == pid) & (wide_data['timepoint'] == baseline_tp)]
            tp_row = wide_data[(wide_data['patient_id'] == pid) & (wide_data['timepoint'] == tp)]
            if baseline_row.empty or tp_row.empty:
                continue
            for col in metabolite_cols:
                baseline_val = baseline_row.iloc[0][col]
                tp_val = tp_row.iloc[0][col]
                if pd.notna(baseline_val) and pd.notna(tp_val):
                    delta = tp_val - baseline_val
                    delta_records.append({
                        "patient_id": pid,
                        "timepoint": tp,
                        "metabolite": col,
                        "delta": delta
                    })
    return pd.DataFrame(delta_records)

# Usage example (assuming bioservices KEGG object is available as `k`):
try:
    from bioservices import KEGG
    k = KEGG()
    k.organism = "hsa"
except ImportError as e:
    print("bioservices is not installed. Please install it to use KEGG mapping.")
    k = None

if k is not None:
    # Map metabolites to KEGG IDs
    metabolite_kegg_ids, unmapped_metabolites = map_metabolites_to_kegg_ids(metabolite_cols, k)
    if unmapped_metabolites:
        print(f"Could not map {len(unmapped_metabolites)} metabolites: {unmapped_metabolites}")

    # Compute deltas from baseline
    baseline_tp, timepoints = get_baseline_timepoint(wide_data)
    delta_df = compute_deltas_from_baseline(wide_data, metabolite_cols, timepoints, baseline_tp)

    # Compute mean deltas and perform t-tests for each metabolite/timepoint vs baseline
    import scipy.stats as stats

    mean_deltas = delta_df.groupby(['timepoint', 'metabolite'])['delta'].mean().reset_index()
    pval_matrix = np.full((len(metabolite_cols), len(timepoints)-1), np.nan)
    test_matrix = np.full((len(metabolite_cols), len(timepoints)-1), '', dtype=object)
    count_matrix = np.full((len(metabolite_cols), len(timepoints)-1), np.nan)
    metabolite_idx = {met: i for i, met in enumerate(metabolite_cols)}
    timepoint_idx = {tp: i for i, tp in enumerate([tp for tp in timepoints if tp != baseline_tp])}

    for m in metabolite_cols:
        for t in [tp for tp in timepoints if tp != baseline_tp]:
            # Get deltas for this metabolite and timepoint
            vals = delta_df[(delta_df['metabolite'] == m) & (delta_df['timepoint'] == t)]['delta']
            # Test if mean delta is significantly different from zero (one-sample t-test)
            count_matrix[metabolite_idx[m], timepoint_idx[t]] = len(vals)
            if len(vals) > 1:
                tstat, pval = stats.ttest_1samp(vals, 0, nan_policy='omit')
                pval_matrix[metabolite_idx[m], timepoint_idx[t]] = pval
                test_matrix[metabolite_idx[m], timepoint_idx[t]] = f"t={tstat:.2f}"
            elif len(vals) == 1:
                # Not enough data for t-test
                pval_matrix[metabolite_idx[m], timepoint_idx[t]] = np.nan
                test_matrix[metabolite_idx[m], timepoint_idx[t]] = "n/a"
            else:
                pval_matrix[metabolite_idx[m], timepoint_idx[t]] = np.nan
                test_matrix[metabolite_idx[m], timepoint_idx[t]] = "n/a"

    # Create volcano plots (scatter plots) for each timepoint
    import os
    from pathlib import Path
    
    # Create results directory if it doesn't exist
    results_dir = Path("results/pathway_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    plot_timepoints = [tp for tp in timepoints if tp != baseline_tp]
    
    # Create subplots for each timepoint
    fig, axes = plt.subplots(1, len(plot_timepoints), figsize=(6*len(plot_timepoints), 8))
    if len(plot_timepoints) == 1:
        axes = [axes]
    
    for idx, tp in enumerate(plot_timepoints):
        ax = axes[idx]
        
        # Get data for this timepoint
        tp_data = mean_deltas[mean_deltas['timepoint'] == tp].copy()
        
        # Calculate p-values for this timepoint
        tp_data['p_value'] = tp_data['metabolite'].map(
            dict(zip(metabolite_cols, pval_matrix[:, timepoint_idx[tp]]))
        )
        tp_data['-log10_p'] = -np.log10(tp_data['p_value'])
        
        # Define significance threshold (p < 0.05)
        sig_threshold = -np.log10(0.05)
        
        # Create scatter plot
        significant = tp_data['p_value'] < 0.05
        not_significant = tp_data['p_value'] >= 0.05
        
        # Plot non-significant points in grey
        if not_significant.any():
            ax.scatter(tp_data.loc[not_significant, 'delta'], 
                      tp_data.loc[not_significant, '-log10_p'], 
                      alpha=0.6, color='grey', s=30, label='Not significant')
        
        # Plot significant points in red
        if significant.any():
            ax.scatter(tp_data.loc[significant, 'delta'], 
                      tp_data.loc[significant, '-log10_p'], 
                      alpha=0.8, color='red', s=40, label='Significant (p<0.05)')
            
            # Add labels for significant metabolites
            for _, row in tp_data[significant].iterrows():
                ax.annotate(row['metabolite'], 
                           (row['delta'], row['-log10_p']),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, alpha=0.8, color='darkred')
        
        # Add significance threshold line
        ax.axhline(y=sig_threshold, color='red', linestyle='--', alpha=0.7, 
                  label=f'p=0.05 threshold')
        
        # Add zero line for reference
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # Customize plot
        ax.set_xlabel('Mean Delta from Baseline')
        ax.set_ylabel('-log10(p-value)')
        ax.set_title(f'Metabolite Delta Analysis: Baseline to {tp}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set reasonable axis limits
        if len(tp_data) > 0:
            x_range = tp_data['delta'].max() - tp_data['delta'].min()
            y_range = tp_data['-log10_p'].max() - tp_data['-log10_p'].min()
            ax.set_xlim(tp_data['delta'].min() - 0.1*x_range, tp_data['delta'].max() + 0.1*x_range)
            ax.set_ylim(0, tp_data['-log10_p'].max() + 0.1*y_range)
    
    plt.tight_layout()
    plt.savefig(results_dir / 'metabolite_delta_volcano_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Volcano plots saved as '{results_dir / 'metabolite_delta_volcano_plots.png'}'")

