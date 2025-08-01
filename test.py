import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import os 
import warnings
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler

#Everything that doesn't work that I need to do is in here
#Rolling Window PCA
#DTW
#PERMANOVA
#Voilin Plots

# Define file paths
data_dir = Path("/cis/home/iessien1/Documents/MES_FLUX/For Ime")
basic_data = pd.read_excel(data_dir / "Cumulative Enrollment Data - Pilot Le updated Nov 2022 - Copy sent to Reyhan deidentified (1).xlsx")
timepoints_file = data_dir / "All timepoints MES.xlsx"

# Create output directory for rankings
output_dir = Path("/cis/home/iessien1/Documents/MES_FLUX/results/rankings")
os.makedirs(output_dir, exist_ok=True)

# Load all sheets from the Excel file
all_sheets = pd.ExcelFile(timepoints_file).sheet_names
timepoints = {sheet_name: pd.read_excel(timepoints_file, sheet_name=sheet_name) for sheet_name in all_sheets}

# Get metabolite labels from first sheet (starting from row 3)
metabolite_labels = list(next(iter(timepoints.values())).iloc[3:, 0].values)
# Create ordered timepoint labels with Baseline first, then numbered timepoints in order
timepoint_labels = ['Baseline'] + sorted([tp for tp in timepoints.keys() if tp != 'Baseline'], 
                                        key=lambda x: int(x) if x.isdigit() else float('inf'))

# Process all timepoints at once
all_isotope_data = []

for timepoint in timepoint_labels:
    df = timepoints[timepoint]
    
    # Extract MES columns
    mes_cols = [col for col in df.columns if 'MES' in col]
    
    # Create a subset with only metabolite names and MES columns
    subset = df.iloc[3:, [0] + [df.columns.get_loc(col) for col in mes_cols]]
    subset.columns = ['metabolite'] + mes_cols
    
    # Use melt to reshape the data more efficiently
    melted_data = pd.melt(
        subset, 
        id_vars=['metabolite'],
        value_vars=mes_cols,
        var_name='patient_code',
        value_name='value'
    )
    
    # Extract patient_id and isotope information
    melted_data['patient_id'] = melted_data['patient_code'].str.extract(r'MES(\d+)').astype(int)
    melted_data['isotope'] = 'M' + melted_data['patient_code'].str.extract(r'M\+(\d+)').astype(str)
    melted_data['timepoint'] = timepoint
    melted_data['metabolite_isotope'] = melted_data['metabolite'] + '_' + melted_data['isotope']
    
    # Add to our collection
    all_isotope_data.append(melted_data)

# Combine all data
combined_data = pd.concat(all_isotope_data, ignore_index=True)

# Convert values to numeric
combined_data['value'] = pd.to_numeric(combined_data['value'], errors='coerce')

# Filter for at least 50% coverage per metabolite/isotope
mask = combined_data.groupby(['metabolite', 'isotope'])['value'].transform(lambda x: x.notna().mean()) >= 0.5
processed_data = combined_data[mask].dropna(subset=['value'])

filtered_out = set(combined_data['metabolite']) - set(processed_data['metabolite'])
print("\nMetabolites filtered out due to insufficient coverage:")
for metabolite in sorted(filtered_out):
    print(f"- {metabolite}")

# Map frailty categories
frailty_mapping = {1: 'Non-frail', 2: 'Frail'}
# Use 'Participant' instead of 'patient_id' for the basic_data
group_data = basic_data[['Participant', 'Frailty category']].copy()
group_data['Frailty category'] = pd.Categorical(
    group_data['Frailty category'].map(frailty_mapping)
)

# Merge frailty data with processed data
analysis_df = processed_data.merge(
    group_data.rename(columns={'Participant': 'patient_id'}),
    on='patient_id',
    how='left'
)

# Pivot to wide format
final_data = analysis_df.pivot(index=['patient_id', 'timepoint'], columns='metabolite_isotope', values='value').reset_index()

# Apply LOD (limit of detection) imputation for each column
for col in final_data.columns:
    if col not in ['patient_id', 'timepoint']:
        nonzero = final_data[col][final_data[col] > 0]
        if len(nonzero) > 0:
            lod = np.min(nonzero) / 5
            final_data[col] = final_data[col].fillna(lod)

print("\nProcessed Data Summary:")
print("-" * 50)
print(f"Number of timepoints: {final_data['timepoint'].nunique()}")
print(f"Number of patients: {final_data['patient_id'].nunique()}")
print(f"Total number of data points: {len(final_data)}")

# Calculate basic demographics
frail_stats = basic_data[basic_data['Frailty category'] == 2]
non_frail_stats = basic_data[basic_data['Frailty category'] == 1]

# Create summary statistics
summary_stats = {
    'Frail': {
        'count': len(frail_stats),
        'age': {
            'median': frail_stats['Age'].median(),
            'range': f"({frail_stats['Age'].min()}-{frail_stats['Age'].max()})"
        },
        'Gender': {
            'male': len(frail_stats[frail_stats['Gender'] == 'Male']),
            'female': len(frail_stats[frail_stats['Gender'] == 'Female'])
        },
        'Race': frail_stats['Race'].value_counts().to_dict(),
        'BMI': {
            'median': frail_stats['BMI'].median(),
            'range': f"({frail_stats['BMI'].min():.1f}-{frail_stats['BMI'].max():.1f})"
        },
        'Grip (Dominant)': {
            'median': frail_stats['Grip (Dominant)'].median(),
            'range': f"({frail_stats['Grip (Dominant)'].min():.1f}-{frail_stats['Grip (Dominant)'].max():.1f})"
        },
        'Walk (avg)': {
            'median': frail_stats['Walk (avg)'].median(),
            'range': f"({frail_stats['Walk (avg)'].min():.1f}-{frail_stats['Walk (avg)'].max():.1f})"
        }
    },
    'Non-frail': {
        'count': len(non_frail_stats),
        'age': {
            'median': non_frail_stats['Age'].median(),
            'range': f"({non_frail_stats['Age'].min()}-{non_frail_stats['Age'].max()})"
        },
        'Gender': {
            'male': len(non_frail_stats[non_frail_stats['Gender'] == 'Male']),
            'female': len(non_frail_stats[non_frail_stats['Gender'] == 'Female'])
        },
        'Race': non_frail_stats['Race'].value_counts().to_dict(),
        'BMI': {
            'median': non_frail_stats['BMI'].median(),
            'range': f"({non_frail_stats['BMI'].min():.1f}-{non_frail_stats['BMI'].max():.1f})"
        },
        'Grip (Dominant)': {
            'median': non_frail_stats['Grip (Dominant)'].median(),
            'range': f"({non_frail_stats['Grip (Dominant)'].min():.1f}-{non_frail_stats['Grip (Dominant)'].max():.1f})"
        },
        'Walk (avg)': {
            'median': non_frail_stats['Walk (avg)'].median(),
            'range': f"({non_frail_stats['Walk (avg)'].min():.1f}-{non_frail_stats['Walk (avg)'].max():.1f})"
        }
    }
}

# Print summary statistics
print("\nDemographic Summary:")
print("-" * 50)
for category in ['Frail', 'Non-frail']:
    stats = summary_stats[category]
    print(f"\n{category} (n={stats['count']}):")
    print(f"Age: Median {stats['age']['median']:.1f} years {stats['age']['range']}")
    print(f"Gender: {stats['Gender']['male']} Male, {stats['Gender']['female']} Female")
    print("Race distribution:")
    for race, count in stats['Race'].items():
        print(f"  - {race}: {count}")
    print(f"BMI: Median {stats['BMI']['median']:.1f} {stats['BMI']['range']}")
    print(f"Grip Strength: Median {stats['Grip (Dominant)']['median']:.1f} kg {stats['Grip (Dominant)']['range']}")
    print(f"Walking Speed: Median {stats['Walk (avg)']['median']:.1f} m/s {stats['Walk (avg)']['range']}")


# PERMANOVA Analysis with Normalized Data
from skbio.stats.distance import DistanceMatrix
from skbio.stats.distance import permanova
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


# Normalize the data using StandardScaler (z-score normalization)
scaler = StandardScaler()
normalized_data = scaler.fit_transform(final_data)

# Create distance matrix object using normalized data
dm = DistanceMatrix(pairwise_distances(normalized_data, metric='euclidean'), 
                   ids=[str(i) for i in range(len(normalized_data))])

# Perform PERMANOVA with 9999 permutations
results = permanova(dm, group_labels, permutations=9999)

# Extract PERMANOVA statistics
f_stat = results['test statistic']
p_value = results['p-value']
sample_size = results['sample size']
num_groups = results['number of groups']

# Create PERMANOVA results visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: F-statistic and p-value visualization
categories = ['F-statistic', 'P-value']
values = [f_stat, p_value]
colors = ['#FF6B6B', '#4ECDC4']

bars = ax1.bar(categories, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Value', fontsize=12)
ax1.set_title('PERMANOVA Test Statistics\n(Normalized Data)', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.01,
             f'{value:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Add significance line
if p_value < 0.05:
    ax1.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='α = 0.05')
    ax1.legend()

# Plot 2: Sample composition
group_counts = pd.Series(group_labels).value_counts()
wedges, texts, autotexts = ax2.pie(group_counts.values, labels=group_counts.index, 
                                   autopct='%1.1f%%', startangle=90,
                                   colors=['#FF9999', '#66B2FF'], explode=(0.05, 0.05))
ax2.set_title(f'Sample Composition\n(n={sample_size}, groups={num_groups})', 
              fontsize=14, fontweight='bold')

# Enhance pie chart text
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# Format statistics text
stats_text = (
    f"PERMANOVA Results (Normalized Data):\n"
    f"Sample size: {sample_size}\n"
    f"Number of groups: {num_groups}\n"
    f"F-statistic: {f_stat:.4f} (p={p_value:.4f})\n"
    f"F1: {rounded_expvar[0]}% (t={f1_ttest.statistic:.4f}, p={f1_ttest.pvalue:.4f})\n"
    f"F5: {rounded_expvar[4]}% (t={f5_ttest.statistic:.4f}, p={f5_ttest.pvalue:.4f})"
)

plt.figtext(0.5, 0.01, stats_text, ha='center', fontsize=10, 
            bbox=dict(facecolor='lightgray', alpha=0.8, boxstyle='round,pad=0.5'))

plt.tight_layout()
plt.subplots_adjust(bottom=0.15)
plt.savefig('permanova_results.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\nPERMANOVA Results (Normalized Data):")
print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_value:.4f}")
print(f"Sample size: {sample_size}")
print(f"Number of groups: {num_groups}")




