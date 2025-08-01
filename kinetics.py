"""
Kinetic Modeling Framework for 13C Tracer Metabolomics Data
===========================================================

A Python implementation inspired by MCMCFlux for Bayesian kinetic modeling
of stable isotope resolved metabolomics (SIRM) data, specifically designed
for the MES_FLUX project analyzing 13C6-glucose tracer studies in frailty.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.integrate import odeint, solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Callable, Union
import warnings
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
from tqdm import tqdm
import pickle
import json
import requests
import io
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load existing data (keeping the original data loading code)
import re
import pingouin as pg
from pathlib import Path

# Define file paths
data_dir = Path("/cis/home/iessien1/Documents/MES_FLUX/For Ime")
basic_data = pd.read_excel(data_dir / "Cumulative Enrollment Data - Pilot Le updated Nov 2022 - Copy sent to Reyhan deidentified (1).xlsx")
timepoints_file = data_dir / "All timepoints MES.xlsx"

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

# Map frailty categories
frailty_mapping = {1: 'Non-frail', 2: 'Frail'}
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

# =============================================
# Metabolite Mapping System for SABIO-RK Integration
# =============================================

class MetaboliteMappingSystem:
    """
    Comprehensive metabolite mapping system that integrates:
    1. flux.txt database mappings
    2. BioServices (KEGG, ChEBI) 
    3. SABIO-RK for kinetic parameters
    """
    
    def __init__(self, flux_data_path: str = None):
        self.flux_data = self._load_flux_data(flux_data_path)
        
        # Mapping dictionaries
        self.metabolite_to_kegg = {}
        self.metabolite_to_chebi = {}
        self.metabolite_to_standardized = {}
        self.standardized_to_metabolite = {}
        self.metabolite_aliases = {}  # Store all name variations
        
        # Build initial mappings from flux.txt
        self._build_flux_mappings()
        
    def _load_flux_data(self, flux_data_path: str = None) -> pd.DataFrame:
        """Load flux.txt data if available."""
        if flux_data_path is None:
            # Try to load from the provided flux.txt data
            try:
                return pd.read_csv("flux.txt", sep="\t")
            except FileNotFoundError:
                logger.warning("flux.txt not found. Proceeding without flux data mappings.")
                return pd.DataFrame()
        else:
            try:
                return pd.read_csv(flux_data_path, sep="\t")
            except Exception as e:
                logger.warning(f"Could not load flux data from {flux_data_path}: {e}")
                return pd.DataFrame()
    

    
    def _standardize_metabolite_name(self, name: str) -> str:
        """Standardize metabolite names for consistent SABIO-RK mapping."""
        if not isinstance(name, str):
            return ""
        
        # Convert to lowercase and handle common variations
        name = name.lower().strip()
        
        # Handle Greek letters - convert to full names for SABIO-RK
        greek_replacements = {
            'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'δ': 'delta',
            'α-': 'alpha-', 'β-': 'beta-', 'γ-': 'gamma-', 'δ-': 'delta-',
            'alpha ': 'alpha-', 'beta ': 'beta-', 'gamma ': 'gamma-', 'delta ': 'delta-'
        }
        
        for greek, replacement in greek_replacements.items():
            name = name.replace(greek, replacement)
        
        # Handle common metabolite name variations for SABIO-RK
        name_replacements = {
            'glucose-6-phosphate': 'glucose 6-phosphate',
            'fructose-6-phosphate': 'fructose 6-phosphate', 
            'fructose-1,6-bisphosphate': 'fructose 1,6-bisphosphate',
            'glyceraldehyde-3-phosphate': 'glyceraldehyde 3-phosphate',
            'phosphoenolpyruvate': 'phosphoenolpyruvic acid',
            'alpha ketoglutarate': 'alpha-ketoglutarate',
            'alpha-ketoglutarate': '2-oxoglutarate',
            'acetyl-coa': 'acetyl coenzyme a',
            'succinate': 'succinic acid',
            'malate': 'malic acid',
            'pyruvate': 'pyruvic acid',
            'citrate': 'citric acid',
            'oxaloacetate': 'oxaloacetic acid'
        }
        
        for original, replacement in name_replacements.items():
            if original in name:
                name = name.replace(original, replacement)
        
        # Clean up extra spaces and punctuation
        name = re.sub(r'[_\-]+', ' ', name)  # Replace underscores and hyphens with spaces
        name = re.sub(r'\s+', ' ', name).strip()  # Remove extra spaces
        
        return name
    
    def _generate_name_variants(self, name: str) -> List[str]:
        """Generate multiple name variants for SABIO-RK searching."""
        variants = [name]  # Start with original name
        
        # Add standardized version
        std_name = self._standardize_metabolite_name(name)
        if std_name != name:
            variants.append(std_name)
        
        # Add common biochemical name variations
        if 'glucose' in name.lower():
            variants.extend(['d-glucose', 'dextrose', 'glucose'])
        
        if 'pyruvate' in name.lower():
            variants.extend(['pyruvic acid', 'pyruvate'])
            
        if 'citrate' in name.lower():
            variants.extend(['citric acid', 'citrate'])
            
        if 'alpha' in name.lower() or 'α' in name:
            # Add both alpha and α versions
            alpha_variant = name.replace('alpha', 'α').replace('α', 'alpha')
            variants.append(alpha_variant)
            
        if 'ketoglutarate' in name.lower():
            variants.extend(['2-oxoglutarate', 'alpha-ketoglutarate', 'α-ketoglutarate'])
            
        if 'acetyl' in name.lower() and 'coa' in name.lower():
            variants.extend(['acetyl-coa', 'acetyl coenzyme a', 'acetylcoa'])
        
        # Remove duplicates while preserving order
        unique_variants = []
        for variant in variants:
            if variant not in unique_variants:
                unique_variants.append(variant)
                
        return unique_variants
    
    def _build_flux_mappings(self):
        """Build initial mappings from flux.txt data."""
        if self.flux_data.empty:
            logger.warning("No flux.txt data available for metabolite mappings")
            return
            
        logger.info("Building mappings from flux.txt...")
        
        for idx, row in self.flux_data.iterrows():
            kegg_id = row.get("KEGG_ID")
            chebi_id = row.get("CHEBI_ID")
            standardized_name = row.get("Standardized name")
            
            # Collect all name variations for this metabolite
            all_names = []
            
            # Process both input and standardized names
            for key in ["Input name", "Standardized name"]:
                names = row.get(key)
                if pd.notna(names) and names not in ['-', '']:
                    for name in str(names).split(','):
                        name = name.strip()
                        if name and name not in all_names:
                            all_names.append(name)
            
            # For each name, create mappings and generate variants
            for name in all_names:
                # Generate name variants for SABIO-RK searching
                variants = self._generate_name_variants(name)
                
                # Store all variants for this metabolite
                if name not in self.metabolite_aliases:
                    self.metabolite_aliases[name] = set()
                self.metabolite_aliases[name].update(variants)
                
                # Map to standardized form
                if standardized_name and pd.notna(standardized_name) and standardized_name != '-':
                    self.metabolite_to_standardized[name] = standardized_name
                    self.standardized_to_metabolite[standardized_name] = name
                
                # Map to database IDs
                if pd.notna(kegg_id) and kegg_id not in ['-', '']:
                    self.metabolite_to_kegg[name] = kegg_id
                    for variant in variants:
                        self.metabolite_to_kegg[variant] = kegg_id
                
                if pd.notna(chebi_id) and chebi_id not in ['-', '']:
                    self.metabolite_to_chebi[name] = chebi_id
                    for variant in variants:
                        self.metabolite_to_chebi[variant] = chebi_id
        
        logger.info(f"Built mappings for {len(self.metabolite_aliases)} metabolites from flux.txt")
        logger.info(f"Total KEGG mappings: {len(set(self.metabolite_to_kegg.values()))}")
        logger.info(f"Total ChEBI mappings: {len(set(self.metabolite_to_chebi.values()))}")
    
    def get_kegg_id(self, metabolite_name: str) -> Optional[str]:
        """Get KEGG ID for a metabolite from flux.txt mappings."""
        # Try direct mapping from flux.txt
        if metabolite_name in self.metabolite_to_kegg:
            return self.metabolite_to_kegg[metabolite_name]
        
        # Try standardized name
        std_name = self._standardize_metabolite_name(metabolite_name)
        if std_name in self.metabolite_to_kegg:
            return self.metabolite_to_kegg[std_name]
        
        # Try name variants
        variants = self._generate_name_variants(metabolite_name)
        for variant in variants:
            if variant in self.metabolite_to_kegg:
                return self.metabolite_to_kegg[variant]
        
        return None
    
    def get_chebi_id(self, metabolite_name: str) -> Optional[str]:
        """Get ChEBI ID for a metabolite from flux.txt mappings."""
        # Try direct mapping from flux.txt
        if metabolite_name in self.metabolite_to_chebi:
            return self.metabolite_to_chebi[metabolite_name]
        
        # Try standardized name
        std_name = self._standardize_metabolite_name(metabolite_name)
        if std_name in self.metabolite_to_chebi:
            return self.metabolite_to_chebi[std_name]
        
        # Try name variants
        variants = self._generate_name_variants(metabolite_name)
        for variant in variants:
            if variant in self.metabolite_to_chebi:
                return self.metabolite_to_chebi[variant]
        
        return None
    
    def query_sabio_rk(self, metabolite_name: str = None, ec_number: str = None, 
                      organism: str = "Homo sapiens") -> pd.DataFrame:
        """
        Query SABIO-RK for kinetic parameters using cleaned metabolite names and flux.txt data.
        """
        QUERY_URL = 'https://sabiork.h-its.org/sabioRestWebServices/kineticlawsExportTsv'
        
        # Build query dictionary
        query_dict = {"Organism": f'"{organism}"'}
        
        if metabolite_name:
            # Get all name variants from flux.txt and generate additional ones
            names_to_try = self._generate_name_variants(metabolite_name)
            
            # Add flux.txt standardized name if available
            if metabolite_name in self.metabolite_to_standardized:
                std_name = self.metabolite_to_standardized[metabolite_name]
                if std_name not in names_to_try:
                    names_to_try.append(std_name)
            
            # Add all aliases from flux.txt
            if metabolite_name in self.metabolite_aliases:
                for alias in self.metabolite_aliases[metabolite_name]:
                    if alias not in names_to_try:
                        names_to_try.append(alias)
            
            logger.info(f"Trying {len(names_to_try)} name variants for '{metabolite_name}': {names_to_try[:5]}...")
            
            # Try each name variation as substrate
            for name_variant in names_to_try:
                if name_variant:
                    query_dict_temp = query_dict.copy()
                    query_dict_temp["Substrate"] = f'"{name_variant}"'
                    
                    if ec_number:
                        query_dict_temp["ECNumber"] = f'"{ec_number}"'
                    
                    result = self._execute_sabio_query(query_dict_temp)
                    if not result.empty:
                        logger.info(f"✓ Found SABIO-RK data for substrate '{name_variant}' (original: '{metabolite_name}')")
                        return result
            
            # Try each name variation as product
            for name_variant in names_to_try:
                if name_variant:
                    query_dict_temp = query_dict.copy()
                    query_dict_temp["Product"] = f'"{name_variant}"'
                    
                    if ec_number:
                        query_dict_temp["ECNumber"] = f'"{ec_number}"'
                    
                    result = self._execute_sabio_query(query_dict_temp)
                    if not result.empty:
                        logger.info(f"✓ Found SABIO-RK data for product '{name_variant}' (original: '{metabolite_name}')")
                        return result
            
            # Try with AnyRole if available
            for name_variant in names_to_try[:3]:  # Limit to first 3 variants for AnyRole
                if name_variant:
                    query_dict_temp = query_dict.copy()
                    query_dict_temp["AnyRole"] = f'"{name_variant}"'
                    
                    if ec_number:
                        query_dict_temp["ECNumber"] = f'"{ec_number}"'
                    
                    result = self._execute_sabio_query(query_dict_temp)
                    if not result.empty:
                        logger.info(f"✓ Found SABIO-RK data for any role '{name_variant}' (original: '{metabolite_name}')")
                        return result
        
        # If only EC number provided
        elif ec_number:
            query_dict["ECNumber"] = f'"{ec_number}"'
            return self._execute_sabio_query(query_dict)
        
        return pd.DataFrame()
    
    def _execute_sabio_query(self, query_dict: Dict[str, str]) -> pd.DataFrame:
        """Execute a SABIO-RK query."""
        QUERY_URL = 'https://sabiork.h-its.org/sabioRestWebServices/kineticlawsExportTsv'
        
        query_string = ' AND '.join([f'{k}:{v}' for k, v in query_dict.items()])
        
        fields = [
            'EntryID', 'ECNumber', 'Parameter.type', 'Parameter.startValue', 
            'Parameter.endValue', 'Parameter.unit', 'Substrate', 'Product', 
            'Organism', 'UniprotID', 'KineticMechanismType'
        ]
        
        query = {'fields[]': fields, 'q': query_string}
        
        try:
            response = requests.post(QUERY_URL, params=query, timeout=30)
            response.raise_for_status()
            
            if response.text:
                df = pd.read_csv(io.StringIO(response.text), sep='\t')
                logger.info(f"SABIO-RK query returned {len(df)} entries for: {query_dict}")
                return df
            else:
                logger.info(f"No SABIO-RK data found for: {query_dict}")
                return pd.DataFrame()
                
        except requests.exceptions.RequestException as e:
            logger.warning(f"SABIO-RK query failed for {query_dict}: {e}")
            return pd.DataFrame()
    
    def get_kinetic_parameters(self, metabolite_name: str, parameter_type: str = "Km", 
                             ec_number: str = None) -> Dict[str, float]:
        """
        Get kinetic parameters for a metabolite from SABIO-RK.
        
        Args:
            metabolite_name: Name of the metabolite
            parameter_type: Type of parameter (Km, kcat, Vmax, etc.)
            ec_number: Optional EC number to filter results
            
        Returns:
            Dictionary with parameter statistics (mean, median, std, count)
        """
        # Query SABIO-RK
        sabio_data = self.query_sabio_rk(metabolite_name, ec_number)
        
        if sabio_data.empty:
            logger.warning(f"No SABIO-RK data found for {metabolite_name}")
            return {}
        
        # Filter for specific parameter type
        param_data = sabio_data[sabio_data['Parameter.type'] == parameter_type]
        
        if param_data.empty:
            logger.warning(f"No {parameter_type} parameters found for {metabolite_name}")
            return {}
        
        # Extract numerical values
        values = pd.to_numeric(param_data['Parameter.startValue'], errors='coerce').dropna()
        
        if values.empty:
            logger.warning(f"No valid numerical {parameter_type} values for {metabolite_name}")
            return {}
        
        # Calculate statistics
        stats = {
            'mean': float(values.mean()),
            'median': float(values.median()),
            'std': float(values.std()),
            'min': float(values.min()),
            'max': float(values.max()),
            'count': len(values),
            'unit': param_data['Parameter.unit'].mode().iloc[0] if not param_data['Parameter.unit'].empty else 'unknown'
        }
        
        logger.info(f"Found {len(values)} {parameter_type} values for {metabolite_name}: "
                   f"mean={stats['mean']:.4f}, std={stats['std']:.4f}")
        
        return stats

# =============================================
# Kinetic Modeling Framework
# =============================================

@dataclass
class KineticParameter:
    """Represents a kinetic parameter with prior information."""
    name: str
    value: float
    lower_bound: float = 0.0
    upper_bound: float = np.inf
    prior_mean: float = None
    prior_std: float = None
    description: str = ""
    
    def __post_init__(self):
        if self.prior_mean is None:
            self.prior_mean = self.value
        if self.prior_std is None:
            self.prior_std = self.value * 0.5  # 50% CV as default

@dataclass
class MetabolitePool:
    """Represents a metabolite pool in the network."""
    name: str
    atoms: int
    initial_concentration: float = 1.0
    is_input: bool = False
    is_output: bool = False
    description: str = ""

@dataclass
class Reaction:
    """Represents a metabolic reaction with atom transitions."""
    name: str
    substrates: List[str]
    products: List[str]
    stoichiometry: Dict[str, float]
    atom_mapping: Dict[str, str] = None
    reversible: bool = True
    enzyme: str = ""
    ec_number: str = ""

class MetabolicNetwork:
    """Represents a metabolic network for kinetic modeling."""
    
    def __init__(self):
        self.pools = {}
        self.reactions = {}
        self.parameters = {}
        
    def add_pool(self, pool: MetabolitePool):
        """Add a metabolite pool to the network."""
        self.pools[pool.name] = pool
        
    def add_reaction(self, reaction: Reaction):
        """Add a reaction to the network."""
        self.reactions[reaction.name] = reaction
        
    def add_parameter(self, parameter: KineticParameter):
        """Add a kinetic parameter to the network."""
        self.parameters[parameter.name] = parameter
        
    def get_stoichiometry_matrix(self) -> np.ndarray:
        """Generate stoichiometry matrix for the network."""
        pool_names = list(self.pools.keys())
        reaction_names = list(self.reactions.keys())
        
        S = np.zeros((len(pool_names), len(reaction_names)))
        
        for j, rxn_name in enumerate(reaction_names):
            reaction = self.reactions[rxn_name]
            for metabolite, coeff in reaction.stoichiometry.items():
                if metabolite in pool_names:
                    i = pool_names.index(metabolite)
                    S[i, j] = coeff
                    
        return S, pool_names, reaction_names

class ObjectiveFunction:
    """
    Objective function for kinetic parameter estimation.
    Quantifies discrepancy between model predictions and experimental data.
    """
    
    def __init__(self, model, experimental_data: pd.DataFrame, 
                 time_points: np.ndarray, initial_conditions: np.ndarray):
        self.model = model
        self.experimental_data = experimental_data
        self.time_points = time_points
        self.initial_conditions = initial_conditions
        self.pool_names = list(model.network.pools.keys())
        
    def sum_of_squared_residuals(self, parameters: Dict[str, float]) -> float:
        """
        Calculate sum of squared residuals between model and data.
        This is the primary objective function for optimization.
        """
        try:
            # Simulate the model with current parameters
            simulation = self.simulate_model(parameters)
            
            ssr = 0.0
            n_observations = 0
            
            # Compare simulated vs experimental data
            for i, time_point in enumerate(self.time_points):
                # Get experimental data for this timepoint
                exp_data = self.experimental_data[
                    self.experimental_data['timepoint'] == time_point
                ]
                
                if len(exp_data) == 0:
                    continue
                    
                for _, row in exp_data.iterrows():
                    for col in self.experimental_data.columns:
                        if col not in ['patient_id', 'timepoint'] and not pd.isna(row[col]):
                            # Map metabolite column to model pools
                            metabolite_base = col.split('_')[0]
                            
                            if metabolite_base in self.pool_names:
                                pool_idx = self.pool_names.index(metabolite_base)
                                observed = row[col]
                                simulated = simulation[i, pool_idx]
                                
                                # Calculate squared residual
                                residual = (observed - simulated) ** 2
                                ssr += residual
                                n_observations += 1
            
            # Return normalized SSR
            return ssr / max(n_observations, 1)
            
        except Exception as e:
            logger.warning(f"Error in objective function: {e}")
            return np.inf
    
    def weighted_sum_of_squared_residuals(self, parameters: Dict[str, float]) -> float:
        """
        Calculate weighted sum of squared residuals with measurement uncertainty.
        """
        try:
            simulation = self.simulate_model(parameters)
            
            wssr = 0.0
            n_observations = 0
            
            for i, time_point in enumerate(self.time_points):
                exp_data = self.experimental_data[
                    self.experimental_data['timepoint'] == time_point
                ]
                
                if len(exp_data) == 0:
                    continue
                    
                for _, row in exp_data.iterrows():
                    for col in self.experimental_data.columns:
                        if col not in ['patient_id', 'timepoint'] and not pd.isna(row[col]):
                            metabolite_base = col.split('_')[0]
                            
                            if metabolite_base in self.pool_names:
                                pool_idx = self.pool_names.index(metabolite_base)
                                observed = row[col]
                                simulated = simulation[i, pool_idx]
                                
                                # Estimate measurement error (10% CV)
                                measurement_error = max(observed * 0.1, 0.01)
                                weight = 1.0 / (measurement_error ** 2)
                                
                                # Calculate weighted squared residual
                                residual = (observed - simulated) ** 2
                                wssr += weight * residual
                                n_observations += 1
            
            return wssr / max(n_observations, 1)
            
        except Exception as e:
            logger.warning(f"Error in weighted objective function: {e}")
            return np.inf
    
    def simulate_model(self, parameters: Dict[str, float]) -> np.ndarray:
        """
        Simulate the kinetic model using solve_ivp for robust ODE integration.
        """
        def ode_system(t, y):
            return self.model.rate_equations(y, t, parameters)
        
        # Use solve_ivp for more robust integration
        sol = solve_ivp(
            ode_system, 
            [self.time_points[0], self.time_points[-1]], 
            self.initial_conditions,
            t_eval=self.time_points,
            method='LSODA',  # Good for stiff systems
            rtol=1e-6,
            atol=1e-8
        )
        
        if sol.success:
            return sol.y.T  # Transpose to get time x metabolites
        else:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

class KineticModel(ABC):
    """Abstract base class for kinetic models."""
    
    def _fetch_sabio_data(self, query_dict: Dict[str, str]) -> pd.DataFrame:
        """
        Query SABIO-RK for kinetic parameters.
        """
        import requests
        import io
        
        QUERY_URL = 'https://sabiork.h-its.org/sabioRestWebServices/kineticlawsExportTsv'
        
        # Format query string, ensuring values are quoted
        query_string = ' AND '.join([f'{k}:"{v}"' for k, v in query_dict.items()])
        
        # Specify output fields and send request
        query = {
            'fields[]': ['EntryID', 'Organism', 'UniprotID', 'ECNumber', 'Parameter', 
                         'Substrate', 'Product', 'Parameter.type', 'Parameter.startValue', 
                         'Parameter.endValue', 'Parameter.unit'],
            'q': query_string
        }
        
        try:
            response = requests.post(QUERY_URL, params=query)
            response.raise_for_status()
            
            if response.text:
                return pd.read_csv(io.StringIO(response.text), sep='\t')
            else:
                logger.info(f"No data found for query: {query_dict}")
                return pd.DataFrame()
                
        except requests.exceptions.RequestException as e:
            logger.warning(f"Could not query SABIO-RK for {query_dict}. Error: {e}")
            return pd.DataFrame()

    @abstractmethod
    def rate_equations(self, concentrations: np.ndarray, t: float, 
                    parameters: Dict[str, float]) -> np.ndarray:
        """Define the rate equations for the kinetic model."""
        pass
    
    @abstractmethod
    def simulate(self, time_points: np.ndarray, initial_conditions: np.ndarray,
                parameters: Dict[str, float]) -> np.ndarray:
        """Simulate the kinetic model."""
        pass

class GlucoseMetabolismModel(KineticModel):
    """
    Kinetic model for glucose metabolism focusing on glycolysis and TCA cycle.
    Designed for 13C6-glucose tracer analysis in the MES_FLUX project.
    """
    
    def __init__(self, organism: str = "Homo sapiens", flux_data_path: str = None):
        self.network = MetabolicNetwork()
        self.organism = organism
        self.metabolite_mapper = MetaboliteMappingSystem(flux_data_path)
        self._setup_glucose_network()
    
    def _get_km_from_sabio(self, sabio_df: pd.DataFrame, substrate_keyword: str, default_val: float) -> float:
        """Helper to extract a Km value from SABIO-RK query results."""
        if sabio_df.empty:
            return default_val
        
        km_data = sabio_df[
            (sabio_df['Parameter.type'] == 'Km') & 
            (sabio_df['Substrate'].str.contains(substrate_keyword, case=False, na=False))
        ]
        if km_data.empty:
            return default_val
        
        km_val_series = pd.to_numeric(km_data['Parameter.startValue'], errors='coerce').dropna()
        if km_val_series.empty:
            return default_val
        
        km_value = km_val_series.median()
        logger.info(f"Found Km for '{substrate_keyword}': {km_value:.4f} (median of {len(km_val_series)} values)")
        return km_value

    def _setup_glucose_network(self):
        """Set up the glucose metabolism network with pools, reactions, and parameters."""
        
            for ec_num, enzyme_name in ec_numbers:
        print(f"\nQuerying {enzyme_name} (EC:{ec_num})...")
        try:
            result = self.metabolite_mapper.query_sabio_rk(ec_number=ec_num)

        
        # Initialize parameters with SABIO-RK data where available
        parameters = []
        
        logger.info("Fetching kinetic parameters from SABIO-RK using metabolite mapping system...")
        
        for reaction_name, ec_number, substrate_name, enzyme_name in reactions_info:
            logger.info(f"Processing {reaction_name} ({enzyme_name})...")
            
            # Get Km parameters from SABIO-RK using our mapping system
            km_stats = self.metabolite_mapper.get_kinetic_parameters(
                substrate_name, "Km", ec_number
            )
            
            # Get kcat parameters from SABIO-RK  
            kcat_stats = self.metabolite_mapper.get_kinetic_parameters(
                substrate_name, "kcat", ec_number
            )
            
            # Use SABIO-RK data if available, otherwise use defaults
            km_stats and km_stats.get('mean'):
            km_mean = km_stats['mean']
            km_std = km_stats.get('std', km_mean * 0.5)
            logger.info(f"Using SABIO-RK Km for {reaction_name}: {km_mean:.4f} ± {km_std:.4f} {km_stats.get('unit', '')}")

            parameters.append(KineticParameter(
                f"k_{reaction_name}", 
                kcat_stats['mean'], 
                max(kcat_stats['mean'] * 0.1, 0.01), 
                kcat_stats['mean'] * 10, 
                kcat_stats['mean'],
                kcat_stats.get('std', kcat_stats['mean'] * 0.5),
                f"{enzyme_name} rate constant"
            ))
            
            # Add Km parameter if this reaction uses Michaelis-Menten kinetics
            if reaction_name in ["HK", "PFK"]:  # Reactions that explicitly use Km in rate laws
                substrate_short = {"Glucose": "Glc", "Fructose-6-phosphate": "F6P"}.get(substrate_name, substrate_name)
                parameters.append(KineticParameter(
                    f"Km_{reaction_name}_{substrate_short}",
                    km_mean,
                    max(km_mean * 0.1, 0.001),
                    km_mean * 10,
                    km_mean,
                    km_std,
                    f"{enzyme_name} Km for {substrate_name}"
                ))
        
        # Ensure we have all required parameters with fallback defaults
        required_params = {
            "k_HK": 0.1, "Km_HK_Glc": 0.1, "k_PGI": 0.5, "k_PFK": 0.2, "Km_PFK_F6P": 0.1,
            "k_ALD": 0.3, "k_TPI": 0.8, "k_PYK": 0.4, "k_PDH": 0.2, "k_CS": 0.3,
            "k_ICDH": 0.25, "k_KGDH": 0.2, "k_SDH": 0.15, "k_MDH": 0.3
        }
        
        existing_param_names = {param.name for param in parameters}
        for param_name, default_val in required_params.items():
            if param_name not in existing_param_names:
                parameters.append(KineticParameter(
                    param_name, default_val, default_val * 0.1, default_val * 10, 
                    description=f"Default {param_name}"
                ))
        
        for param in parameters:
            self.network.add_parameter(param)
    
    def rate_equations(self, concentrations: np.ndarray, t: float,
                       parameters: Dict[str, float]) -> np.ndarray:
        """
        Define rate equations for glucose metabolism.
        """
        # Map concentrations array to a dictionary for named access
        pools = list(self.network.pools.keys())
        conc = {pool: max(concentrations[i], 1e-10) for i, pool in enumerate(pools)}  # Prevent negative concentrations
        
        # 1. Define Rate Laws using Michaelis-Menten kinetics
        rate_laws = {
            "HK": lambda p, c: (p["k_HK"] * c["Glc"]) / (p["Km_HK_Glc"] + c["Glc"]),
            "PGI": lambda p, c: p["k_PGI"] * (c["G6P"] - c["F6P"] / 1.5),  # Keq ~ 1.5
            "PFK": lambda p, c: (p["k_PFK"] * c["F6P"]) / (p["Km_PFK_F6P"] + c["F6P"]),
            "ALD": lambda p, c: p["k_ALD"] * c["FBP"],
            "TPI": lambda p, c: p["k_TPI"] * (c["GAP"] - c["DHAP"]),
            "PYK": lambda p, c: p["k_PYK"] * c["PEP"],
            "PDH": lambda p, c: p["k_PDH"] * c["Pyr"],
            "CS": lambda p, c: p["k_CS"] * c["AcCoA"] * c["OAA"],
            "ICDH": lambda p, c: p["k_ICDH"] * c["Cit"],
            "KGDH": lambda p, c: p["k_KGDH"] * c["aKG"],
            "SDH": lambda p, c: p["k_SDH"] * c["Suc"],
            "MDH": lambda p, c: p["k_MDH"] * c["Mal"],
            "GAP_to_PEP": lambda p, c: 0.5 * c["GAP"],  # Simplified glycolysis continuation
        }

        # Calculate all reaction rates
        rates = {}
        for name, func in rate_laws.items():
            try:
                rates[name] = func(parameters, conc)
            except KeyError as e:
                logger.warning(f"Missing parameter {e} for reaction {name}")
                rates[name] = 0.0


    kegg_metabolites = mapper.flux_data[mapper.flux_data['KEGG_ID'].notna() & (mapper.flux_data['KEGG_ID'] != '-')]
        for idx, row in kegg_metabolites.head(10).iterrows():
            input_name = row.get('Input name', 'N/A')
            kegg_id = row.get('KEGG_ID', 'N/A')
            print(f"  {input_name} -> {kegg_id}")

        # Convert to the metabolite-centric format required by the calculation loop.
        stoichiometry = {}
        for reaction, components in stoichiometry_by_reaction.items():
            for metabolite, coeff in components.items():
                if metabolite not in stoichiometry:
                    stoichiometry[metabolite] = {}
                stoichiometry[metabolite][reaction] = coeff
        
        # 3. Calculate derivatives using stoichiometry
        dcdt = np.zeros(len(pools))
        
        for i, pool in enumerate(pools):
            if pool in stoichiometry:
                for reaction, coeff in stoichiometry[pool].items():
                    if reaction in rates:
                        dcdt[i] += coeff * rates[reaction]
        
        return dcdt
    
    def simulate(self, time_points: np.ndarray, initial_conditions: np.ndarray,
                parameters: Dict[str, float]) -> np.ndarray:
        """Simulate the glucose metabolism model using solve_ivp."""
        
        def ode_system(t, y):
            return self.rate_equations(y, t, parameters)
        
        sol = solve_ivp(
            ode_system, 
            [time_points[0], time_points[-1]], 
            initial_conditions,
            t_eval=time_points,
            method='LSODA',
            rtol=1e-6,
            atol=1e-8
        )
        
        if sol.success:
            return sol.y.T
        else:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

class PyMCBayesianEstimator:
    """
    PyMC-based Bayesian estimator for kinetic parameters.
    Provides advanced MCMC sampling with automatic differentiation.
    """
    
    def __init__(self, model: KineticModel, data: pd.DataFrame):
        self.model = model
        self.data = data
        self.trace = None
        self.pymc_model = None
        self.objective_func = None
        
    def setup_objective_function(self, time_points: np.ndarray):
        """Set up the objective function for parameter estimation."""
        pools = list(self.model.network.pools.keys())
        initial_conditions = np.array([
            self.model.network.pools[pool].initial_concentration 
            for pool in pools
        ])
        
        self.objective_func = ObjectiveFunction(
            self.model, self.data, time_points, initial_conditions
        )
    
    def build_pymc_model(self, time_points: np.ndarray):
        """
        Build a PyMC model for Bayesian parameter estimation.
        """
        if self.objective_func is None:
            self.setup_objective_function(time_points)
        
        with pm.Model() as pymc_model:
            # Define priors for kinetic parameters
            params = {}
            for param_name, param_obj in self.model.network.parameters.items():
                # Use log-normal priors for positive parameters
                params[param_name] = pm.LogNormal(
                    param_name,
                    mu=np.log(param_obj.prior_mean),
                    sigma=param_obj.prior_std / param_obj.prior_mean,
                    initval=param_obj.value
                )
            
            # Define custom likelihood using the objective function
            @pm.op.as_op(itypes=[pt.dscalar] * len(params), otypes=[pt.dscalar])
            def loglikelihood_op(*param_values):
                param_dict = {name: float(val) for name, val in zip(params.keys(), param_values)}
                
                try:
                    # Calculate negative log-likelihood (convert SSR to likelihood)
                    ssr = self.objective_func.sum_of_squared_residuals(param_dict)
                    
                    # Assume Gaussian errors with unknown variance
                    # Convert SSR to log-likelihood
                    n_obs = len(self.data)
                    sigma_est = np.sqrt(ssr / n_obs) + 1e-6  # Prevent division by zero
                    
                    # Gaussian log-likelihood
                    log_likelihood = -0.5 * n_obs * np.log(2 * np.pi * sigma_est**2) - ssr / (2 * sigma_est**2)
                    
                    return log_likelihood
                    
                except Exception as e:
                    logger.warning(f"Error in likelihood calculation: {e}")
                    return -np.inf
            
            # Define the likelihood
            likelihood = pm.Potential(
                'likelihood',
                loglikelihood_op(*params.values())
            )
        
        self.pymc_model = pymc_model
        return pymc_model
    
    def sample_posterior(self, n_samples: int = 2000, n_tune: int = 1000, 
                        n_chains: int = 2, target_accept: float = 0.8):
        """
        Sample from the posterior distribution using PyMC.
        """
        if self.pymc_model is None:
            raise ValueError("PyMC model not built. Call build_pymc_model first.")
        
        logger.info(f"Starting PyMC sampling: {n_samples} samples, {n_tune} tune, {n_chains} chains")
        
        with self.pymc_model:
            # Use NUTS sampler with adaptive step size
            self.trace = pm.sample(
                draws=n_samples,
                tune=n_tune,
                chains=n_chains,
                target_accept=target_accept,
                return_inferencedata=True,
                random_seed=42
            )
        
        logger.info("PyMC sampling completed!")
        return self.trace
    
    def get_parameter_summary(self) -> pd.DataFrame:
        """Get summary statistics for estimated parameters."""
        if self.trace is None:
            raise ValueError("No samples available. Run sampling first.")
        
        summary = az.summary(self.trace)
        return summary
    
    def plot_traces(self, parameters: List[str] = None):
        """Plot MCMC traces and posterior distributions."""
        if self.trace is None:
            raise ValueError("No samples available. Run sampling first.")
        
        if parameters is None:
            parameters = list(self.model.network.parameters.keys())[:6]
        
        az.plot_trace(self.trace, var_names=parameters)
        plt.tight_layout()
        return plt.gcf()
    
    def plot_posterior(self, parameters: List[str] = None):
        """Plot posterior distributions."""
        if self.trace is None:
            raise ValueError("No samples available. Run sampling first.")
        
        if parameters is None:
            parameters = list(self.model.network.parameters.keys())[:6]
        
        az.plot_posterior(self.trace, var_names=parameters)
        plt.tight_layout()
        return plt.gcf()

def run_enhanced_kinetic_analysis(final_data: pd.DataFrame, 
                                group_data: pd.DataFrame,
                                n_samples: int = 1000,
                                flux_data_path: str = "flux.txt") -> Dict:
    """
    Run enhanced kinetic analysis with PyMC Bayesian estimation.
    """
    logger.info("Starting enhanced kinetic analysis with PyMC...")
    
    # Prepare data
    merged_data = final_data.merge(
        group_data[['Participant', 'Frailty category']].rename(columns={'Participant': 'patient_id'}),
        on='patient_id',
        how='left'
    )
    
    # Define time points (convert timepoint labels to numeric)
    timepoint_mapping = {'Baseline': 0}
    for tp in merged_data['timepoint'].unique():
        if tp != 'Baseline' and tp.isdigit():
            timepoint_mapping[tp] = int(tp)
    
    merged_data['time_numeric'] = merged_data['timepoint'].map(timepoint_mapping)
    merged_data = merged_data.dropna(subset=['time_numeric'])
    
    time_points = np.sort(merged_data['time_numeric'].unique())
    
    # Initialize model with flux data path
    model = GlucoseMetabolismModel(flux_data_path=flux_data_path)
    
    # Get unique groups
    groups = merged_data['Frailty category'].dropna().unique()
    results = {}
    
    for group in groups:
        logger.info(f"Analyzing group: {group}")
        
        # Filter data for this group
        group_data_subset = merged_data[merged_data['Frailty category'] == group]
        
        if len(group_data_subset) == 0:
            logger.warning(f"No data found for group {group}")
            continue
        
        try:
            # Initialize PyMC estimator
            estimator = PyMCBayesianEstimator(model, group_data_subset)
            
            # Build PyMC model
            pymc_model = estimator.build_pymc_model(time_points)
            
            # Sample from posterior
            trace = estimator.sample_posterior(
                n_samples=n_samples, 
                n_tune=500, 
                n_chains=2
            )
            
            # Get parameter summary
            summary = estimator.get_parameter_summary()
            
            results[group] = {
                'estimator': estimator,
                'trace': trace,
                'summary': summary,
                'data': group_data_subset,
                'pymc_model': pymc_model
            }
            
        except Exception as e:
            logger.error(f"Error analyzing group {group}: {e}")
            continue
    
    results['model'] = model
    results['merged_data'] = merged_data
    results['time_points'] = time_points
    
    logger.info("Enhanced kinetic analysis completed!")
    return results

# Run the enhanced analysis
if __name__ == "__main__":
    print("\n" + "="*60)
    print("ENHANCED KINETIC MODELING WITH PyMC")
    print("="*60)

    # Run enhanced kinetic analysis
    enhanced_results = run_enhanced_kinetic_analysis(
        final_data, 
        group_data, 
        n_samples=500  # Reduced for demonstration
    )
    
    print("\n=== ENHANCED KINETIC MODELING RESULTS ===")
    
    # Display results for each group
    for group_name, group_results in enhanced_results.items():
        if group_name in ['model', 'merged_data', 'time_points']:
            continue
            
        print(f"\nGroup: {group_name}")
        print("-" * 30)
        
        if 'summary' in group_results:
            summary = group_results['summary']
            print("Parameter estimates (posterior summary):")
            print(summary[['mean', 'sd', 'hdi_3%', 'hdi_97%']].head())
    
    # Create visualizations
    print("\nGenerating enhanced visualizations...")
    
    if len(enhanced_results) > 1:
        first_group = [k for k in enhanced_results.keys() 
                        if k not in ['model', 'merged_data', 'time_points']][0]
        estimator = enhanced_results[first_group]['estimator']
        
        # Plot traces
        fig = estimator.plot_traces(['k_HK', 'k_PFK', 'k_PDH'])
        plt.suptitle(f'PyMC Parameter Traces - {first_group}')
        plt.show()
        
        # Plot posteriors
        fig = estimator.plot_posterior(['k_HK', 'k_PFK', 'k_PDH'])
        plt.suptitle(f'Posterior Distributions - {first_group}')
        plt.show()
