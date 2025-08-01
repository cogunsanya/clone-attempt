import numpy as np
import pandas as pd
import re
from pathlib import Path
import torch
from torch_geometric.data import Data
from bioservices import KEGG

# --- Data Import and Preprocessing (TCA & Glycolysis Pathways Only) ---

DATA_DIR = Path("/cis/home/iessien1/Documents/MES_FLUX/For Ime")
BASIC_DATA_FILE = "Cumulative Enrollment Data - Pilot Le updated Nov 2022 - Copy sent to Reyhan deidentified (1).xlsx"
TIMEPOINTS_FILE = "All timepoints MES.xlsx"

# Load basic data and timepoint sheets
basic_data = pd.read_excel(DATA_DIR / BASIC_DATA_FILE)
timepoints_file = DATA_DIR / TIMEPOINTS_FILE
all_sheets = pd.ExcelFile(timepoints_file).sheet_names
timepoints = {sheet: pd.read_excel(timepoints_file, sheet_name=sheet) for sheet in all_sheets}
metabolite_labels = list(next(iter(timepoints.values())).iloc[3:, 0].values)

# KEGG mapping
kegg = KEGG()
kegg.organism = "hsa"

def map_metabolites_to_kegg(metabolite_names):
    kegg_ids = {}
    for met in metabolite_names:
        try:
            res = kegg.find("compound", met)
            if res:
                kegg_id = re.findall(r"C\d{5}", res)
                if kegg_id:
                    kegg_ids[met] = kegg_id[0]
        except Exception:
            continue
    return kegg_ids

metabolite_kegg_ids = map_metabolites_to_kegg(metabolite_labels)

# KEGG pathway IDs for TCA and Glycolysis (human)
TCA_PATHWAY = "hsa00020"
GLYCOLYSIS_PATHWAY = "hsa00010"
PATHWAY_IDS = {TCA_PATHWAY, GLYCOLYSIS_PATHWAY}

def get_metabolite_pathways(metabolite_kegg_ids):
    met_to_pathways = {}
    for met, kegg_id in metabolite_kegg_ids.items():
        try:
            pathways = kegg.get_pathway_by_compound(kegg_id)
            if pathways:
                met_to_pathways[met] = set(pathways)
        except Exception:
            continue
    return met_to_pathways

met_to_pathways = get_metabolite_pathways(metabolite_kegg_ids)

# Select metabolites in TCA and Glycolysis
tca_metabolites = [met for met, pws in met_to_pathways.items() if TCA_PATHWAY in pws]
glycolysis_metabolites = [met for met, pws in met_to_pathways.items() if GLYCOLYSIS_PATHWAY in pws]
tca_glycolysis_metabolites = sorted(set(tca_metabolites + glycolysis_metabolites))

# Build pathway graph for TCA/Glycolysis
def build_pathway_graph_subset(metabolite_kegg_ids, met_subset):
    pathway_to_mets = {}
    for met, kegg_id in metabolite_kegg_ids.items():
        if met not in met_subset:
            continue
        try:
            pathways = kegg.get_pathway_by_compound(kegg_id)
            if pathways:
                for pid in pathways:
                    if pid in PATHWAY_IDS:
                        pathway_to_mets.setdefault(pid, set()).add(met)
        except Exception:
            continue
    edges = set()
    for mets in pathway_to_mets.values():
        mets = list(mets)
        for i in range(len(mets)):
            for j in range(i + 1, len(mets)):
                edges.add((mets[i], mets[j]))
    return edges

edges = build_pathway_graph_subset(metabolite_kegg_ids, tca_glycolysis_metabolites)
met_idx = {met: i for i, met in enumerate(tca_glycolysis_metabolites)}
edge_index = torch.tensor(
    [[met_idx[a], met_idx[b]] for a, b in edges if a in met_idx and b in met_idx] +
    [[met_idx[b], met_idx[a]] for a, b in edges if a in met_idx and b in met_idx],
    dtype=torch.long
).t().contiguous()

# Build long-format dataframe for all isotopes and timepoints (TCA/Glycolysis only)
all_isotope_data = []
for timepoint in timepoints:
    df = timepoints[timepoint]
    mes_cols = [col for col in df.columns if "MES" in col]
    subset = df.iloc[3:, [0] + [df.columns.get_loc(col) for col in mes_cols]]
    subset.columns = ["metabolite"] + mes_cols
    melted = pd.melt(
        subset,
        id_vars=["metabolite"],
        value_vars=mes_cols,
        var_name="patient_code",
        value_name="value"
    )
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
    melted["patient_id"] = melted["patient_code"].str.extract(r"MES(\d+)")[0].astype("Int64")
    melted = melted.dropna(subset=["patient_id"])
    melted["patient_id"] = melted["patient_id"].astype(int)
    melted["timepoint"] = timepoint
    all_isotope_data.append(melted)

combined_data = pd.concat(all_isotope_data, ignore_index=True)
combined_data = combined_data[combined_data["metabolite"].isin(tca_glycolysis_metabolites)]

# Remove metabolites with >50% missingness (NaN or zero) per patient
metabolite_cols = tca_glycolysis_metabolites
cols_to_remove = []
for met in metabolite_cols:
    values = combined_data.loc[combined_data["metabolite"] == met, "value"]
    n_total = len(values)
    n_blank = values.isna().sum() + (values == 0).sum()
    if n_blank / n_total > 0.5:
        cols_to_remove.append(met)
if cols_to_remove:
    combined_data = combined_data[~combined_data["metabolite"].isin(cols_to_remove)]
metabolite_cols = [met for met in metabolite_cols if met not in cols_to_remove]

# Impute missing/zero values as 1/5 of the limit of detection (LOD) for each metabolite,
# but only after the first detected (non-missing) time point for each metabolite in each patient
def impute_after_first_detected_long(df, metabolite_cols):
    imputed = df.copy()
    for met in metabolite_cols:
        met_mask = imputed["metabolite"] == met
        met_vals = imputed.loc[met_mask, "value"]
        min_nonzero = met_vals[(met_vals > 0) & (~met_vals.isna())].min()
        lod = min_nonzero / 5 if pd.notna(min_nonzero) and min_nonzero > 0 else 0
        for pid in imputed["patient_id"].unique():
            patient_mask = met_mask & (imputed["patient_id"] == pid)
            patient_series = imputed.loc[patient_mask, "value"]
            first_valid_idx = patient_series.first_valid_index()
            if first_valid_idx is not None:
                after_first = patient_series.index.get_loc(first_valid_idx) + 1
                idx_to_impute = patient_series.index[after_first:]
                for idx in idx_to_impute:
                    val = imputed.at[idx, "value"]
                    if pd.isna(val) or val == 0:
                        imputed.at[idx, "value"] = lod
    return imputed

combined_data = impute_after_first_detected_long(combined_data, metabolite_cols)

# Log10 transformation of metabolite values
for met in metabolite_cols:
    mask = combined_data["metabolite"] == met
    combined_data.loc[mask, "value"] = np.log10(combined_data.loc[mask, "value"].replace(0, np.nan))

# Use only baseline timepoint for node features
def extract_baseline_timepoint(timepoints):
    for tp in timepoints:
        if tp.strip().lower() == "baseline":
            return tp
    # fallback: first timepoint
    return sorted(timepoints, key=lambda x: x.lower())[0]

baseline_tp = extract_baseline_timepoint(timepoints.keys())

# Prepare PyG Data objects: one per patient, node features = baseline metabolite values (TCA/Glycolysis)
data_list = []
patient_ids = combined_data["patient_id"].unique()
for pid in patient_ids:
    patient_df = combined_data[
        (combined_data["patient_id"] == pid) & (combined_data["timepoint"] == baseline_tp)
    ]
    x = np.zeros((len(metabolite_cols), 1), dtype=np.float32)
    for i, met in enumerate(metabolite_cols):
        vals = patient_df[patient_df["metabolite"] == met]["value"].values
        x[i, 0] = vals[0] if len(vals) > 0 and not np.isnan(vals[0]) else 0.0
    label = basic_data.loc[basic_data["Participant"] == pid, "Frailty category"]
    if not label.empty:
        # 0: Non-frail, 1: Frail (as in file_context_0)
        y = torch.tensor([label.values[0]], dtype=torch.long)
        data = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            y=y,
            num_nodes=len(metabolite_cols)
        )
        data_list.append(data)

# --- Self-Supervised GNN Model (GraphCL-style) ---

class PathwayGNN(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, proj_dim=128, num_classes=2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        pooled = global_mean_pool(h, batch)
        logits = self.classifier(pooled)
        z = self.proj_head(pooled)
        return logits, z

# Contrastive loss (NT-Xent)
def nt_xent_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    representations = torch.cat([z1, z2], dim=0)
    sim_matrix = torch.mm(representations, representations.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    labels = torch.cat([labels, labels], dim=0)
    loss = F.cross_entropy(sim_matrix, labels)
    return loss

# Data augmentations for graphs (node feature masking)
def graph_augment(data, mask_ratio=0.2):
    x = data.x.clone()
    num_mask = int(mask_ratio * x.size(0))
    if num_mask > 0:
        mask_idx = np.random.choice(x.size(0), num_mask, replace=False)
        x[mask_idx] = 0
    aug_data = Data(
        x=x,
        edge_index=data.edge_index,
        y=data.y,
        num_nodes=data.num_nodes
    )
    return aug_data

# Training loop (self-supervised pretraining + supervised finetuning)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PathwayGNN(in_dim=1, hidden_dim=64, proj_dim=128, num_classes=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Self-supervised pretraining
model.train()
for epoch in range(50):
    total_loss = 0
    for data in data_list:
        data = data.to(device)
        aug1 = graph_augment(data)
        aug2 = graph_augment(data)
        aug1 = aug1.to(device)
        aug2 = aug2.to(device)
        _, z1 = model(aug1.x, aug1.edge_index, batch=torch.zeros(aug1.num_nodes, dtype=torch.long, device=device))
        _, z2 = model(aug2.x, aug2.edge_index, batch=torch.zeros(aug2.num_nodes, dtype=torch.long, device=device))
        loss = nt_xent_loss(z1.unsqueeze(0), z2.unsqueeze(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"Pretrain Epoch {epoch+1}, Loss: {total_loss/len(data_list):.4f}")

# Supervised finetuning
model.train()
for epoch in range(30):
    total_loss = 0
    for data in data_list:
        data = data.to(device)
        logits, _ = model(data.x, data.edge_index, batch=torch.zeros(data.num_nodes, dtype=torch.long, device=device))
        loss = F.cross_entropy(logits, data.y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"Finetune Epoch {epoch+1}, Loss: {total_loss/len(data_list):.4f}")

# Evaluation
model.eval()
correct = 0
with torch.no_grad():
    for data in data_list:
        data = data.to(device)
        logits, _ = model(data.x, data.edge_index, batch=torch.zeros(data.num_nodes, dtype=torch.long, device=device))
        pred = logits.argmax(dim=1)
        correct += int((pred == data.y).sum())
print(f"Classification accuracy: {correct/len(data_list):.2%}")