"""Evaluator of the model and for error analysis.

1. Generating outputs: test.csv images to output predicted names (predictions.csv; only generating once)
2. OPSIN parsing for structural comparison: using OPSIN, true and predicted names to canonical SMILES for structural information (parsed.csv) (see STOUT)
3. Calculating metrics: valid-name rate, exact string/structure match, Tanimoto, BLEU (metrics_*.csv)
4. Grouped results: results per group of column with confidence intervals (grouped_results.csv, plots)
5. Error statistics: functional-group confusion, formula/ring differences, heuristic error types (errors_*.csv)

Code orientation and adaption with changes (list, details above code bits):
* DECIMER.ai (Morgan Fingerprint, Tanimoto)
* STOUT (Tanimoto, BLUE-4, confidence intervals)
* Hugging Face Vision Transformer
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import re

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator, FunctionalGroups, rdMolDescriptors
from py2opsin import py2opsin
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

import torch
from tokenizers import Tokenizer
from transformers import VisionEncoderDecoderModel, ViTImageProcessor

# config/parameters ---
SEED = 42
MODEL_DIR = "iupac_vit"
TEST_CSV = "split_sets/test.csv"
OUT_DIR = "eval_results"
BATCH_SIZE = 100
MAX_LEN = 128
NUM_BEAMS = 1 # beam search
N_RESAMPLES = 1000
PAD = 0
BOS = 1
EOS = 2

os.makedirs(OUT_DIR, exist_ok=True)
PATH_PRED = f"{OUT_DIR}/predictions.csv"
PATH_PARSED = f"{OUT_DIR}/parsed.csv"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
RDLogger.DisableLog("rdApp.*")

# functional classes (from dataset.ipynb)
hierarchy = FunctionalGroups.BuildFuncGroupHierarchy()
rdkit_fg = {n.label: n.smarts for n in hierarchy}

CLASSES = {
    "phosphorus": "[#15]",
    "boron_selenium": "[#5,#34]",
    "peptide": "[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)", # short chains of amino acids
    "carboxylic_acid": rdkit_fg["CarboxylicAcid"],
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "nitrile": "[NX1]#[CX2]",
    "aldehyde": rdkit_fg["Aldehyde"],
    "ketone": "[#6][CX3](=O)[#6]",
    "phenol": "[OX2H][cX3]:[c]",
    "alcohol": "[OX2H][CX4]", # will not match with phenol
    "sulfur": "[SX2]", # thiol + sulfide
    "sulfonyl": "[SX4](=O)(=O)", # sulfone + sulfonamide
    "amine": rdkit_fg["Amine"],
    "ether": "[OD2]([#6;!$(C=[O,N,S])])[#6;!$(C=[O,N,S])]", # will not match any ester
    "halogen": "[F,Cl,Br,I]"
}
PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in CLASSES.items()}

# 1. generating outputs ---
"""
title: Vision Transformer (ViT)
author: Hugging Face
date: 2026
availability: https://huggingface.co/docs/transformers/en/model_doc/vit
"""
def generate():
    """Generates and returns outputs from test split."""
    df = pd.read_csv(TEST_CSV)
    tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
    tok.no_padding()
    processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR).to(device).eval()

    preds, no_eos = [], []
    for i in tqdm(range(0, len(df), BATCH_SIZE)):
        paths = df["image_path"].iloc[i:i + BATCH_SIZE]
        images = [Image.open(p).convert("RGB") for p in paths]
        pixel_values = processor(images, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            outputs = model.generate(pixel_values, max_length=MAX_LEN + 1, num_beams=NUM_BEAMS, decoder_start_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD)
        for ids in outputs.tolist():
            no_eos.append(EOS not in ids) # no <eos> found -> if name is truncated/looping
            preds.append(tok.decode(ids, skip_special_tokens=True).strip())

    results = df.copy()
    results["true_name"] = results["iupac_name"].str.strip()
    results["pred_name"] = preds
    results["no_eos"] = no_eos
    results.to_csv(PATH_PRED, index=False)
    return results

# 2. OPSIN parsing
"""
title: Smiles-TO-iUpac-Translator
author: egonw, kohulan
date: 2024
code version: Version 2.0 
availability: https://github.com/egonw/Smiles-TO-iUpac-Translator
"""
def canon(smiles):
    """Returns canonical SMILES or NONE."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None

def opsin_process(names):
    """IUPAC-Names -> canonical SMILES (None if OPSIN/RDKit fail)."""
    results = py2opsin(list(names))
    if not isinstance(results, list): # if opsin error
        results = [None] * len(names)
    return [canon(r) if r else None for r in results]

def opsin_parse(results):
    results = results.copy()
    results["true_opsin"] = opsin_process(results["true_name"].tolist())
    results["pred_opsin"] = opsin_process(results["pred_name"].tolist())
    results["true_reference"] = results["smiles"].apply(canon) # true structure from PubChem SMILES
    results["opsin_reliable"] = results["true_opsin"] == results["true_reference"] # double check if opsin is reliable
    results.to_csv(PATH_PARSED, index=False)
    return results

# 3. metrics ---
"""
title: Smiles-TO-iUpac-Translator
author: egonw
date: 2024
code version: Version 2.0 
availability: https://github.com/egonw/Smiles-TO-iUpac-Translator
"""

"""
title: DECIMER-Image_Transformer
author: kohulan
date: 2024
availability: https://github.com/Kohulan/DECIMER-Image_Transformer
"""
def tanimoto(a, b):
    if not isinstance(a, str) or not isinstance(b, str):
        return 0.0 # if invalid -> 0 (DECIMER.ai)
    return DataStructs.TanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(a)), GEN.GetFingerprint(Chem.MolFromSmiles(b)))

def bleu(true, pred, tok_fn):
    smooth = SmoothingFunction().method1
    t = tok_fn(true)
    p = tok_fn(pred)
    if not p:
        return 0.0
    return sentence_bleu([t], p, smoothing_function=smooth)

def get_metrics(results):
    tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
    tok.no_padding()
    tok_fn = lambda s: [t for t in tok.encode(s).tokens if t not in ("<bos>", "<eos>")]

    results = results.copy()
    results["valid_name"] = results["pred_opsin"].map(lambda x: isinstance(x, str)) # is valid when it's a string, false when it's None
    results["exact_string"] = results["true_name"] == results["pred_name"] # exact same name
    results["exact_structure"] = results["pred_opsin"] == results["true_reference"] # same molecule, can be different name
    results["tanimoto"] = [tanimoto(p, t) for p, t in zip(results["pred_opsin"], results["true_reference"])]
    results["tanimoto_is_1"] = results["tanimoto"] >= 0.9999
    results["catastraphic"] = (~results["valid_name"]) | (results["tanimoto"] == 0)
    results["bleu"] = [bleu(t, p, tok_fn) for t, p in zip(results["true_name"], results["pred_name"])]
    return results

def summarise_results(results, label):
    valid = results[results["valid_name"]]
    row = {
        "subset": label, "n": len(results),
        "valid_name_rate": results["valid_name"].mean(),
        "exact_string": results["exact_string"].mean(),
        "exact_structure": results["exact_structure"].mean(),
        "tanimoto_mean_all": results["tanimoto"].mean(), # with invalid = 0, aka non-parsable predictions
        "tanimoto_mean_valid": valid["tanimoto"].mean(),
        "tanimoto_median": results["tanimoto"].median(),
        "tanimoto_is_1": results["tanimoto_is_1"].mean(),
        "tanimoto_0.85": (results["tanimoto"] >= 0.85).mean(),
        "catastraphic": results["catastraphic"].mean(),
        "bleu": results["bleu"].mean()
    }
    return row

# 4. grouped results
def add_groups(results):
    """Binned versions of dataset statistics -> grouped."""
    group = results.copy()
    group["g_func_class"] = group["func_class"]
    group["g_n_func_groups"] = group["n_func_groups"].clip(upper=4).astype(str)
    group["g_heavy_atoms"] = pd.qcut(group["n_heavy_atoms"], 5, duplicates="drop").astype(str)
    group["g_name_length"] = pd.qcut(group["name_length"], 5, duplicates="drop").astype(str)
    group["g_n_rings"] = group["n_rings"].clip(upper=4).astype(str)
    group["g_hetero_fraction"] = pd.qcut(group["hetero_fraction"], 4, duplicates="drop").astype(str)
    group["g_double_bonds"] = group["n_double_bonds"].clip(upper=4).astype(str)
    group["g_triple_bonds"] = group["n_triple_bonds"].clip(upper=1).astype(str)
    # group["g_rotation"] = pd.cut(group["rotation_deg"], bins=range(0, 361, 90)).astype(str) (not chemistry related)
    # group["g_bond_width"] = group["bond_width"].astype(str)
    # group["g_font_size"] = pd.cut(group["font_size"], bins=[15, 18, 21, 24]).astype(str)
    group["g_cid_group"] = group["cid_group"]
    for element in ["F", "Cl", "Br", "I", "P", "S", "B", "Se"]:
        symbols = group["smiles"].apply(lambda s: {a.GetSymbol() for a in Chem.MolFromSmiles(s).GetAtoms()})
        group[f"g_has_{element}"] = symbols.apply(lambda x: element in x)
    return group

def confidence_interval(x, rng):
    """95% confidence interval of the mean, estimation by resampling the values."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    means = x[rng.integers(0, len(x), size=(N_RESAMPLES, len(x)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))

def grouped_results(results):
    group = add_groups(results)
    rng = np.random.default_rng(SEED)
    rows = []
    for col in [c for c in group.columns if c.startswith("g_")]:
        for key, sub in group.groupby(col):
            tanimoto_ci_lower, tanimoto_ci_upper = confidence_interval(sub["tanimoto"], rng)
            exact_ci_lower, exact_ci_upper = confidence_interval(sub["exact_structure"].astype(float), rng)
            rows.append({"group": col[2:], "value": key, "n": len(sub), "valid_name": sub["valid_name"].mean(),
                         "exact_structure": sub["exact_structure"].mean(), "exact_structure_ci_lower": exact_ci_lower,
                         "exact_structure_ci_upper": exact_ci_upper, "tanimoto": sub["tanimoto"].mean(),
                         "tanimoto_ci_lower": tanimoto_ci_lower, "tanimoto_ci_upper": tanimoto_ci_upper})
    outputs = pd.DataFrame(rows)
    outputs.to_csv(f"{OUT_DIR}/grouped_results.csv", index=False)

    # spearman correlation tanimoto + numeric stats
    num = ["n_heavy_atoms", "name_length", "smiles_length", "n_rings", "n_heteroatoms", "hetero_fraction", "n_double_bonds", "n_triple_bonds", "n_func_groups", "mol_weight"]
    corr = results[num + ["tanimoto"]].corr(method="spearman")["tanimoto"].drop("tanimoto")
    corr.to_csv(f"{OUT_DIR}/spearman_tanimoto.csv")

    # plots
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].hist(results["tanimoto"], bins=40, color="seagreen")
    ax[0].set(title="Tanimoto Ähnlichkeit (invalid=0)", xlabel="Tanimoto", ylabel="Moleküle")
    func_class = outputs[outputs["group"] == "func_class"].sort_values("tanimoto")
    error = [func_class["tanimoto"] - func_class["tanimoto_ci_lower"], func_class["tanimoto_ci_upper"] - func_class["tanimoto"]]
    ax[1].barh(func_class["value"] + " (n=" + func_class["n"].astype(str) + ")", func_class["tanimoto"], xerr=error, color="skyblue")
    ax[1].set(title="Durschnitt-Tanimoto pro funktioneller Gruppe (95% Konfidenzintervall)", xlabel="Tanimoto")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/tanimoto_overview.png")
    plt.close()
    return outputs

# 5. error analysis
"""
title: Correct usage of HasSubstructMatch wit SMILES/SMARTS wildcard #5480
author: colinrsmall
date: 2022
availability: https://github.com/rdkit/rdkit/discussions/5480
"""
def first_class(mol):
    for name, pattern in PATTERNS.items():
        if mol.HasSubstructMatch(pattern):
            return name
    return "none"

def abnormal_brackets(s):
    return s.count("(") != s.count(")") or s.count("[") != s.count("]")

"""
title: Find infinite loops in a string
author: Walter Chapilliquen
date: 2015
availability: https://stackoverflow.com/questions/32258641/find-infinite-loops-expressions-in-a-string
"""
def looping(s): 
    return re.search(r"(.{3,}?)\1{4,}", s) is not None

"""
title: Smiles-TO-iUpac-Translator
author: egonw
date: 2024
code version: Version 2.0 
availability: https://github.com/egonw/Smiles-TO-iUpac-Translator
"""
def error_analysis(results):
    wrong = results[~results["exact_structure"]].copy()
    types, pred_cls, d_heavy, d_rings, d_hetero, same_formula = [], [], [], [], [], []
    for _, r in wrong.iterrows():
        true_mol = Chem.MolFromSmiles(r["true_reference"]) if isinstance(r["true_reference"], str) else None
        pred_mol = Chem.MolFromSmiles(r["pred_opsin"]) if isinstance(r["pred_opsin"], str) else None
        if pred_mol is None:
            pred_cls.append(None)
            d_heavy.append(np.nan)
            d_rings.append(np.nan)
            d_hetero.append(np.nan)
            same_formula.append(None)

            if r["no_eos"]:
                types.append("truncated_or_loop_no_eos")
            elif looping(r["pred_name"]):
                types.append("repetitive_loop")
            elif abnormal_brackets(r["pred_name"]):
                types.append("abnormal_brackets")
            elif not r["pred_name"]:
                types.append("empty_prediction")
            else:
                types.append("unparsable_or_other")
            continue
        pred_cls.append(first_class(pred_mol))
        d_heavy.append(pred_mol.GetNumHeavyAtoms() - true_mol.GetNumHeavyAtoms())
        d_rings.append(rdMolDescriptors.CalcNumRings(pred_mol) - rdMolDescriptors.CalcNumRings(true_mol))
        d_hetero.append(rdMolDescriptors.CalcNumHeteroatoms(pred_mol) - rdMolDescriptors.CalcNumHeteroatoms(true_mol))
        same = rdMolDescriptors.CalcMolFormula(pred_mol) == rdMolDescriptors.CalcMolFormula(true_mol)
        same_formula.append(same)
        types.append("valid_but_wrong_structural" if same else "valid_different_formula")
    wrong["error_type"] = types
    wrong["pred_func_class"] = pred_cls
    wrong["d_heavy_atoms"] = d_heavy
    wrong["d_rings"] = d_rings
    wrong["d_heteroatoms"] = d_hetero
    wrong["same_formula"] = same_formula
    wrong.to_csv(f"{OUT_DIR}/errors.csv", index=False)

    # error-type distribution (overall + per functional group)
    wrong["error_type"].value_counts().rename_axis("error_type").reset_index(name="n").to_csv(f"{OUT_DIR}/errors_types.csv", index=False)
    pd.crosstab(wrong["func_class"], wrong["error_type"]).to_csv(f"{OUT_DIR}/errors_types_by_class.csv")

    # functional group confusion (true group -> group detected in OPSIN structure of prediction)
    v = wrong.dropna(subset=["pred_func_class"])
    pd.crosstab(v["func_class"], v["pred_func_class"]).to_csv(f"{OUT_DIR}/errors_func_class_confusion.csv")

    # examples
    sample = pd.concat([d.sample(min(len(d), 6), random_state=SEED) for _, d in wrong.groupby("func_class")])
    sample[["cid", "func_class", "true_name", "pred_name", "tanimoto", "error_type", "image_path"]].to_csv(f"{OUT_DIR}/errors_sample.csv", index=False)
    return wrong

# main ---
def main():
    results = pd.read_csv(PATH_PRED) if os.path.exists(PATH_PRED) else generate()
    results["pred_name"] = results["pred_name"].fillna("")
    results = pd.read_csv(PATH_PARSED) if os.path.exists(PATH_PARSED) else opsin_parse(results)
    results["pred_name"] = results["pred_name"].fillna("")

    for c in ("true_opsin", "pred_opsin", "true_reference"):
        results[c] = results[c].astype(object).map(lambda x: x if isinstance(x, str) and x else None) # NaN to None

    results = get_metrics(results)
    results.to_csv(f"{OUT_DIR}/metrics_per_molecule.csv", index=False)

    rows = [summarise_results(results, "all test molecules"), summarise_results(results[results["opsin_reliable"]], "OPSIN-reliable subset (true name)")]
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/metrics_summary.csv", index=False)
    print(pd.DataFrame(rows).T.to_string())

    grouped_results(results)
    wrong = error_analysis(results)
    print("Error types:\n", wrong["error_type"].value_counts().to_string())

if __name__ == "__main__":
    sys.exit(main())