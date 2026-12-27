"""Splitter for train, val and test splits.
1. Uses MaxMin algorithm to pick diverse sets (diverse val/test molecules) but per functional class, so rare classes are not overshadowed or not picked at all.
2. Picks molecules for val and test, all remaining molecules are train.
3. Outputs train.csv, val.csv, test.csv.

Code orientation and adaption with changes (list, details above code bits):
* DECIMER.ai
"""
import random
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.SimDivFilters import rdSimDivPickers

RDLogger.DisableLog("rdApp.*")

CSV = "compounds_dataset.csv"
SEED = 42
VAL_TEST_PARTS = 0.20 # val + test each 0.10
MIN_PER_CLASS = 20
MAX_VAL_TEST_SHARE = 0.40 # class can't give more than 40% of its molecules to val + test

"""
title: DECIMER-Image_Transformer
author: kohulan
date: 2024
availability: https://github.com/Kohulan/DECIMER-Image_Transformer
"""
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def fingerprint(smiles):
    return GEN.GetFingerprint(Chem.MolFromSmiles(smiles))

def maxmin_picker(smiles, n):
    """Fingerprints given SMILES and returns n most diverse ones."""
    fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    return list(rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(fps, len(fps), n, seed=SEED))

def main():
    df = pd.read_csv(CSV).reset_index(drop=True)
    rng = random.Random(SEED)
    val_idx, test_idx = [], []

    for cls, group in df.groupby("func_class"):
        n_share = int(round(VAL_TEST_PARTS * len(group)))
        n_share = min(max(n_share, 2 * MIN_PER_CLASS), int(MAX_VAL_TEST_SHARE * len(group)))
        picked = [group.index[i] for i in maxmin_picker(group["smiles"], n_share)]
        rng.shuffle(picked) # for val and test
        half = n_share // 2
        val_idx += picked[:half]
        test_idx += picked[half:]
    train_idx = sorted(set(df.index) - set(val_idx) - set(test_idx))

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    for name, idx in splits.items():
        df.loc[idx].to_csv(f"{name}.csv", index=False)

if __name__ == "__main__":
    main()