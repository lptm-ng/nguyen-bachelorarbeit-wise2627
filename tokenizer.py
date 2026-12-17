"""IUPAC-name Tokenizer (BPE): Byte-Pair Encoding tokenizer trained on dataset's IUPAC-names.

1. Pre-tokenizer: with custom IUPAC-Parts, ABC and special characters
2. Applying BPE: custom tokens from dataset via BPE

Code orientation and adaption with changes (list, details above code bits):
* Hugging Face Byte-Pair Encoding tokenization
* IUPAC-FAST-TOKENIZER (example tokenizer structure)
* STOUTv2
"""
import pandas as pd
from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers, decoders, processors

TRAIN_CSV = "train.csv"
VAL_CSV = "val.csv"
TEST_CSV = "test.csv"
VOCAB_SIZE = 800
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

# pre-selecting functional groups that should stay as one token
# functional groups: carboxylic acid, acid anhydride, carboxylic ester, amide, nitrile, ketone, alcohol, amine, alkyl halide (F, Br, Cl, I), ether, sulfide, thiol, nitro

"""
title: IUPAC-FAST-TOKENIZER
author: BioMike
date: 2024
availability: https://huggingface.co/knowledgator/IUPAC-FAST-TOKENIZER/blob/main/tokenizer.json
"""
IUPAC_PARTS = sorted([
    # functional groups
    "carboxy", "carboxylic", "oic", "carbonyl", "carboxylate", "oate", "amido", "carboxamide", "amide", "cyano",
    "carbonitrile", "nitrile", "carbaldehyde", "amine", "fluoro", "bromo", "chloro", "iodo", "ether", "sulfide",
    "nitro", "phenyl", "benzene", "hydroxy", "oxo", "oxy", "cyclo", "amino", "hydro", "cyano", "phospho", "butane", "carbono",
    "sulfane", "imino", "idene", "sulfo", "benzo", "oxa", "nitroso", "phosphate", "selen", "boronic", "formyl", "thio",
    "sulfanyl", "boranyl", "boryl", "methyl", "ethyne"
], key=len, reverse=True)

"""
title: Byte-Pair Encoding
author: Hugging Face
date: 2026
availability: https://huggingface.co/learn/llm-course/en/chapter6/5
"""

"""
title: Smiles-TO-iUpac-Translator
author: egonw
date: 2024
code version: Version 2.0 
availability: https://github.com/egonw/Smiles-TO-iUpac-Translator
"""
def build_tokenizer(train_names):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    name_parts = "|".join(IUPAC_PARTS)
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r" "), "isolated"),
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.Split(Regex(r"[^A-Za-z0-9 ]"), "isolated"), # STOUT: open bracket, close bracket, dash symbol etc.
        pre_tokenizers.Split(Regex(r"[A-Z]"), "isolated"), # backup: character based
        pre_tokenizers.Split(Regex(name_parts), "isolated")
    ])

    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -,()[]'.;")
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS, initial_alphabet=alphabet)
    tok.train_from_iterator(train_names, trainer)
    tok.decoder = decoders.Fuse()
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", tok.token_to_id("<bos>")), ("<eos>", tok.token_to_id("<eos>"))]
    )
    tok.enable_padding(pad_id=0, pad_token="<pad>")
    return tok

def report_tokenizer(tok, names):
    enc = tok.encode_batch(list(names))
    valid = sum(tok.decode(e.ids, skip_special_tokens=True) == n for e, n in zip(enc, names))
    unknown = sum(e.ids.count(tok.token_to_id("<unk>")) for e in enc)
    lens = [sum(e.attention_mask) for e in enc] # padding
    print(f"vocab: {tok.get_vocab_size()} | statistic: {valid}/{len(names)} | unknown tokens: {unknown}")
    print(f"tokens/name mean: {sum(lens)/len(lens)}, max: {max(lens)} | chars/name mean: {sum(map(len, names))/len(names)}")

if __name__ == "__main__":
    train_names = pd.read_csv(TRAIN_CSV)["iupac_name"].str.strip().tolist() # only trained on training split
    tok = build_tokenizer(train_names)

    # val and test splits to see if there are any unknown tokens (error analysis)
    for split_name, path in [("train", TRAIN_CSV), ("val", VAL_CSV), ("test", TEST_CSV)]:
        names = pd.read_csv(path)["iupac_name"].str.strip().tolist()
        print(f"--- {split_name} ---")
        report_tokenizer(tok, names)
        lens = sorted(sum(e.attention_mask) for e in tok.encode_batch(names))
        print(f"token length p50/p99/p99.9/max: {lens[len(lens)//2]}/{lens[int(len(lens)*.99)]} {lens[int(len(lens)*.999)]}/{lens[-1]}")
    tok.save("iupac_bpe_tokenizer.json")