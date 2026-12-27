"""Model Trainer: Image -> IUPAC name with pretrained Vision Transformer encoder and Transformer decoder.

1. Output: Vision Transformer Model trained on specific IUPAC dataset (/iupac_vit)
2. Feature: Reloadable model (for evaluation)

Code orientation and adaption with changes (list, details above code bits):
* DECIMER.ai
* Hugging Face Vision Transformer
"""
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from transformers import ViTModel, ViTImageProcessor, BertConfig, BertLMHeadModel, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed

# config/parameters ---
"""
title: Vision Transformer (ViT)
author: Hugging Face
date: 2026
availability: https://huggingface.co/docs/transformers/en/model_doc/vit
"""
SEED = 42
MODEL_DIR = "iupac_vit"
TRAIN_CSV = "split_sets/train.csv"
VAL_CSV = "split_sets/val.csv"
TOKENIZER_JSON = "iupac_bpe_tokenizer.json"
ENCODER = "google/vit-base-patch16-224-in21k"
IMG_SIZE = 224
MAX_LEN = 128 # longest tokenized name 131 -> next training phase: MAX_LEN = 135 --> see bachelorarbeit discussion limitation


# decoder (DECIMER: 6 layers, 8 heads, d=512, dropout=0.1)
"""
title: DECIMER-Image_Transformer
author: kohulan
date: 2024
availability: https://github.com/Kohulan/DECIMER-Image_Transformer
"""
DEC_LAYERS = 6
DEC_HEADS = 8
DEC_DIM = 512
DEC_FFN = 2048
DROPOUT = 0.1

# optimisation
LR = 1e-4
WARM_STEPS = 100 # DECIMER; 0 = constant LR
BATCH_SIZE = 64
EPOCHS = 12

PAD, BOS, EOS = 0, 1, 2
tok = Tokenizer.from_file(TOKENIZER_JSON)
tok.no_padding()
VOCAB = tok.get_vocab_size()

processor = ViTImageProcessor.from_pretrained(ENCODER, size={"height": IMG_SIZE, "width": IMG_SIZE})

# data ---
class CompoundDataset(Dataset):
    def __init__(self, csv):
        self.df = pd.read_csv(csv)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        img = processor(Image.open(row["image_path"]).convert("RGB"), return_tensors="pt").pixel_values[0]
        ids = tok.encode(row["iupac_name"].strip()).ids[1:MAX_LEN + 1]
        ids[-1] = EOS # making sure <eos> is there --> error analysis, if missing: truncated/looped output
        return {"pixel_values": img, "labels": torch.tensor(ids)}

def collate(batch):
    labels = torch.nn.utils.rnn.pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100)
    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]), "labels": labels}

# model ---
"""
title: Vision Transformer (ViT)
author: Hugging Face
date: 2026
availability: https://huggingface.co/docs/transformers/en/model_doc/vit
"""
def build_model():
    dec_config = BertConfig(vocab_size=VOCAB, hidden_size=DEC_DIM, num_hidden_layers=DEC_LAYERS, num_attention_heads=DEC_HEADS, intermediate_size=DEC_FFN, hidden_dropout_prob=DROPOUT, attention_probs_dropout_prob=DROPOUT, max_position_embeddings=MAX_LEN + 2, pad_token_id=PAD, is_decoder=True, add_cross_attention=True)
    model = VisionEncoderDecoderModel(encoder=ViTModel.from_pretrained(ENCODER, add_pooling_layer=False), decoder=BertLMHeadModel(dec_config))
    model.config.decoder_start_token_id = BOS
    model.config.pad_token_id = PAD
    model.config.eos_token_id = EOS
    model.config.vocab_size = VOCAB
    model.generation_config.max_length = MAX_LEN + 1
    return model

# plots ---
def plot_history(history):
    train = [(h["epoch"], h["loss"]) for h in history if "loss" in h]
    val = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
    pd.DataFrame(history).to_csv(f"{MODEL_DIR}/history_log.csv", index=False)
    plt.figure(figsize=(8, 6))
    plt.plot(*zip(*train), label="Training Loss")
    plt.plot(*zip(*val), label="Validation Loss")
    plt.xlabel("Epoche")
    plt.ylabel("Loss (Cross-Entropy)")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/learning_curve.png")
    plt.show()

if __name__ == "__main__":
    set_seed(SEED)
    model = build_model()

    """
    title: DECIMER-Image_Transformer
    author: kohulan
    date: 2024
    availability: https://github.com/Kohulan/DECIMER-Image_Transformer
    """
    args = Seq2SeqTrainingArguments(
        output_dir=MODEL_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_steps=WARM_STEPS,
        lr_scheduler_type="cosine", # DECIMER.ai
        weight_decay=0.01,
        bf16=True, # NVIDIA GPU 50-series
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to="none",
        seed=SEED
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=CompoundDataset(TRAIN_CSV), eval_dataset=CompoundDataset(VAL_CSV), data_collator=collate)
    trainer.train()
    trainer.save_model(MODEL_DIR)
    tok.save(f"{MODEL_DIR}/tokenizer.json")
    processor.save_pretrained(MODEL_DIR)
    plot_history(trainer.state.log_history)