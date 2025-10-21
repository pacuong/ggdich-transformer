import os
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# ===============================
# 1️⃣ LOAD MODEL + TOKENIZER
# ===============================
MODEL_NAME = "Helsinki-NLP/opus-mt-en-vi"
print(f"🔹 Loading model: {MODEL_NAME}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ===============================
# 2️⃣ LOAD LOCAL DATASET
# ===============================
print("🔽 Loading local dataset...")

try:
    train_df = pd.read_csv("data/data.tsv", sep="\t", on_bad_lines="skip")
    valid_df = pd.read_csv("data/valid.tsv", sep="\t", on_bad_lines="skip")
except Exception as e:
    raise RuntimeError(f"❌ Error reading data files: {e}")

# Lọc bỏ dòng lỗi, rỗng
train_df = train_df.dropna(subset=["src_text", "tgt_text"])
valid_df = valid_df.dropna(subset=["src_text", "tgt_text"])

print(f"✅ Train samples: {len(train_df)} | Valid samples: {len(valid_df)}")

# Chuyển sang Dataset (HuggingFace format)
train_data = Dataset.from_pandas(train_df)
valid_data = Dataset.from_pandas(valid_df)


# ===============================
# 3️⃣ TOKENIZE DATA
# ===============================
def preprocess(batch):
    # Ép kiểu string và lọc dữ liệu lỗi
    src_texts = [
        str(x) for x in batch["src_text"] if isinstance(x, str) or not pd.isna(x)
    ]
    tgt_texts = [
        str(x) for x in batch["tgt_text"] if isinstance(x, str) or not pd.isna(x)
    ]

    if len(src_texts) == 0 or len(tgt_texts) == 0:
        return {}

    model_inputs = tokenizer(
        src_texts, truncation=True, padding="max_length", max_length=128
    )
    labels = tokenizer(
        text_target=tgt_texts, truncation=True, padding="max_length", max_length=128
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


print("⚙️ Preprocessing dataset...")
tokenized_train = train_data.map(preprocess, batched=True)
tokenized_valid = valid_data.map(preprocess, batched=True)
print("✅ Tokenization done!")

# ===============================
# 4️⃣ TRAINING SETUP
# ===============================
output_dir = "./results"
os.makedirs(output_dir, exist_ok=True)

training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=50,
    predict_with_generate=True,
    fp16=False,
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_valid,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ===============================
# 5️⃣ TRAIN
# ===============================
print("🚀 Starting training...")
trainer.train()
print("✅ Training complete!")

# ===============================
# 6️⃣ SAVE MODEL
# ===============================
model.save_pretrained("./trained_model")
tokenizer.save_pretrained("./trained_model")
print("💾 Model saved to ./trained_model")
