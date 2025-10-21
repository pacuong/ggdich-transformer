from datasets import load_dataset
import os, zipfile, random

os.makedirs("data", exist_ok=True)
print("🔽 Đang tải dataset từ HuggingFace (Anh–Việt)...")

# Tải và lấy 1650 mẫu → thành 3300 cặp song ngữ (Anh-Việt + Việt-Anh)
ds = load_dataset("NghiemAbe/translation-vietnamese-english")["train"]
samples = ds.shuffle(seed=42).select(range(0, 1650))

data = []
for item in samples:
    en, vi = item["en"].strip(), item["vi"].strip()
    data.append(("en", "vi", en, vi))
    data.append(("vi", "en", vi, en))

random.shuffle(data)
split = int(len(data) * 0.9)
train, valid = data[:split], data[split:]


def write_tsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("src_lang\ttgt_lang\tsrc_text\ttgt_text\n")
        for row in rows:
            f.write("\t".join(row) + "\n")


write_tsv("data/data.tsv", train)
write_tsv("data/valid.tsv", valid)

with zipfile.ZipFile("data-basic.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write("data/data.tsv")
    z.write("data/valid.tsv")

print("✅ Hoàn tất! File data-basic.zip đã tạo xong.")
