from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from dotenv import load_dotenv
import os
import re

# --- Load biến môi trường ---
load_dotenv()

# ✅ Đường dẫn model EN→VI (ưu tiên local)
MODEL_EN_VI = os.getenv("MODEL_EN_VI", "./train/trained_model")
MODEL_EN_VI = os.path.abspath(MODEL_EN_VI)

# ✅ Model VI→EN luôn lấy từ HuggingFace (nhẹ hơn)
MODEL_VI_EN = os.getenv("MODEL_VI_EN", "Helsinki-NLP/opus-mt-vi-en")

print(f"🔹 Loading EN→VI model from: {MODEL_EN_VI}")
try:
    tokenizer_en_vi = AutoTokenizer.from_pretrained(MODEL_EN_VI, local_files_only=True)
    model_en_vi = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_EN_VI, local_files_only=True
    )
    print("✅ Loaded local EN→VI model successfully!")
except Exception as e:
    print(f"⚠️ Cannot load local EN→VI model: {e}")
    print("🔁 Fallback to HuggingFace model (Helsinki-NLP/opus-mt-en-vi)...")
    tokenizer_en_vi = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-vi")
    model_en_vi = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-vi")

print(f"🔹 Loading VI→EN model from: {MODEL_VI_EN}")
tokenizer_vi_en = AutoTokenizer.from_pretrained(MODEL_VI_EN)
model_vi_en = AutoModelForSeq2SeqLM.from_pretrained(MODEL_VI_EN)
print("✅ Loaded VI→EN model successfully!")

# --- FastAPI app ---
app = FastAPI(title="GGDich Transformer API")


class TranslateRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "✅ GGDich Transformer backend is running (EN↔VI)!"}


def detect_language(text: str) -> str:
    """Xác định ngôn ngữ: vi hoặc en"""
    vietnamese_chars = re.findall(r"[ăâêôơưđáàảãạéèẻẽẹóòỏõọúùủũụíìỉĩị]", text.lower())
    return "vi" if len(vietnamese_chars) > 0 else "en"


@app.post("/translate")
def translate(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        return {"error": "Input text is empty."}

    lang = detect_language(text)
    print(f"🗣️ Input ({lang}): {text}")

    if lang == "en":
        tokenizer, model = tokenizer_en_vi, model_en_vi
        direction = "EN→VI"
    else:
        tokenizer, model = tokenizer_vi_en, model_vi_en
        direction = "VI→EN"

    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_length=128)
    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"💬 Output ({direction}): {translated}")
    return {"direction": direction, "translation": translated}
