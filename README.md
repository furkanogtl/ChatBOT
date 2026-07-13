import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Yapay zeka modeli {device.upper()} üzerinde web için hazırlanıyor, lütfen bekleyin...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
).to(device)

MAX_NEW_TOKENS = 256
MAX_TURNS = 6

SYSTEM_PROMPT = "Sen yardımcı, samimi ve Türkçe konuşan bir yapay zeka asistanısın."

def cevap_uret(mesaj, gecmis):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # 1. BÜYÜK DÜZELTME: Gradio versiyonlarına karşı tam koruma
    if gecmis:
        for tur in gecmis[-MAX_TURNS:]:
            # Eğer veri Gradio'dan sözlük (dictionary) olarak geliyorsa
            if isinstance(tur, dict):
                messages.append({
                    "role": tur.get("role", "user"), 
                    "content": str(tur.get("content", ""))
                })
            # Eğer veri klasik liste olarak [kullanıcı, bot] geliyorsa
            elif isinstance(tur, list) or isinstance(tur, tuple):
                kullanici_mesaji = tur[0]
                bot_mesaji = tur[1] if len(tur) > 1 else None
                
                if kullanici_mesaji:
                    messages.append({"role": "user", "content": str(kullanici_mesaji)})
                if bot_mesaji:
                    messages.append({"role": "assistant", "content": str(bot_mesaji)})

    # Gelen yeni mesaj bazen Gradio'dan metin değil, sözlük olarak da düşebiliyor (bunu da korumaya aldık)
    mesaj_metni = str(mesaj.get("content", "")) if isinstance(mesaj, dict) else str(mesaj)
    messages.append({"role": "user", "content": mesaj_metni})

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    try:
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
        )
    except Exception as e:
        return f"Üzgünüm, arka planda bir model üretimi hatası oluştu: {e}"

    yeni_tokenlar = output_ids[0][inputs["input_ids"].shape[-1]:]
    yanit = tokenizer.decode(yeni_tokenlar, skip_special_tokens=True).strip()

    return yanit or "Hmm, ne demek istediğini tam anlayamadım, tekrar söyler misin?"

# Gradio Sohbet Arayüzünü Oluştur
arayuz = gr.ChatInterface(
    fn=cevap_uret,
    title="🤖 Benim Yapay Zeka Asistanım (GPU Güçlendirmeli)",
    description="Bu model Google Colab GPU'su üzerinde çalışmaktadır."
)

if __name__ == "__main__":
    arayuz.launch(share=True, debug=True)
