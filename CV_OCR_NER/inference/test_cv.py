import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from utils import preprocess_data, predict, idx2tag
from entity_postprocessor import EntityPostProcessor

# ── CONFIG ────────────────────────────────────────────────────────────────────
PDF_PATH   = "cvs\cv_10_Ji-Woo_Kim.pdf"          # change to your CV path
MODEL_PATH = "models/best_model.bin"
INFO_PATH  = "models/best_model_info.json"
MAX_LEN    = 500
NUM_LABELS = 12

def load_best_model_name(info_path):
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        name = info["model_name"]
        f1   = info.get("val_entity_f1", "?")
        print(f"[INFO] Best model: {name}  (val F1={f1})")
        return name
    # fallback if metadata missing
    print("[WARN] best_model_info.json not found — defaulting to roberta-base")
    return "roberta-base"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}\n")

    model_name = load_best_model_name(INFO_PATH)

    print(f"[INFO] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"[INFO] Loading model architecture: {model_name}")
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
    )

    print(f"[INFO] Loading weights from: {MODEL_PATH}")
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(state_dict["model_state_dict"])
    model.to(device)
    model.eval()
    print("[INFO] Model loaded successfully!\n")

    processor = EntityPostProcessor()

    print(f"[INFO] Processing: {PDF_PATH}")
    try:
        resume_text = preprocess_data(PDF_PATH)
        print(f"✓ Extracted {len(resume_text)} characters.\n")

        raw_entities = predict(model, tokenizer, idx2tag, device, resume_text, MAX_LEN)
        print(f"✓ Found {len(raw_entities)} raw entities.\n")

        structured_cv = processor.process_entities(raw_entities)

        print("\n" + "=" * 60)
        print("  CV DATA (After Post-Processing)")
        print("=" * 60)
        print(processor.to_json(structured_cv, indent=2))

        output_file = PDF_PATH.replace(".pdf", "_parsed.json")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(processor.to_json(structured_cv, indent=2))
        print(f"\n✓ Saved to: {output_file}")

    except FileNotFoundError:
        print(f"❌ File not found: {PDF_PATH}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()