import json
import os
import glob
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from utils import preprocess_data, predict, idx2tag
from entity_postprocessor import EntityPostProcessor

# ── CONFIG ────────────────────────────────────────────────────────────────────
CVS_FOLDER = "cvs"
MODEL_PATH = "models/best_model.bin"
INFO_PATH  = "models/best_model_info.json"
MAX_LEN    = 500
NUM_LABELS = 12

# ── HELPERS ───────────────────────────────────────────────────────────────────

def load_best_model_name(info_path):
    return "roberta-base"


def process_pdf(pdf_path, model, tokenizer, processor, device):
    """Process a single PDF and save a _parsed.json next to it."""
    print(f"\n{'─'*60}")
    print(f"[INFO] Processing: {pdf_path}")
    try:
        resume_text = preprocess_data(pdf_path)
        print(f"  ✓ Extracted {len(resume_text)} characters.")

        raw_entities = predict(model, tokenizer, idx2tag, device, resume_text, MAX_LEN)
        print(f"  ✓ Found {len(raw_entities)} raw entities.")

        structured_cv = processor.process_entities(raw_entities)

        output_file = pdf_path.replace(".pdf", "_parsed.json")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(processor.to_json(structured_cv, indent=2))
        print(f"  ✓ Saved → {output_file}")

        # Print a compact summary
        pi = structured_cv.get("personal_info", {})
        print(f"  ℹ  Name: {pi.get('name')}  |  "
              f"Email: {pi.get('email')}  |  "
              f"Location: {pi.get('location')}")

        return True

    except FileNotFoundError:
        print(f"  ❌ File not found: {pdf_path}")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # ── Load model once ──
    model_name = load_best_model_name(INFO_PATH)

    print(f"[INFO] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"[INFO] Loading model: {model_name}")
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
    )
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(state_dict["model_state_dict"])
    model.to(device)
    model.eval()
    print("[INFO] Model loaded.\n")

    processor = EntityPostProcessor()

    # ── Collect all PDFs ──
    pdf_files = sorted(glob.glob(os.path.join(CVS_FOLDER, "*.pdf")))

    if not pdf_files:
        print(f"[WARN] No PDF files found in '{CVS_FOLDER}/'")
        return

    print(f"[INFO] Found {len(pdf_files)} PDF(s) in '{CVS_FOLDER}/'")

    # ── Process each PDF ──
    ok, fail = 0, 0
    for pdf_path in pdf_files:
        success = process_pdf(pdf_path, model, tokenizer, processor, device)
        if success:
            ok += 1
        else:
            fail += 1

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  Done.  ✓ {ok} succeeded   ❌ {fail} failed")
    print(f"  Parsed JSON files saved next to each PDF in '{CVS_FOLDER}/'")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()