"""
Step 3 — Filter and score generated paraphrases.

Rejection criteria:
  - Length ratio outside [0.80, 1.50]
  - Semantic similarity (sentence-transformers cosine) < 0.75
  - NLI contradiction with confidence > 0.60
  - Lexical overlap (Jaccard) > 0.85
  - GPT-2 perplexity > 150 (fluency check)
  - Format artifacts (model leaked prompt boilerplate or returned a literal copy)

Outputs:
  data/filtered/paraphrase_dataset.jsonl        — accepted pairs
  data/filtered/paraphrase_dataset_REJECTED.jsonl — rejected pairs with reasons

Run:
    cd paraphrase-generation
    python data/synthetic_pipeline/step3_filter_and_score.py
"""
import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import nltk
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline, GPT2LMHeadModel, GPT2TokenizerFast
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

GEN_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")
FIL_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "filtered")
os.makedirs(FIL_DATA_DIR, exist_ok=True)

print("Loading semantic similarity model...")
st_model = SentenceTransformer('all-mpnet-base-v2')

print("Loading NLI model...")
nli_pipeline = pipeline(
    "text-classification",
    model="roberta-large-mnli",
    device=0 if torch.cuda.is_available() else -1,
)

print("Loading GPT-2 for perplexity check...")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
gpt2_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")


def compute_metrics(source: str, paraphrase: str) -> dict:
    source_words = source.split()
    para_words = paraphrase.split()
    length_ratio = len(para_words) / max(len(source_words), 1)

    embeddings = st_model.encode([source, paraphrase], convert_to_tensor=True)
    sim = util.cos_sim(embeddings[0], embeddings[1]).item()

    nli_input = f"{source} </s></s> {paraphrase}"
    try:
        nli_res = nli_pipeline(nli_input, truncation=True, max_length=512)[0]
        nli_label = nli_res["label"].lower()
        nli_confidence = nli_res["score"]
    except Exception:
        nli_label = "neutral"
        nli_confidence = 0.0

    s_set = set(w.lower() for w in source_words)
    p_set = set(w.lower() for w in para_words)
    overlap = len(s_set & p_set) / max(len(s_set | p_set), 1)

    cc = SmoothingFunction()
    self_bleu = sentence_bleu([source_words], para_words, smoothing_function=cc.method1) * 100

    inputs = gpt2_tokenizer(paraphrase, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        outputs = gpt2_model(inputs["input_ids"], labels=inputs["input_ids"])
    perplexity = torch.exp(outputs.loss).item()
    fluency_flag = perplexity > 150.0

    lower_para = paraphrase.lower()
    format_flag = (
        "here is the paraphrase" in lower_para
        or "paraphrased paragraph:" in lower_para
        or source in paraphrase
    )

    return {
        "length_ratio": round(length_ratio, 3),
        "semantic_similarity": round(sim, 3),
        "nli_label": nli_label,
        "nli_confidence": round(nli_confidence, 3),
        "lexical_overlap": round(overlap, 3),
        "self_bleu": round(self_bleu, 3),
        "perplexity": round(perplexity, 2),
        "fluency_flag": fluency_flag,
        "format_flag": format_flag,
    }


def process_filtering():
    out_accepted = os.path.join(FIL_DATA_DIR, "paraphrase_dataset.jsonl")
    out_rejected = os.path.join(FIL_DATA_DIR, "paraphrase_dataset_REJECTED.jsonl")

    with open(out_accepted, "w", encoding="utf-8") as accepted_f, \
         open(out_rejected, "w", encoding="utf-8") as rejected_f:

        for domain in ["general", "legal", "medical"]:
            gen_file = os.path.join(GEN_DATA_DIR, f"{domain}_checkpoint.jsonl")
            if not os.path.exists(gen_file):
                continue

            with open(gen_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            print(f"Filtering {domain}: {len(lines)} records...")

            for line in tqdm(lines):
                record = json.loads(line)
                source = record["source_text"]
                para = record["paraphrase_text"]

                metrics = compute_metrics(source, para)
                rejection_reasons = []

                if metrics["length_ratio"] < 0.80 or metrics["length_ratio"] > 1.5:
                    rejection_reasons.append("length_ratio_invalid")
                if metrics["semantic_similarity"] < 0.75:
                    rejection_reasons.append("semantic_similarity_too_low")
                if metrics["nli_label"] == "contradiction" and metrics["nli_confidence"] > 0.6:
                    rejection_reasons.append("nli_contradiction")
                if metrics["lexical_overlap"] > 0.85:
                    rejection_reasons.append("high_lexical_overlap")
                if metrics["fluency_flag"]:
                    rejection_reasons.append("fluency_issues")
                if metrics["format_flag"]:
                    rejection_reasons.append("format_issues")

                record.update(metrics)

                if rejection_reasons:
                    record["decision"] = "reject"
                    record["rejection_reasons"] = rejection_reasons
                    rejected_f.write(json.dumps(record) + "\n")
                else:
                    record["decision"] = "keep"
                    record["rejection_reasons"] = []
                    accepted_f.write(json.dumps(record) + "\n")

    print("Filtering complete!")


if __name__ == "__main__":
    process_filtering()
