"""
Step 1 — Source 100 paragraphs per domain from public HuggingFace datasets.

Sources:
  general  — Wikipedia (wikimedia/wikipedia, 20231101.en)
  legal    — SCOTUS opinions (lex_glue, scotus)
  medical  — PubMed abstracts (ccdv/pubmed-summarization)

Filter criteria:
  - 200–400 words
  - Single coherent paragraph (no double newlines, no bullet lists)
  - At least 95% of characters are alphanumeric or standard punctuation

Outputs:
  data/raw/general.jsonl
  data/raw/legal.jsonl
  data/raw/medical.jsonl

Run:
    cd paraphrase-generation
    python data/synthetic_pipeline/step1_source_paragraphs.py
"""
import os
import json
import re
import sys
from datetime import datetime
from hashlib import md5

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from datasets import load_dataset
from tqdm import tqdm

TARGET_COUNT = 100
WORD_COUNT_MIN = 200
WORD_COUNT_MAX = 400

RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")
os.makedirs(RAW_DATA_DIR, exist_ok=True)


def is_valid_paragraph(text: str) -> bool:
    words = text.strip().split()
    if not (WORD_COUNT_MIN <= len(words) <= WORD_COUNT_MAX):
        return False
    if '\n\n' in text.strip() or '\r\n\r\n' in text.strip():
        return False
    if re.search(r'(?m)^[-*•]\s', text):
        return False
    alpha_num_count = len(re.findall(r'[\w\s.,;:!?\'\"()-]', text))
    if alpha_num_count / max(len(text), 1) < 0.95:
        return False
    return True


def get_hash(text: str) -> str:
    return md5(text.encode('utf-8')).hexdigest()


def source_domain(domain, dataset_path, dataset_name, text_field, url_field_func, split="train", max_scan=50000):
    print(f"Sourcing {domain} from {dataset_path}...")

    dataset = load_dataset(dataset_path, dataset_name, split=split, streaming=True)

    results = []
    seen_hashes = set()
    scanned = 0

    for item in tqdm(dataset):
        if len(results) >= TARGET_COUNT:
            break
        if scanned >= max_scan:
            print(f"Reached max scan limit for {domain}. Found {len(results)}.")
            break

        scanned += 1
        raw_text = item.get(text_field, "")
        if not raw_text:
            continue

        paragraphs = re.split(r'\n\s*\n', raw_text)

        for p in paragraphs:
            p = p.strip()
            p = re.sub(r'\s*\n\s*', ' ', p)

            if is_valid_paragraph(p):
                p_hash = get_hash(p)
                if p_hash not in seen_hashes:
                    seen_hashes.add(p_hash)
                    results.append({
                        "id": f"{domain}_{len(results):06d}",
                        "domain": domain,
                        "text": p,
                        "word_count": len(p.split()),
                        "source_type": "real_world",
                        "source_name": dataset_path,
                        "source_url_or_id": url_field_func(item),
                        "license": "Public Domain / Open Access",
                        "retrieved_at": datetime.utcnow().isoformat(),
                    })
                    if len(results) >= TARGET_COUNT:
                        break

    output_path = os.path.join(RAW_DATA_DIR, f"{domain}.jsonl")
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

    print(f"Saved {len(results)} paragraphs to {output_path}")


if __name__ == "__main__":
    print("Sourcing paragraphs for all three domains...")

    source_domain(
        domain="general",
        dataset_path="wikimedia/wikipedia",
        dataset_name="20231101.en",
        text_field="text",
        url_field_func=lambda item: item.get("url", "unknown_url"),
        max_scan=100000,
    )

    source_domain(
        domain="legal",
        dataset_path="lex_glue",
        dataset_name="scotus",
        text_field="text",
        url_field_func=lambda item: "https://huggingface.co/datasets/lex_glue",
        max_scan=100000,
    )

    source_domain(
        domain="medical",
        dataset_path="ccdv/pubmed-summarization",
        dataset_name="document",
        text_field="abstract",
        url_field_func=lambda item: "https://huggingface.co/datasets/ccdv/pubmed-summarization",
        max_scan=100000,
        split="train",
    )

    print("\nSourcing complete!")
    import os as _os
    _os._exit(0)  # force exit to prevent hanging dataset streaming threads
