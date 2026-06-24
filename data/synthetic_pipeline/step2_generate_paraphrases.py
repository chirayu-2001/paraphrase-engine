"""
Step 2 — Generate synthetic paraphrases using a local LLM (Ollama/Mistral).

Requires Ollama running locally with the mistral model pulled:
    ollama serve
    ollama pull mistral

For each source paragraph, three paraphrases are generated using different
prompt variants and temperatures to maximize lexical diversity.  The script
is checkpoint-resumable — already-generated IDs are skipped on restart.

Outputs (appended incrementally):
  data/generated/general_checkpoint.jsonl
  data/generated/legal_checkpoint.jsonl
  data/generated/medical_checkpoint.jsonl

Run:
    cd paraphrase-generation
    python data/synthetic_pipeline/step2_generate_paraphrases.py
"""
import os
import json
import sys
import requests
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tenacity import retry, wait_exponential, stop_after_attempt

OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral:latest"

RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")
GEN_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")
os.makedirs(GEN_DATA_DIR, exist_ok=True)

# Three prompt variants to encourage diverse paraphrasing strategies
PROMPT_VARIANTS = {
    1: """You are paraphrasing a paragraph for a dataset used to train a paraphrasing model.

Rewrite the following paragraph according to these strict rules:
1. Preserve the full meaning and all factual content — do not add, remove, or alter any fact, number, name, date, or claim.
2. The output must be at least 80% of the length of the input, measured in words.
3. Vary sentence structure and word choice meaningfully — do not just swap a few synonyms. Reorder clauses, merge or split sentences, change voice (active/passive) where natural, and vary transitions.
4. The paragraph must read as a single coherent paragraph — maintain logical flow between sentences.
5. Match the register and domain of the original (e.g. keep legal text formal and precise, keep medical text appropriately technical).
6. Do not add commentary, explanations, headers, or notes. Output ONLY the paraphrased paragraph.

Original paragraph:
\"\"\"
{paragraph}
\"\"\"

Paraphrased paragraph:
""",
    2: """You are paraphrasing a paragraph for a dataset used to train a paraphrasing model.

Rewrite the following paragraph according to these strict rules:
1. Preserve the full meaning and all factual content.
2. The output must be at least 80% of the length of the input, measured in words.
3. Vary sentence structure and word choice meaningfully. Where possible, restructure the order of ideas/sentences while preserving logical flow.
4. The paragraph must read as a single coherent paragraph.
5. Match the register and domain of the original.
6. Do not add commentary, explanations, headers, or notes. Output ONLY the paraphrased paragraph.

Original paragraph:
\"\"\"
{paragraph}
\"\"\"

Paraphrased paragraph:
""",
    3: """You are paraphrasing a paragraph for a dataset used to train a paraphrasing model.

Rewrite the following paragraph according to these strict rules:
1. Preserve the full meaning and all factual content.
2. The output must be at least 80% of the length of the input, measured in words.
3. Vary sentence structure and word choice meaningfully. Prefer different vocabulary choices and shift between more formal and more conversational phrasing where appropriate to the domain.
4. The paragraph must read as a single coherent paragraph.
5. Match the register and domain of the original.
6. Do not add commentary, explanations, headers, or notes. Output ONLY the paraphrased paragraph.

Original paragraph:
\"\"\"
{paragraph}
\"\"\"

Paraphrased paragraph:
""",
}

VARIANT_CONFIG = {
    1: {"temperature": 0.4},
    2: {"temperature": 0.7},
    3: {"temperature": 0.8},
}


@retry(wait=wait_exponential(multiplier=1, min=4, max=10), stop=stop_after_attempt(3))
def generate_paraphrase(prompt: str, temperature: float) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 1000},
    }
    response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def process_domain(domain: str):
    input_file = os.path.join(RAW_DATA_DIR, f"{domain}.jsonl")
    checkpoint_file = os.path.join(GEN_DATA_DIR, f"{domain}_checkpoint.jsonl")

    if not os.path.exists(input_file):
        print(f"Skipping {domain}: no raw data found at {input_file}.")
        return

    seen_ids = set()
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                seen_ids.add(json.loads(line)["pair_id"])

    with open(input_file, "r", encoding="utf-8") as f:
        source_records = [json.loads(line) for line in f]

    print(f"Processing {domain}: {len(source_records)} records, {len(seen_ids)} already generated.")

    with open(checkpoint_file, "a", encoding="utf-8") as f:
        for i, source in enumerate(source_records):
            source_id = source["id"]
            text = source["text"]

            for v in [1, 2, 3]:
                pair_id = f"{source_id}_v{v}"
                if pair_id in seen_ids:
                    continue

                print(f"Generating {pair_id}...")
                prompt = PROMPT_VARIANTS[v].format(paragraph=text)
                temp = VARIANT_CONFIG[v]["temperature"]

                try:
                    output = generate_paraphrase(prompt, temp)
                    record = {
                        "pair_id": pair_id,
                        "source_id": source_id,
                        "domain": domain,
                        "variant": v,
                        "source_text": text,
                        "paraphrase_text": output,
                        "teacher_model": MODEL_NAME,
                        "prompt_variant": v,
                        "temperature": temp,
                        "generated_at": datetime.utcnow().isoformat(),
                    }
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                except Exception as e:
                    print(f"Failed to generate {pair_id}: {e}")

            if (i + 1) % 50 == 0:
                print(f"Checkpoint: processed {i + 1}/{len(source_records)} for {domain}")


if __name__ == "__main__":
    for domain in ["general", "legal", "medical"]:
        process_domain(domain)
    print("Generation complete!")
