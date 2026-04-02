#!/usr/bin/env python3
"""
NLP Projektbericht – Aufgabe 2: Große Sprachmodelle und mathematische Textaufgaben
Experiment-Skript: GSM8K mit Qwen 2.5 32B (RunPod vLLM)

Testet drei Prompt-Strategien: Zero-Shot, Few-Shot, Chain-of-Thought
Autor: Marvin Fox
"""

import json
import re
import time
import os
import sys
import csv
from pathlib import Path
from openai import OpenAI

# ─── Konfiguration ───────────────────────────────────────────────────────────

RUNPOD_API_KEY = os.environ.get("RUNPOD_API_KEY", "YOUR_API_KEY_HERE")
RUNPOD_ENDPOINT = "https://api.runpod.ai/v2/qp4oghy4cyeaiu/openai/v1"
MODEL_NAME = "huihui-ai/qwen2.5-32b-instruct-abliterated"

DATA_DIR = Path(__file__).parent
GSM8K_FILE = DATA_DIR / "gsm8k_test.jsonl"
RESULTS_FILE = DATA_DIR / "experiment_results.json"
RESULTS_CSV = DATA_DIR / "experiment_results.csv"
CHECKPOINT_FILE = DATA_DIR / "experiment_checkpoint.json"

# Anzahl der Aufgaben (None = alle 1319)
MAX_TASKS = None  # Auf z.B. 50 setzen zum Testen

# ─── OpenAI-kompatibler Client für RunPod ────────────────────────────────────

client = OpenAI(
    api_key=RUNPOD_API_KEY,
    base_url=RUNPOD_ENDPOINT,
)

# ─── Few-Shot Beispiele (aus dem GSM8K Trainingsset) ─────────────────────────

FEW_SHOT_EXAMPLES = [
    {
        "question": "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "answer": "6"
    },
    {
        "question": "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "answer": "5"
    },
    {
        "question": "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "answer": "8"
    }
]

COT_EXAMPLES = [
    {
        "question": "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "cot": "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6 trees planted.",
        "answer": "6"
    },
    {
        "question": "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "cot": "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.",
        "answer": "5"
    },
    {
        "question": "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "cot": "Olivia had $23. She bought 5 bagels at $3 each. 5 × 3 = $15. So she has $23 - $15 = $8 left.",
        "answer": "8"
    }
]

# ─── Prompt-Erstellung ───────────────────────────────────────────────────────

def make_zero_shot_prompt(question: str) -> str:
    return (
        "Solve the following math word problem. "
        "Give ONLY the final numerical answer as a single number, nothing else.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

def make_few_shot_prompt(question: str) -> str:
    examples = ""
    for ex in FEW_SHOT_EXAMPLES:
        examples += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"

    return (
        "Solve math word problems. Give ONLY the final numerical answer.\n\n"
        f"{examples}"
        f"Question: {question}\n\n"
        "Answer:"
    )

def make_cot_prompt(question: str) -> str:
    examples = ""
    for ex in COT_EXAMPLES:
        examples += (
            f"Question: {ex['question']}\n"
            f"Let's think step by step: {ex['cot']}\n"
            f"Answer: {ex['answer']}\n\n"
        )

    return (
        "Solve math word problems step by step, then give the final numerical answer.\n\n"
        f"{examples}"
        f"Question: {question}\n\n"
        "Let's think step by step:"
    )

# ─── Antwort-Extraktion ─────────────────────────────────────────────────────

def extract_answer_from_gsm8k(answer_text: str) -> float:
    """Extrahiert die finale Antwort aus dem GSM8K-Format (nach ####)."""
    match = re.search(r'####\s*([-+]?\d[\d,]*\.?\d*)', answer_text)
    if match:
        return float(match.group(1).replace(',', ''))
    return None

def extract_number_from_response(response: str) -> float:
    """Extrahiert die finale Zahl aus der Modellantwort."""
    if not response:
        return None

    response = response.strip()

    # Versuche direkte Zahl am Ende (nach "Answer:" o.ä.)
    # Suche nach der letzten Zahl im Text
    patterns = [
        r'(?:answer|Answer|ANSWER)\s*(?:is|:)\s*([-+]?\$?\d[\d,]*\.?\d*)',
        r'####\s*([-+]?\d[\d,]*\.?\d*)',
        r'\*\*([-+]?\d[\d,]*\.?\d*)\*\*',
        r'([-+]?\$?\d[\d,]*\.?\d*)\s*$',  # Letzte Zahl
    ]

    for pattern in patterns:
        matches = re.findall(pattern, response)
        if matches:
            num_str = matches[-1].replace('$', '').replace(',', '')
            try:
                return float(num_str)
            except ValueError:
                continue

    # Fallback: alle Zahlen finden, letzte nehmen
    all_numbers = re.findall(r'[-+]?\d[\d,]*\.?\d*', response)
    if all_numbers:
        try:
            return float(all_numbers[-1].replace(',', ''))
        except ValueError:
            pass

    return None

# ─── API-Call mit Retry ──────────────────────────────────────────────────────

def call_model(prompt: str, max_retries: int = 3, temperature: float = 0.0) -> str:
    """Sendet einen Prompt an das Qwen-Modell via RunPod."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=512,
                timeout=120,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  [Retry {attempt+1}/{max_retries}] Error: {e}")
            if attempt < max_retries - 1:
                wait = 10 * (attempt + 1)
                print(f"  Warte {wait}s...")
                time.sleep(wait)
    return None

# ─── Checkpoint-System ───────────────────────────────────────────────────────

def load_checkpoint():
    """Lädt den letzten Checkpoint, falls vorhanden."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"results": [], "completed_indices": {}}

def save_checkpoint(checkpoint):
    """Speichert den aktuellen Fortschritt."""
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(checkpoint, f, ensure_ascii=False)

# ─── Hauptexperiment ─────────────────────────────────────────────────────────

def run_experiment():
    """Führt das komplette Experiment durch."""

    # Daten laden
    with open(GSM8K_FILE) as f:
        tasks = [json.loads(line) for line in f]

    if MAX_TASKS:
        tasks = tasks[:MAX_TASKS]

    total = len(tasks)
    print(f"\n{'='*60}")
    print(f"NLP Experiment: GSM8K mit Qwen 2.5 32B")
    print(f"Anzahl Aufgaben: {total}")
    print(f"Prompt-Strategien: Zero-Shot, Few-Shot, Chain-of-Thought")
    print(f"{'='*60}\n")

    # Checkpoint laden
    checkpoint = load_checkpoint()
    results = checkpoint["results"]
    completed = checkpoint["completed_indices"]

    prompt_types = ["zero_shot", "few_shot", "chain_of_thought"]
    prompt_makers = {
        "zero_shot": make_zero_shot_prompt,
        "few_shot": make_few_shot_prompt,
        "chain_of_thought": make_cot_prompt,
    }

    for pt in prompt_types:
        if pt not in completed:
            completed[pt] = set()
        else:
            completed[pt] = set(completed[pt])

    for prompt_type in prompt_types:
        print(f"\n{'─'*60}")
        print(f"▶ Starte: {prompt_type.upper()}")
        print(f"{'─'*60}")

        correct = 0
        errors = 0
        already_done = len(completed[prompt_type])

        # Zähle bereits korrekte
        for r in results:
            if r["prompt_type"] == prompt_type and r["correct"]:
                correct += 1

        for i, task in enumerate(tasks):
            if i in completed[prompt_type]:
                continue

            question = task["question"]
            gold_answer = extract_answer_from_gsm8k(task["answer"])

            prompt = prompt_makers[prompt_type](question)

            print(f"  [{prompt_type}] Aufgabe {i+1}/{total} ", end="", flush=True)

            response = call_model(prompt)
            predicted = extract_number_from_response(response) if response else None

            is_correct = (predicted is not None and gold_answer is not None
                         and abs(predicted - gold_answer) < 0.01)

            if is_correct:
                correct += 1
                print(f"✓ ({predicted})")
            else:
                errors += 1
                print(f"✗ (pred={predicted}, gold={gold_answer})")

            result_entry = {
                "index": i,
                "prompt_type": prompt_type,
                "question": question[:100] + "..." if len(question) > 100 else question,
                "gold_answer": gold_answer,
                "predicted": predicted,
                "correct": is_correct,
                "raw_response": response[:300] if response else None,
            }
            results.append(result_entry)
            completed[prompt_type].add(i)

            # Checkpoint alle 10 Aufgaben
            if (i + 1) % 10 == 0:
                done_count = already_done + i + 1 - len([x for x in range(i+1) if x in completed[prompt_type] and x < already_done + 1])
                acc = correct / max(len(completed[prompt_type]), 1) * 100
                print(f"  ── Checkpoint: {len(completed[prompt_type])}/{total} | Accuracy bisher: {acc:.1f}%")
                checkpoint_save = {
                    "results": results,
                    "completed_indices": {k: list(v) for k, v in completed.items()}
                }
                save_checkpoint(checkpoint_save)

        total_done = len(completed[prompt_type])
        final_acc = correct / max(total_done, 1) * 100
        print(f"\n  ═══ {prompt_type.upper()} FERTIG: {correct}/{total_done} korrekt = {final_acc:.1f}% Accuracy ═══")

    # Finale Ergebnisse speichern
    checkpoint_save = {
        "results": results,
        "completed_indices": {k: list(v) for k, v in completed.items()}
    }
    save_checkpoint(checkpoint_save)

    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # CSV Export
    with open(RESULTS_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["index", "prompt_type", "question",
                                                 "gold_answer", "predicted", "correct"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # Zusammenfassung
    print(f"\n\n{'='*60}")
    print(f"ERGEBNISZUSAMMENFASSUNG")
    print(f"{'='*60}")
    print(f"Modell: {MODEL_NAME}")
    print(f"Datensatz: GSM8K Test ({total} Aufgaben)")
    print(f"{'─'*60}")

    for pt in prompt_types:
        pt_results = [r for r in results if r["prompt_type"] == pt]
        pt_correct = sum(1 for r in pt_results if r["correct"])
        pt_total = len(pt_results)
        acc = pt_correct / max(pt_total, 1) * 100
        print(f"  {pt:20s}: {pt_correct:4d}/{pt_total:4d} korrekt = {acc:6.2f}%")

    print(f"{'─'*60}")
    print(f"Ergebnisse gespeichert in:")
    print(f"  JSON: {RESULTS_FILE}")
    print(f"  CSV:  {RESULTS_CSV}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run_experiment()
