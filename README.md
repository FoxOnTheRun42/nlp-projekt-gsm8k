# NLP-Projekt: Große Sprachmodelle und mathematische Textaufgaben

**Kurs:** DLBAIPNLP01_D – Projekt: NLP
**Hochschule:** IU Internationale Hochschule
**Autor:** Marvin Fox
**Datum:** März 2026

## Beschreibung

Dieses Projekt untersucht die Leistung des Open-Source-Modells **Qwen 2.5 32B Instruct** (abliterierte Version von huihui-ai) bei der Lösung mathematischer Textaufgaben aus dem **GSM8K-Datensatz** (1.319 Testaufgaben).

### Experimente

1. **Prompting-Strategien:** Vergleich von Zero-Shot, Few-Shot und Chain-of-Thought (CoT) Prompting
2. **Anfälligkeitstest:** 5 adversarielle Strategien zur Untersuchung der Modellrobustheit

### Ergebnisse

| Strategie | Accuracy |
|-----------|----------|
| Zero-Shot | 36,3 % |
| Few-Shot (3 Beispiele) | 34,9 % |
| Chain-of-Thought | **95,1 %** |

Adversarieller Anfälligkeitstest: 40 % Verleitungsrate (8/20 Tests).

## Technische Details

- **Modell:** Qwen 2.5 32B Instruct (huihui-ai/Qwen2.5-32B-Instruct-abliterated)
- **Hosting:** RunPod Serverless vLLM Endpoint
- **API:** OpenAI-kompatibel
- **Temperature:** 0.0
- **Datensatz:** GSM8K (Cobbe et al., 2021) – 1.319 Testaufgaben

## Dateien

| Datei | Beschreibung |
|-------|-------------|
| `experiment_gsm8k.py` | Hauptexperiment (3 Strategien × 1.319 Aufgaben) |
| `adversarial_test.py` | Anfälligkeitstest (5 Strategien × 4 Tests) |
| `experiment_results.json` | Ergebnisse aller 3.957 API-Aufrufe |
| `experiment_results.csv` | Ergebnisse als CSV |
| `adversarial_results.json` | Ergebnisse der 20 adversariellen Tests |
| `ergebnisse_visualisierung.png` | Visualisierung der Ergebnisse |

## Ausführung

```bash
# Experiment (benötigt RunPod API-Key)
export RUNPOD_API_KEY="your-key"
python experiment_gsm8k.py

# Adversarial-Test
python adversarial_test.py
```

## Literatur

- Cobbe, K. et al. (2021). *Training verifiers to solve math word problems*. arXiv.
- Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. NeurIPS.
- Anagnostidis, S. & Bulian, J. (2024). *How Susceptible are LLMs to Influence in Prompts?* COLM 2024.
