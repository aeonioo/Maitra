
# Maitra

<p align="center">
  <img src="assets/maitra-sketchy-relay-charcoal.svg" width="100%" alt="MAITRA — Maithili Medical Dialogue"/>
</p>

### Maithili Medical Dialogue Dataset & Domain-Specific LLM

Maitra is a language-resource and model adaptation project that converts English medical conversations into **everyday Maithili (Devanagari)** and prepares them for domain specific LLM fine-tuning. The goal is to make basic health information more accessible to Maithili speakers who primarily encounter medical content in English or formal Hindi.

 **Status:** Phase I (~40%) - dataset pipeline implemented; fine-tuning and evaluation planned. No trained model is released yet.

## Workflow

```mermaid
flowchart TD
    A["AI Medical Chatbot<br/>~250k English pairs"] --> B["Extract & clean<br/>Repair rather than reject"]
    B --> C["English dataset<br/>Up to 50k pairs"]
    C --> D["Term simplification<br/>Number & drug protection"]
    D --> E["IndicTrans2<br/>English → Maithili"]
    E --> F["Translated dataset<br/>Automatic quality flags"]
    F --> G["Gemma 4 12B<br/>Terminology refinement"]
    G --> H{"Validation"}
    H -->|Pass| I["Refined dataset"]
    H -->|Fail| J["Keep original + flag"]
    J --> I
    I --> K["Native-speaker review"]
    K --> L["LoRA fine-tuning<br/>Phase II"]
    L --> M["Model evaluation<br/>Phase II"]
```

## Dataset Pipeline

**Source:** [`ruslanmv/ai-medical-chatbot`](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot) English `Patient` / `Doctor` conversations, streamed from Hugging Face.

| Parameter | Value |
|---|---|
| Records scanned | Up to 260,000 |
| Target size | 50,000 pairs |
| Sampling | Random, seed 42 |
| Maximum response length | 1,000 characters |

**Extraction & cleaning**

The initial filters retained only ~6% of records. They were redesigned around *repair rather than rejection*: remove filler text and trailing advertisements, trim long replies at sentence boundaries, filter empty or question-heavy responses, deduplicate by patient text and track rejection counts.

**Translation**

[`IndicTrans2 EN-Indic 200M`](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) translates English into Maithili using `mai_Deva`. Medical term simplification, drug-name and number protection, punctuation cleanup and automatic quality flags address common translation errors.

Throughput optimizations include length-sorted batching, beam size 2 and batch size 64 on GPU. Kaggle progress is saved every 10 chunks to a private Hugging Face repository, allowing interrupted runs to resume.

**Terminology refinement**

[`Gemma 4 12B Instruct`](https://huggingface.co/models?search=Gemma%204) runs locally in 4-bit quantization on a Kaggle T4. Its task is restricted to converting medical and drug names into their English pronunciations written in Devanagari, without rewriting the surrounding text.

A validation layer checks numerical consistency, output length, excessive changes, stray Latin words and bracket balance. Invalid generations retain the original translation and are flagged through `gemma_flags` for review.

we did a full-scale inference on 50k examples.

**Native-speaker feedback**

An informal sample review by one Maithili speaker estimated 90–95% naturalness. It identified translated medical terminology and uncommon everyday vocabulary as the main issues, motivating the refinement stage. This is not a formal annotation study.

## Models

| Purpose | Model | Configuration |
|---|---|---|
| Translation | IndicTrans2 EN-Indic 200M | `mai_Deva` |
| Refinement | Gemma 4 12B Instruct | Local, 4-bit |
| Early experiments | Gemini API | Dropped due to quota |
| Fine-tuning (planned) | MedGemma 4B | QLoRA, 4-bit |

## Phase II

- **Fine-tuning:** Adapt MedGemma 4B using QLoRA, `peft` and `trl` on a Kaggle T4. Train on reviewed, unflagged rows with separate validation and test splits.
- **Evaluation:** BLEU, chrF, medical correctness (terminology, drugs and dosages), colloquial stress tests, manual 1–5 comparison against ChatGPT on identical inputs and native-speaker feedback.

*Both stages are planned, not completed.*

## Repository Structure

```text
maithili-medical-llm/
├── data/
│   ├── raw/
│   ├── translated/
│   ├── refined/
│   ├── reviewed/
│   └── processed/
├── notebooks/
│   ├── maithili_pipeline_kaggle.ipynb
│   └── maithili_gemma_refine_kaggle.ipynb
├── src/
│   ├── extract_dataset.py
│   ├── clean_translate.py
│   ├── refine_translations.py
│   ├── prepare_training_data.py
│   ├── train_lora.py
│   └── evaluate.py
├── models/lora_adapter/
├── evaluation/
│   ├── standard_metrics/
│   ├── medical_benchmark/
│   └── native_speaker_feedback/
└── README.md
```

*Training and evaluation scripts and model directories are planned Phase II components.*

## Resources

**Kaggle Notebooks**

| Notebook | Description |
|---|---|
| [English medical data cleaning & Maithili translation](https://www.kaggle.com/code/aeonio/englishmeddata-cleaning-and-maithili-translation) | Extraction, cleaning and translation |
| Gemma 4 refinement | Coming soon |

**Hugging Face Dataset**

[`aeooooppppp/maithili-progress`](https://huggingface.co/datasets/aeooooppppp/maithili-progress)

| File | Description |
|---|---|
| [dataset_maithili.csv](https://huggingface.co/datasets/aeooooppppp/maithili-progress/blob/main/dataset_maithili.csv) | IndicTrans2 output |
| [dataset_maithili_gemma.csv](https://huggingface.co/datasets/aeooooppppp/maithili-progress/blob/main/dataset_maithili_gemma.csv) | Gemma-refined output |

**Dataset schema**

| File | Key columns |
|---|---|
| `dataset_en.csv` | `id`, `patient`, `doctor` |
| `dataset_maithili.csv` | `id`, `patient_maithili`, `doctor_maithili`, `patient`, `doctor`, `flags`, `needs_review` |
| `dataset_maithili_gemma.csv` | Previous columns + `gemma_flags` |

## Getting Started

**Recommended: Kaggle**

Requirements: T4 GPU, Internet enabled, Hugging Face `HF_TOKEN` with Write access in Kaggle Secrets, and accepted IndicTrans2 / Gemma model terms.

1. Run `maithili_pipeline_kaggle.ipynb` for extraction, cleaning and translation.
2. Start with `TEST = None` for the full run.
3. Run `maithili_gemma_refine_kaggle.ipynb` for refinement. It restores progress from the private Hugging Face repository.

**Local execution**

```bash
uv add "transformers==4.46.3" "datasets==3.6.0" sentencepiece sacremoses pandas tqdm torch
hf auth login
```

Use the project's `.venv` interpreter. `transformers` is pinned because IndicTrans2's remote code depends on `transformers.onnx`, removed in newer versions. Extraction works on CPU; translation and refinement require a GPU for practical full-scale execution.

---

*MAITRA is an experimental medical-language dataset project. Its machine-translated content has not been clinically validated.*
