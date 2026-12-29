# Small Brain, Big Reasoning
## IIT Hyderabad Innov-AI-tion 2027

## 1. Project Overview

This project fine-tunes Qwen3-1.7B for structured reasoning tasks using supervised fine-tuning (SFT) with Low-Rank Adaptation (LoRA) on the competition training data.

The model addresses eight reasoning families: arithmetic, blood relations, calendar, coding, direction, scheduling, seating arrangement and number series.

## 2. Final Model

- **Base model:** Qwen3-1.7B
- **Parameters:** 1,720,574,976
- **Training dataset:** 50,000 examples
- **Fine-tuning:** LoRA / SFT
- **Final training loss:** 0.078252
- **Epochs:** 1
- **Learning rate:** 0.0002
- **LoRA rank:** 8
- **Maximum sequence length:** 1024
- **Micro batch size:** 1
- **Gradient accumulation:** 16
- **Inference mode:** Non-thinking (`enable_thinking=False`)
- **Final adapter:** Experiment 5, 50K

## 3. Evaluation

The final model achieved **72.00% accuracy (720/1000)** on the labelled development set.

| Family | Correct | Accuracy |
|---|---:|---:|
| Arithmetic | 109/125 | 87.2% |
| Blood relations | 110/125 | 88.0% |
| Calendar | 71/125 | 56.8% |
| Coding | 66/125 | 52.8% |
| Direction | 123/125 | 98.4% |
| Scheduling | 69/125 | 55.2% |
| Seating | 71/125 | 56.8% |
| Series | 101/125 | 80.8% |
| **Overall** | **720/1000** | **72.0%** |

## 4. Repository Structure

```text
small-brain-big-reasoning/
├── README.md
├── solve.py
├── requirements.txt
├── training/
│   └── train_sft_checkpointed_recovered.py
├── data/
│   └── README.md
├── logs/
│   ├── train_config.json
│   ├── train_metrics.json
│   ├── log_history.jsonl
│   └── run_summary.json
├── results/
│   ├── predictions.csv
│   ├── generations.jsonl
│   └── run_info.json
└── TECHNICAL_REPORT.pdf
```

## 5. Environment Setup

The project was developed and tested in a Kaggle GPU environment.

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

The recorded environment used:
- PyTorch 2.11.0+cu130
- Transformers 5.20.2
- PEFT 0.21.2
- CUDA-enabled GPU environment

Use compatible versions when reproducing the experiments.

## 6. Training Reproduction

The final model was trained for one epoch on 50,000 competition training examples using LoRA-based SFT.

Training configuration:

```bash
python train_sft_checkpointed_recovered.py \
  --model /path/to/qwen3-1.7b \
  --train /path/to/train.jsonl \
  --out /path/to/output \
  --n 50000 \
  --epochs 1 \
  --lr 0.0002 \
  --rank 8 \
  --max-len 1024 \
  --micro-bs 1 \
  --grad-accum 16
```

Checkpoint configuration:
- Save every 100 steps.
- Retain at most two checkpoints.

The supplied training script is reconstructed from the official starter-kit script and the documented checkpoint-saving modification. The original training run's configuration and metrics are preserved in `logs/`.

## 7. Inference

Run the final model using the organiser-compatible command:

```bash
python solve.py \
  --input test_inputs.jsonl \
  --output-dir out/ \
  --weights-dir weights/
```

Expected output files:

- `out/predictions.csv`
- `out/generations.jsonl`
- `out/run_info.json`

The inference process uses the Qwen3-1.7B base model and the final Experiment 5 LoRA adapter.

## 8. Model Weights and Integrity

The final model consists of the Qwen3-1.7B base model and the Experiment 5 50K LoRA adapter.

- **Adapter SHA256:** `da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5`
- **Base model:** Qwen3-1.7B
- **Base model download:** [Add fixed-version model link]
- **Adapter download:** [Add fixed-version adapter link]
- **Base model shard hashes:** Recorded in the final submission integrity records.

Preserve the exact base model and adapter versions when reproducing the results.

## 9. Inference Verification

The final inference script was tested on 1,000 unlabelled development questions using one NVIDIA Tesla T4 GPU.

- Runtime: 916.2 seconds
- Average generated tokens: 165 per question
- Non-empty predictions: 1,000/1,000
- Empty predictions: 0
- Official format validator: VALID

This test verifies inference execution and output format. It does not establish accuracy on the unlabelled dataset.

## 10. Hardware and Compute

Training and evaluation were performed using Kaggle GPU environments.

The final training run used one epoch. Training configuration, recorded metrics, and available logs are included in the `logs/` directory.

Exact hardware allocation and GPU-hour details should be taken from the final training records.

## 11. Dataset and Model Disclosure

- **Base model:** Qwen3-1.7B.
- **Training data:** Official Small Brain, Big Reasoning competition starter-kit training dataset, using 50,000 examples.
- **Fine-tuning method:** LoRA-based supervised fine-tuning.
- **Additional external datasets:** [Disclose any actually used, or state none after verification.]

Dataset access instructions: See `data/README.md`.

## 12. Limitations

The reported 72.00% is labelled development-set accuracy, not a competition leaderboard score or hidden-test result.

The unlabelled inference test has no gold answers, so its accuracy is unknown.

## 13. Technical Report

See `TECHNICAL_REPORT.pdf` for the methodology, experiments, ablations, error analysis, compute usage and model/data disclosure.

## 14. Team

**Project:** Small Brain, Big Reasoning  
**Event:** Innov-AI-tion 2027  
**Institution:** IIT Hyderabad
