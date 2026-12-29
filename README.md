# Small Brain, Big Reasoning

## IIT Hyderabad Innov-AI-tion 2027

## 1. Project Overview

This project fine-tunes Qwen3-1.7B for structured reasoning tasks using supervised fine-tuning (SFT) with Low-Rank Adaptation (LoRA) on the competition training data.

The model addresses eight reasoning families:

- Arithmetic
- Blood relations
- Calendar
- Coding
- Direction
- Scheduling
- Seating arrangement
- Number series

## 2. Final Model

- **Base model:** Qwen3-1.7B
- **Parameters:** 1,720,574,976
- **Training dataset:** 50,000 competition examples
- **Fine-tuning method:** LoRA-based supervised fine-tuning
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

This is labelled development-set accuracy, not a competition leaderboard or hidden-test result.

## 4. Repository Structure

```text
small-brain-big-reasoning/
├── README.md
├── solve.py
├── requirements.txt
├── TECHNICAL_REPORT.md
└── training/
    ├── train_sft_checkpointed_recovered.py
    ├── train_config.json
    ├── log_history.jsonl
    └── run_summary.json
```

The inference script generates its output files in the specified output directory when executed.

## 5. Environment Setup

The project was developed and tested in a Kaggle GPU environment.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The recorded environment used:

- PyTorch 2.11.0+cu130
- Transformers 5.20.2
- PEFT 0.21.2
- CUDA-enabled GPU environment

Use compatible PyTorch and CUDA versions when reproducing the experiments.

## 6. Training Reproduction

The final model was trained for one epoch on 50,000 competition training examples using LoRA-based supervised fine-tuning.

Training configuration:

```bash
python training/train_sft_checkpointed_recovered.py \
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

**Training script note:** The supplied training script is reconstructed from the official starter-kit script and the documented checkpoint-saving modification. It is provided for transparency and reproducibility; it is not claimed to be a byte-for-byte copy of the original executed script. The recorded training configuration and logs are included in the `training/` directory.

## 7. Inference

Download the model files from the Kaggle dataset linked below and place the extracted files directly inside a local `weights/` directory.

The weights are provided in a flattened layout containing the base model and adapter files.

Run inference using the organiser-compatible command:

```bash
python solve.py \
  --input test_inputs.jsonl \
  --output-dir out/ \
  --weights-dir weights/
```

Expected output files:

```text
out/
├── predictions.csv
├── generations.jsonl
└── run_info.json
```

The inference script loads the Qwen3-1.7B base model and the final Experiment 5 LoRA adapter.

## 8. Model Weights and Integrity

The final model consists of the Qwen3-1.7B base model and the Experiment 5 50K LoRA adapter.

**Model weights download:**

[Kaggle - Small Brain, Big Reasoning Model Weights](https://www.kaggle.com/datasets/nivedithaaaaaaaac/small-brain-big-reasoning)

**Adapter SHA256:**

```text
da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5
```

The base model shard hashes were also recorded in the final submission integrity records.

For reproducibility, use the same base model and adapter files used for the reported evaluation.

## 9. Inference Verification

The final inference script was tested on 1,000 unlabelled development questions using one NVIDIA Tesla T4 GPU.

- **Runtime:** 916.2 seconds
- **Average generated tokens:** 165 per question
- **Non-empty predictions:** 1,000/1,000
- **Empty predictions:** 0
- **Official format validator:** VALID

This test verifies inference execution and output format. Since the questions were unlabelled, it does not establish accuracy on this dataset.

## 10. Hardware and Compute

Training and evaluation were performed using Kaggle GPU environments.

The final training run used one epoch over 50,000 examples and took approximately 10 hours.

The recorded training configuration, metrics, and logs are included in the `training/` directory.

## 11. Dataset and Model Disclosure

- **Base model:** Qwen3-1.7B.
- **Training data:** Official Small Brain, Big Reasoning competition starter-kit training dataset, using 50,000 examples.
- **Fine-tuning method:** LoRA-based supervised fine-tuning.
- **Additional external training datasets:** None.
- **Inference:** Uses the base model and trained LoRA adapter.

**Model weights and dataset files:**  
https://www.kaggle.com/datasets/nivedithaaaaaaaac/small-brain-big-reasoning

## 12. Limitations

The reported 72.00% is labelled development-set accuracy, not a competition leaderboard score or hidden-test result.

The unlabelled inference test has no gold answers, so its accuracy is unknown.

Performance varies across reasoning families, with calendar, coding, scheduling, and seating arrangement remaining challenging.

## 13. Technical Report

See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for the methodology, experiments, ablations, error analysis, compute usage, and model/data disclosure.

## 14. Team

**Project:** Small Brain, Big Reasoning  
**Event:** Innov-AI-tion 2027  
**Institution:** IIT Hyderabad
