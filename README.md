# Small Brain, Big Reasoning

**IIT Hyderabad Innov-AI-tion 2027 — Small Brain, Big Reasoning**

## 1. Project Overview

This project fine-tunes Qwen3-1.7B using Low-Rank Adaptation (LoRA) for logical reasoning and structured puzzle-solving tasks.

The objective is to develop a compact language model capable of solving arithmetic, blood relations, calendar, coding, direction, scheduling, seating arrangement and number-series problems.

## 2. Final Model

- **Base model:** Qwen3-1.7B
- **Parameters:** 1,720,574,976
- **Fine-tuning:** LoRA Supervised Fine-Tuning (SFT)
- **Training examples:** 50,000
- **Epochs:** 1
- **LoRA rank:** 8
- **Learning rate:** 0.0002
- **Maximum sequence length:** 1024
- **Micro batch size:** 1
- **Gradient accumulation:** 16
- **Inference mode:** Non-thinking mode

## 3. Evaluation Results

Final labelled development-set accuracy:

**72.00% (720/1000)**

| Problem family | Accuracy |
|---|---:|
| Arithmetic | 87.2% |
| Blood Relations | 88.0% |
| Calendar | 56.8% |
| Coding | 52.8% |
| Direction | 98.4% |
| Scheduling | 55.2% |
| Seating | 56.8% |
| Number Series | 80.8% |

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

## 5. Installation

Python and the required PyTorch, Transformers and PEFT packages are needed.

Install dependencies:

```bash
pip install -r requirements.txt
```

Download or obtain access to the base Qwen3-1.7B model and the final 50K LoRA adapter.

Place the model files in the required weights directory.

## 6. Training Reproduction

The final model was trained using the official starter-kit training script with checkpoint-saving modifications.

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

Checkpoint saving was configured every 100 steps, retaining at most two checkpoints.

See the `training/` and `logs/` directories for the recovered training script and recorded training information.

## 7. Inference

Run the model using the organiser-compatible command:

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

The inference script uses the base model and the trained LoRA adapter.

## 8. Model Weights and Integrity

The final model consists of the Qwen3-1.7B base model and the Experiment 5 50K LoRA adapter.

- **Adapter SHA256:** `da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5`
- **Base model:** Qwen3-1.7B
- **Weights download:** To be added.
- **Base model shard hashes:** See the final submission integrity records.

## 9. Validation

The final inference script was tested on 1,000 unlabelled development questions using one NVIDIA Tesla T4 GPU.

- Questions processed: 1,000
- Non-empty predictions: 1,000
- Empty predictions: 0
- Mean generated tokens per puzzle: 165
- Runtime: approximately 916 seconds
- Official starter-kit validator: VALID

This test verifies inference execution and output formatting. It does not represent accuracy on the unlabelled dataset.

## 10. Hardware and Software

Training and evaluation were performed in Kaggle environments.

- GPU: NVIDIA Tesla T4
- Framework: PyTorch
- Transformers
- PEFT
- CUDA-enabled environment

Recorded environment versions and training details are provided in the logs.

## 11. Data and Model Disclosure

- Base model: Qwen3-1.7B.
- Training data: Official Small Brain, Big Reasoning starter-kit training dataset, using 50,000 examples.
- Fine-tuning: LoRA-based supervised fine-tuning.
- No external solver or tool-based reasoning is used during inference.

Dataset access and model-weight download references will be provided separately.

## 12. Team

Project: Small Brain, Big Reasoning  
Event: Innov-AI-tion 2027, IIT Hyderabad

