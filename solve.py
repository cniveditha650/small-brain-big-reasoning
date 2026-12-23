%%writefile solve.py
import argparse, json, csv, os, re, hashlib, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def get_text(row):
    for k in ("puzzle", "question", "prompt", "input", "text"):
        if k in row:
            return row[k]
    raise KeyError(f"no puzzle field in {list(row)}")

def build_prompt(tok, text):
    marker = "Answer with just the name."
    if marker in text:
        text = text.replace(marker, "Explain briefly, then finish with a final line: ANSWER: <name>")
    else:
        text = text + "\nExplain briefly, then finish with a final line: ANSWER: <answer>"
    msgs = [{"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def extract(gen):
    m = re.findall(r"ANSWER:\s*(.+)", gen)
    return m[-1].strip() if m else ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input) as f:
        rows = [json.loads(l) for l in f if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.weights_dir)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.weights_dir, dtype=torch.float16, device_map="cuda:0")
    model.eval()

    t0, gens, B = time.time(), [], 8
    for i in range(0, len(rows), B):
        batch = rows[i:i + B]
        prompts = [build_prompt(tok, get_text(r)) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=1024, do_sample=False)
        for j, r in enumerate(batch):
            new = out[j][enc["input_ids"].shape[1]:]
            gens.append({
                "id": r.get("id", i + j),
                "generation": tok.decode(new, skip_special_tokens=True),
                "num_tokens": int((new != tok.pad_token_id).sum()),
            })

    with open(os.path.join(args.output_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for g in gens:
            w.writerow([g["id"], extract(g["generation"])])
    with open(os.path.join(args.output_dir, "generations.jsonl"), "w") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")

    hashes = {fn: sha256(os.path.join(args.weights_dir, fn))
              for fn in sorted(os.listdir(args.weights_dir)) if fn.endswith(".safetensors")}
    info = {"parameter_count": sum(p.numel() for p in model.parameters()),
            "weight_hashes": hashes, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.output_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)

if __name__ == "__main__":
    main()
