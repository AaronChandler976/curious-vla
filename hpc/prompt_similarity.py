"""How close is the exploration instruction to the task instructions, for the frozen VLM backbone?

SmolVLA reads the instruction through SmolVLM2 (the first 16 of its text layers). If "explore the
scene" lands close to the task instructions in that space, exploration frames could pull the
policy's task conditioning toward exploration behaviour; if it is far, the instruction channel is
an unlikely route for the harm. This embeds every instruction with the frozen backbone (text only,
mean-pooled hidden states at layer 16, the depth SmolVLA keeps, and at the last layer) and writes
the cosine similarities.

  python hpc/prompt_similarity.py --out results/analysis_controls/prompt_similarity.csv
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--task-ids", default="0,1")
    p.add_argument("--layer", type=int, default=16, help="SmolVLA keeps this many text layers")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from libero.libero import benchmark
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    suite = benchmark.get_benchmark_dict()[args.suite]()
    train = [int(t) for t in args.task_ids.split(",")]
    tasks = {t: suite.get_task(t).language for t in range(suite.n_tasks)}
    prompts = {f"task{t}": tasks[t] for t in train}
    prompts.update({f"other_task{t}": tasks[t] for t in tasks if t not in train})
    prompts.update({"explore": "explore the scene", "empty": "",
                    "control_unrelated": "describe the weather today",
                    "control_generic": "move the robot arm"})

    # Reference: every instruction of the other LIBERO suites (~130 robot instructions, none of them
    # LIBERO-Object's). Embeddings are centred on their mean, and each probe's similarity to the
    # training tasks is reported as a percentile among these reference instructions.
    bench = benchmark.get_benchmark_dict()
    ref = sorted({bench[n]().get_task(i).language for n in ("libero_90", "libero_10", "libero_spatial", "libero_goal")
                  for i in range(bench[n]().n_tasks)} - set(tasks.values()))

    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForImageTextToText.from_pretrained(args.backbone, torch_dtype=torch.float32).eval()
    lm = model.model.text_model if hasattr(model.model, "text_model") else model.model

    def embed(text: str) -> dict[int, np.ndarray]:
        # SmolVLA appends a newline to the instruction before tokenizing it; do the same so that the
        # empty instruction still has one token.
        ids = tok(text + "\n", return_tensors="pt")
        with torch.no_grad():
            out = lm(**ids, output_hidden_states=True)
        hs = out.hidden_states
        return {L: hs[L][0].mean(0).numpy() for L in (args.layer, len(hs) - 1)}

    emb = {k: embed(v) for k, v in prompts.items()}
    layers = sorted(next(iter(emb.values())))
    # Mean-pooled hidden states of a transformer share a large common direction (raw cosines at
    # layer 16 are all above 0.99), so the comparison uses embeddings centred on the mean over all
    # prompts above; the raw cosines are kept in the CSV as cos_raw_L*.
    raw = emb
    ref_raw = [embed(t) for t in ref]
    mu = {L: np.mean([r[L] for r in ref_raw], 0) for L in layers}
    emb = {k: {L: raw[k][L] - mu[L] for L in layers} for k in raw}
    ref_emb = [{L: r[L] - mu[L] for L in layers} for r in ref_raw]
    rows = []
    for a, b in itertools.combinations(prompts, 2):
        row = {"a": a, "b": b}
        for L in layers:
            for name, e in (("cos", emb), ("cos_raw", raw)):
                x, y = e[a][L], e[b][L]
                row[f"{name}_L{L}"] = round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), 4)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summary: each probe prompt against the training tasks, next to how similar the tasks are to
    # each other and to the suite's other tasks.
    def cos(a, b, L):
        x, y = emb[a][L], emb[b][L]
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    summary = {"prompts": prompts, "layers": layers, "n_reference_instructions": len(ref)}
    for L in layers:
        tr = [f"task{t}" for t in train]
        others = [k for k in prompts if k.startswith("other_task")]
        s = {"train_task_vs_train_task": float(np.mean([cos(a, b, L) for a, b in itertools.combinations(tr, 2)])),
             "train_task_vs_other_tasks": float(np.mean([cos(a, b, L) for a in tr for b in others]))}
        def c(x, y):
            return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        ref_sims = np.array([np.mean([c(r[L], emb[t][L]) for t in tr]) for r in ref_emb])
        s["reference_vs_train_tasks_mean"] = float(ref_sims.mean())
        for probe in ("explore", "empty", "control_unrelated", "control_generic") + tuple(others):
            v = float(np.mean([cos(probe, t, L) for t in tr]))
            s[f"{probe}_vs_train_tasks"] = v
            s[f"{probe}_percentile_among_reference"] = float((ref_sims < v).mean() * 100)
        summary[f"layer_{L}"] = {k: round(v, 4) for k, v in s.items()}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("layer_")}, indent=2))


if __name__ == "__main__":
    main()
