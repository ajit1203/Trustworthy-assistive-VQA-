"""
Pure-Python evaluation using sacrebleu + rouge-score.
No Java required. Computes BLEU-1..4 and ROUGE-L comparing
model captions against COCO ground-truth captions.
"""
import json, os
import sacrebleu
from rouge_score import rouge_scorer


def load_gt(ann_file, image_ids):
    """Return {image_id: [caption, ...]} for the given image IDs."""
    with open(ann_file) as f:
        data = json.load(f)
    gt = {}
    for ann in data["annotations"]:
        iid = ann["image_id"]
        if iid in image_ids:
            gt.setdefault(iid, []).append(ann["caption"])
    return gt


def evaluate(pred_file, ann_file):
    if not os.path.exists(pred_file):
        print(f"  [skip] {pred_file} not found.")
        return {}

    with open(pred_file) as f:
        preds = json.load(f)

    image_ids = {p["image_id"] for p in preds}
    gt = load_gt(ann_file, image_ids)

    hyps, refs = [], []
    for p in preds:
        iid = p["image_id"]
        if iid not in gt:
            continue
        hyps.append(p["caption"])
        # sacrebleu expects list-of-lists for multiple references
        refs.append(gt[iid])

    if not hyps:
        print("  No matching image IDs between predictions and annotations.")
        return {}

    # BLEU — sacrebleu handles multi-reference automatically
    bleu = sacrebleu.corpus_bleu(hyps, list(zip(*refs)))

    # ROUGE-L — average over samples
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rl_scores = []
    for hyp, ref_list in zip(hyps, refs):
        # Take best ROUGE-L across references
        best = max(scorer.score(ref, hyp)["rougeL"].fmeasure for ref in ref_list)
        rl_scores.append(best)
    avg_rougel = sum(rl_scores) / len(rl_scores)

    metrics = {
        "BLEU-1": bleu.precisions[0],
        "BLEU-2": bleu.precisions[1],
        "BLEU-3": bleu.precisions[2],
        "BLEU-4": bleu.score,
        "ROUGE-L": avg_rougel * 100,
    }
    return metrics


def save_comparison(base, ft, out_dir="manuscript_draft"):
    os.makedirs(out_dir, exist_ok=True)

    table_path = os.path.join(out_dir, "results_table.md")
    with open(table_path, "w") as f:
        f.write("# Model Performance: Base vs. Fine-tuned Qwen2-VL\n\n")
        f.write("| Metric | Base | Fine-tuned | Δ | Δ% |\n")
        f.write("|--------|------|-----------|---|----|\n")
        for metric in base:
            b = base[metric]
            t = ft.get(metric, 0)
            d = t - b
            pct = (d / b * 100) if b else 0
            f.write(f"| {metric} | {b:.2f} | {t:.2f} | {d:+.2f} | {pct:+.1f}% |\n")
        f.write("\n*Evaluated on 100 COCO 2017 validation images.*\n")

    json.dump({"base": base, "finetuned": ft},
              open("results/metrics.json", "w"), indent=2)
    print(f"\nResults table → {table_path}")


if __name__ == "__main__":
    ANN = "data/annotations/captions_val2017.json"

    print("=== Base Model ===")
    base = evaluate("results/predictions_base.json", ANN)
    for k, v in base.items():
        print(f"  {k}: {v:.2f}")

    print("\n=== Fine-tuned Model ===")
    ft = evaluate("results/predictions_finetuned.json", ANN)
    for k, v in ft.items():
        print(f"  {k}: {v:.2f}")

    if base and ft:
        save_comparison(base, ft)
