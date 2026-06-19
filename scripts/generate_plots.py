"""
Generates a bar chart comparing Base vs. Fine-tuned LLaVA metrics
and saves qualitative examples in HTML for the manuscript.
"""
import json
import os
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics(metrics_file="results/metrics.json",
                 output_dir="manuscript_draft"):
    os.makedirs(output_dir, exist_ok=True)

    with open(metrics_file) as f:
        data = json.load(f)

    base = data["base"]
    ft   = data["finetuned"]

    labels = list(base.keys())
    base_vals = [base[m] for m in labels]
    ft_vals   = [ft[m]   for m in labels]

    x = range(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - w/2 for i in x], base_vals, w, label="Base LLaVA",
           color="#6fa8dc")
    ax.bar([i + w/2 for i in x], ft_vals,   w, label="Fine-tuned LLaVA",
           color="#e06c75")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Base vs. Fine-tuned LLaVA — COCO Captioning Metrics", fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()

    out_path = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(out_path, dpi=150)
    print(f"Plot saved → {out_path}")


def build_qualitative_report(base_file="results/predictions_base.json",
                              ft_file="results/predictions_finetuned.json",
                              output_dir="manuscript_draft",
                              n=10):
    """Create an HTML page showing side-by-side image + captions."""
    os.makedirs(output_dir, exist_ok=True)

    with open(base_file) as f:
        base_preds = {p["image_id"]: p for p in json.load(f)}
    with open(ft_file) as f:
        ft_preds   = {p["image_id"]: p for p in json.load(f)}

    common_ids = list(set(base_preds) & set(ft_preds))[:n]

    rows = []
    for img_id in common_ids:
        b = base_preds[img_id]
        t = ft_preds[img_id]
        img_rel = f"../data/val2017/{img_id:012d}.jpg"
        rows.append({
            "image_id": img_id,
            "image_path": img_rel,
            "ground_truth": b.get("ground_truth", "N/A"),
            "base_caption": b["caption"],
            "ft_caption": t["caption"],
        })

    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Qualitative Results: Base vs Fine-tuned LLaVA</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 1100px; margin: 2em auto; }
    h1 { color: #333; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 2em; }
    th { background: #2c3e50; color: #fff; padding: 10px; }
    td { border: 1px solid #ddd; padding: 10px; vertical-align: top; }
    td img { max-width: 200px; border-radius: 4px; }
    .gt { color: #27ae60; font-style: italic; }
    .base { color: #2980b9; }
    .ft   { color: #c0392b; font-weight: bold; }
  </style>
</head>
<body>
<h1>Qualitative Results: Base vs. Fine-tuned LLaVA</h1>
<table>
  <tr>
    <th>Image</th>
    <th>Ground Truth</th>
    <th>Base LLaVA</th>
    <th>Fine-tuned LLaVA</th>
  </tr>
"""
    for r in rows:
        html += f"""  <tr>
    <td><img src="{r['image_path']}" alt="img {r['image_id']}"><br><small>ID {r['image_id']}</small></td>
    <td class="gt">{r['ground_truth']}</td>
    <td class="base">{r['base_caption']}</td>
    <td class="ft">{r['ft_caption']}</td>
  </tr>
"""
    html += "</table>\n</body>\n</html>\n"

    out_path = os.path.join(output_dir, "qualitative_results.html")
    with open(out_path, "w") as f:
        f.write(html)
    print(f"Qualitative report saved → {out_path}")


if __name__ == "__main__":
    if os.path.exists("results/metrics.json"):
        plot_metrics()
    else:
        print("No metrics.json found. Run evaluate_metrics.py first.")

    if (os.path.exists("results/predictions_base.json") and
            os.path.exists("results/predictions_finetuned.json")):
        build_qualitative_report()
    else:
        print("Prediction files not found. Run inference.py first.")
