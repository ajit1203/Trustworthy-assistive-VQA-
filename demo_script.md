# Demo Script — Scientific Image Captioning & Analysis Pipeline
**Deliverable 4.1 | 3–5 Minute Live Demo**

---

## SETUP BEFORE YOU START
Run this in terminal BEFORE presenting:
```bash
cd /Users/chanakyavasantha/Code/ajith_project
source venv/bin/activate
streamlit run app.py
```
Open browser to: http://localhost:8501

Also open **Finder** to: `/Users/chanakyavasantha/Code/ajith_project/data/val2017/`

---

## SPOKEN SCRIPT

---

### [0:00 – 0:30] Introduction
*Show the Streamlit app on screen.*

> "Hi everyone. Today I'm demoing our Scientific Image Captioning and Analysis Pipeline.
>
> The core problem we're solving is this: when researchers encounter scientific or real-world images, they need structured, grounded descriptions — not a chatbot rambling for three paragraphs.
>
> Our solution is a fine-tuned vision-language model — specifically, **Qwen2-VL 2B** — optimized with **LoRA adapters** trained on the **COCO 2017** dataset, running entirely locally on Apple Silicon using the **MLX framework**."

---

### [0:30 – 1:15] The Interface
*Point to the Streamlit UI.*

> "This is our Streamlit interface. At the top you'll see three controls:
>
> - A **toggle** to switch between the base model and our fine-tuned model.
> - A **Repetition Penalty** slider — if the model starts looping the same phrase, we raise this.
> - A **Temperature** slider — set to zero for fully deterministic output, or raise it for more creative variation.
>
> The layout is side-by-side: the image on the left, the generated description on the right."

---

### [1:15 – 2:30] Live Demo — Fine-tuned Model
*Upload image: `data/val2017/000000517069.jpg` (two women at a bus stop)*

> "Let me upload a test image from our COCO validation set — this is an image our model has never been trained on, so this is a genuine test of generalization.
>
> I'll make sure the **fine-tuned model toggle is ON**, temperature at zero."

*Click Generate Description. Wait for result.*

> "And here's what our fine-tuned model outputs:
> **'A woman sitting on a bench next to another woman at a bus stop.'**
>
> That's clean, accurate, and concise — exactly what a caption should be. The ground truth label is: *'Two women waiting at a bench next to a street.'* Very close match."

*Now upload `data/val2017/000000179765.jpg` (motorcycle on grass)*

> "Let's try another one — a motorcycle parked outside."

*Click Generate. Wait.*

> "Fine-tuned output: **'A motorcycle parked in a grassy area next to a white building.'** Ground truth: *'A black Honda motorcycle parked in front of a garage.'* Again — succinct, accurate, grounded."

---

### [2:30 – 3:15] The Contrast — Base vs Fine-tuned
*Toggle OFF the fine-tuned model. Use the same motorcycle image.*

> "Now let me show you why fine-tuning matters. I'll switch to the **base model** — same Qwen2-VL 2B weights, no LoRA adapters."

*Click Generate. Wait.*

> "Look at this output. The base model produces something like:
> *'The image shows a classic Honda motorcycle parked on a grassy area. The motorcycle is positioned facing the left side… Here are the details: 1. Motorcycle — the motorcycle is a Honda CB350, identifiable by the CB350 branding…'*
>
> It goes on for paragraph after paragraph. It's a chatbot answer, not a caption. It's verbose, lists things like a blog post, and gets things wrong — it even invents the model number 'CB350' which isn't visible in the image.
>
> Our fine-tuned model learned to produce **concise, factual descriptions** — because that's what COCO caption data looks like."

---

### [3:15 – 3:50] Confidence Fallback
*Upload a blurry or very dark image if available, or describe it verbally.*

> "We also built in a **confidence fallback** mechanism. If the image is blurry, out of focus, or otherwise corrupted, the model is instructed to output the word **'unanswerable'** rather than hallucinating a description.
>
> This is enforced through both the prompt design and a post-processing guardrail in the app — if the model produces phrases like 'hard to distinguish' or 'unclear', the UI catches that and forces an 'unanswerable' response."

---

### [3:50 – 4:30] Evaluation Results
*Switch to terminal or a slide showing the metrics table.*

> "Here's the quantitative result. We evaluated on 100 held-out images from COCO 2017.
>
> | Metric | Base Model | Fine-tuned |
> |--------|-----------|------------|
> | BLEU-4 | 2.37 | **25.72** |
> | ROUGE-L | 11.87 | **52.15** |
>
> BLEU-4 improved by **985%**. ROUGE-L improved by **339%**.
>
> BLEU measures n-gram overlap with ground truth captions — a BLEU-4 of 25 is considered competitive for image captioning. ROUGE-L measures the longest common subsequence, capturing structural similarity.
>
> These numbers show the model went from essentially random n-gram overlap to genuinely matching human captions."

---

### [4:30 – 5:00] Closing
> "To summarize: we took a 2-billion parameter vision-language model, fine-tuned it with LoRA on a consumer MacBook using the MLX framework, wrapped it in an interactive Streamlit app, and achieved near-competitive image captioning metrics — entirely offline, with no cloud dependency.
>
> The key contribution is showing that **domain-specific LoRA fine-tuning** can dramatically reshape a model's output style from verbose chatbot to concise scientific description — without the cost of full fine-tuning.
>
> Thank you."

---

## DEMO IMAGES TO HAVE READY

| File | What it shows |
|------|--------------|
| `data/val2017/000000517069.jpg` | Two women at bus stop — clean FT caption |
| `data/val2017/000000179765.jpg` | Motorcycle on grass — stark base vs FT contrast |
| `data/val2017/000000190236.jpg` | Cluttered office — good multi-object test |
| `data/val2017/000000182417.jpg` | Dessert plate — descriptive food image |

---

## CONTINGENCY NOTES

- **If model is slow on first load:** "The first inference takes 10–15 seconds to warm up the GPU cache — that's a one-time cost per session."
- **If you get a Metal/Stream GPU error:** Restart the Streamlit server. The model will reload.
- **If internet is down:** Everything runs fully offline. No issue.
- **If asked why Qwen2-VL and not a larger model:** "We chose the 2B model specifically for local Apple Silicon deployment. The LoRA adapter lets us get 7B-class task performance at 2B inference cost."
