import time
import gradio as gr
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_REPO = "Ziyobek/arxiv-classifier"
MAX_LEN = 256

CATEGORY_COLOR = {
    "Computer Science":       "#3B82F6",
    "Mathematics":            "#8B5CF6",
    "Physics":                "#10B981",
    "Astrophysics":           "#06B6D4",
    "Condensed Matter":       "#F59E0B",
    "Quantum Physics":        "#A78BFA",
    "High Energy Physics":    "#EF4444",
    "General Relativity":     "#14B8A6",
    "Nonlinear Sciences":     "#F97316",
    "Nuclear Physics":        "#E11D48",
    "Quantitative Biology":   "#22C55E",
    "Quantitative Finance":   "#0EA5E9",
    "Statistics":             "#D946EF",
    "Electrical Engineering": "#D97706",
    "Economics":              "#0D9488",
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
model.eval()


def make_result_html(results: list, mode: str, elapsed: float) -> str:
    top_cat, top_prob = results[0]
    top_color = CATEGORY_COLOR.get(top_cat, "#3B82F6")

    banner = f"""
    <div class="top-banner" style="
        background: linear-gradient(135deg, {top_color}12 0%, {top_color}06 100%);
        border: 1px solid {top_color}30;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 24px;
    ">
        <p style="margin:0 0 2px;font-size:11px;font-weight:600;letter-spacing:.7px;
                  text-transform:uppercase;color:{top_color}90;">Основная категория</p>
        <p style="margin:0 0 4px;font-size:22px;font-weight:700;color:{top_color};line-height:1.2;">{top_cat}</p>
        <p style="margin:0;font-size:13px;color:#6B7280;">уверенность {top_prob*100:.1f}%</p>
    </div>"""

    rows = ""
    for cat, prob in results:
        color = CATEGORY_COLOR.get(cat, "#6B7280")
        pct = prob * 100
        w = max(pct, 0.8)
        rows += f"""
        <div style="display:grid;grid-template-columns:1fr 48px;align-items:center;
                    gap:12px;padding:8px 0;border-bottom:1px solid #F3F4F6;">
            <div>
                <p style="margin:0 0 6px;font-size:13px;font-weight:500;color:#111827;">{cat}</p>
                <div style="height:4px;background:#F3F4F6;border-radius:2px;">
                    <div style="width:{w:.1f}%;height:100%;background:{color};border-radius:2px;"></div>
                </div>
            </div>
            <p style="margin:0;font-size:13px;font-weight:600;color:{color};text-align:right;">{pct:.1f}%</p>
        </div>"""

    meta = f"""
    <div style="display:flex;gap:20px;margin-top:16px;padding-top:12px;border-top:1px solid #F3F4F6;">
        <span style="font-size:11px;color:#9CA3AF;">Режим: <b style="color:#6B7280;">{mode}</b></span>
        <span style="font-size:11px;color:#9CA3AF;">Время: <b style="color:#6B7280;">{elapsed:.2f} с</b></span>
        <span style="font-size:11px;color:#9CA3AF;">Категорий: <b style="color:#6B7280;">{len(results)}</b></span>
    </div>"""

    return f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Inter','Segoe UI',sans-serif;
                max-width:600px;color:#111827;">
        {banner}{rows}{meta}
    </div>"""


def classify(title: str, abstract: str) -> str:
    title = (title or "").strip()
    abstract = (abstract or "").strip()

    if not title:
        return """
        <p style="font-family:-apple-system,'Inter',sans-serif;font-size:14px;color:#6B7280;
                  padding:12px 16px;background:#F9FAFB;border-radius:8px;border:1px solid #E5E7EB;margin:0;">
            Введите название статьи, чтобы увидеть результат.
        </p>"""

    text = f"[TITLE] {title} [ABSTRACT] {abstract}" if abstract else f"[TITLE] {title}"

    t0 = time.time()
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding="max_length", max_length=MAX_LEN)
    with torch.no_grad():
        logits = model(**inputs).logits
    elapsed = time.time() - t0

    probs = F.softmax(logits, dim=-1).squeeze()
    id2label = model.config.id2label
    sorted_idx = probs.argsort(descending=True).tolist()

    results, cumulative = [], 0.0
    for idx in sorted_idx:
        prob = probs[idx].item()
        results.append((id2label[idx], prob))
        cumulative += prob
        if cumulative >= 0.95:
            break

    mode = "название + аннотация" if abstract else "только название"
    return make_result_html(results, mode, elapsed)


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

body { background: #FAFAFA; }

.gradio-container {
    max-width: 680px !important;
    margin: 0 auto !important;
    padding: 40px 24px !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}

/* Header */
.app-header { margin-bottom: 28px; }
.app-header h1 {
    font-size: 20px;
    font-weight: 700;
    color: #111827;
    margin: 0 0 4px;
    letter-spacing: -0.3px;
}
.app-header p {
    font-size: 14px;
    color: #6B7280;
    margin: 0;
}

/* Inputs */
.gr-form { gap: 12px !important; }

label > span:first-child {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    text-transform: uppercase !important;
    letter-spacing: .5px !important;
    margin-bottom: 6px !important;
}

textarea, input[type="text"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    color: #111827 !important;
    background: #fff !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    transition: border-color .15s, box-shadow .15s !important;
    resize: none !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,.12) !important;
    outline: none !important;
}

/* Button */
button#classify-btn {
    background: #111827 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    height: 40px !important;
    letter-spacing: .1px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,.15) !important;
    transition: background .15s !important;
    cursor: pointer !important;
}
button#classify-btn:hover { background: #1F2937 !important; }

/* Examples */
.examples-holder { margin-top: 4px !important; }
.examples-holder table td {
    font-size: 13px !important;
    color: #374151 !important;
    padding: 6px 10px !important;
}

/* Output area */
.output-html { margin-top: 4px !important; }

footer, .footer { display: none !important; }
"""

with gr.Blocks(title="ArXiv Classifier", css=CSS) as demo:

    gr.HTML("""
    <div class="app-header">
        <h1>ArXiv Article Classifier</h1>
        <p>Классифицирует научную статью по названию и аннотации · SciBERT · 88.7% accuracy</p>
    </div>
    """)

    title_input = gr.Textbox(
        label="Название статьи",
        placeholder="например: Attention Is All You Need",
        lines=1,
    )
    abstract_input = gr.Textbox(
        label="Аннотация (необязательно)",
        placeholder="Вставьте abstract для более точной классификации...",
        lines=5,
    )
    classify_btn = gr.Button("Classify →", elem_id="classify-btn")
    output = gr.HTML(elem_classes=["output-html"])

    gr.Examples(
        label="Примеры",
        examples=[
            ["Attention Is All You Need",
             "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms."],
            ["Deep Residual Learning for Image Recognition", ""],
            ["Gravitational Waves from Binary Black Hole Mergers",
             "We report the observation of gravitational waves from the merger of two black holes."],
            ["Option Pricing under Stochastic Volatility",
             "We derive a closed-form solution for the price of a European call option."],
        ],
        inputs=[title_input, abstract_input],
    )

    classify_btn.click(fn=classify, inputs=[title_input, abstract_input], outputs=output)

if __name__ == "__main__":
    demo.launch()
