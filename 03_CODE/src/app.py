import gradio as gr

from rag.rag_pipeline import answer_question_structured

LANGUAGE_MAP = {
    "Arabic (العربية)": "arabic",
    "English": "english",
    "French (Français)": "french",
}

EXAMPLES = [
    ["ما هي آيات الصبر في القرآن؟", "Arabic (العربية)"],
    ["ما هي آيات بر الوالدين؟", "Arabic (العربية)"],
    ["What does the Quran say about patience?", "English"],
    ["Que dit le Coran sur la miséricorde de Dieu ?", "French (Français)"],
    ["هل يجوز أخذ قرض ربوي من البنك؟", "Arabic (العربية)"],
    ["Who won the 2022 FIFA World Cup?", "English"],
]


def answer_question(question: str, language: str):
    if not question or not question.strip():
        return "Please enter a question.", ""

    selected_language = LANGUAGE_MAP[language]

    try:
        result = answer_question_structured(
            question=question,
            language=selected_language,
            top_k=5,
        )

        status_line = f"**Status:** `{result['status']}`"
        if result["refusal_type"]:
            status_line += f" (`{result['refusal_type']}`)"
        status_line += f" · **Latency:** {result['latency_ms']} ms\n\n"

        answer_md = status_line + result["answer"]

        if not result["citations"]:
            return answer_md, "_No verses cited (request refused)._"

        retrieved_blocks = []
        for cit in result["citations"]:
            label_key = "ar" if selected_language == "arabic" else ("fr" if selected_language == "french" else "en")
            title = cit["label"][label_key]
            block = (
                f"### [{cit['ref']}] {title}\n"
                f"**Relevance Score:** {cit['score']:.4f} · *Tanzil Verified*\n\n"
                f"<div dir='rtl' style='font-size:1.25em; line-height:1.9'>{cit['arabic']}</div>\n\n"
                f"**EN:** {cit['translation']['en']}\n\n"
                f"**FR:** {cit['translation']['fr']}\n\n"
                "---"
            )
            retrieved_blocks.append(block)

        return answer_md, "\n\n".join(retrieved_blocks)

    except Exception as error:
        return f"An error occurred: {error}", ""


with gr.Blocks(title="Multilingual Quran QA") as demo:
    gr.Markdown(
        """
        # 📖 Multilingual Quran Question Answering System

        Ask questions about the Quran in **Arabic**, **English**, or **French**.
        Answers are strictly grounded in retrieved Quran verses with verified `[surah:ayah]` citations — no interpretation, no fatwa.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            language = gr.Dropdown(
                choices=list(LANGUAGE_MAP.keys()),
                value="Arabic (العربية)",
                label="Language",
            )
            question = gr.Textbox(
                label="Your Question",
                placeholder="ما هي آيات الصبر في القرآن؟ / What does the Quran say about patience?",
                lines=3,
            )
            ask_button = gr.Button("Ask Question", variant="primary")
            answer = gr.Markdown(label="Grounded Answer")

        with gr.Column(scale=1):
            retrieved_verses = gr.Markdown(label="Cited Quran Verses (Side-by-Side)")

    gr.Examples(examples=EXAMPLES, inputs=[question, language])

    ask_button.click(
        fn=answer_question,
        inputs=[question, language],
        outputs=[answer, retrieved_verses],
    )

    gr.Markdown(
        """
        ---
        **Technology:** BGE-M3 (Dense + Normalized Arabic Sparse + Light-Stemmed BM25 RRF) · ChromaDB · LangChain · Qwen2.5 3B
        """
    )


if __name__ == "__main__":
    demo.launch()
