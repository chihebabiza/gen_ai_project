
import gradio as gr

from rag.rag_pipeline import (
    retrieve_verses,
    build_context,
    generate_answer,
    check_relevance,
    FALLBACK_MESSAGES
)


def answer_question(question, language):

    if not question or not question.strip():
        return "Please enter a question.", ""

    language_map = {
        "English": "english",
        "French": "french"
    }

    selected_language = language_map[language]

    try:
        # 1. Retrieve Quran verses
        verses = retrieve_verses(
            question=question,
            language=selected_language,
            top_k=5
        )

        if not verses:
            return FALLBACK_MESSAGES[selected_language], ""

        # 2. Build Quran context
        context = build_context(verses)

        # 3. Check relevance
        relevant = check_relevance(question, context)

        if not relevant:
            return FALLBACK_MESSAGES[selected_language], ""

        # 4. Generate grounded answer
        answer = generate_answer(
            question=question,
            context=context,
            language=selected_language,
            verses=verses
        )

        # 5. Display retrieved verses
        retrieved_text = ""

        for verse in verses:
            reference = (
                f"{verse['surah_id']}:{verse['ayah_id']}"
            )

            retrieved_text += (
                f"**Reference: {reference}**\n\n"
                f"{verse['text']}\n\n"
                f"Distance: {verse['distance']:.4f}\n\n"
                "---\n\n"
            )

        return answer, retrieved_text

    except Exception as error:
        return f"An error occurred: {error}", ""


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(title="Multilingual Quran QA") as demo:

    gr.Markdown(
        """
        # 📖 Multilingual Quran Question Answering System

        Ask questions about the Quran in English or French.

        Answers are generated using retrieved Quran verses.
        """
    )

    language = gr.Dropdown(
        choices=["English", "French"],
        value="English",
        label="Select Language"
    )

    question = gr.Textbox(
        label="Your Question",
        placeholder="What does the Quran say about patience?",
        lines=2
    )

    ask_button = gr.Button("Ask Question", variant="primary")

    answer = gr.Textbox(
        label="Generated Answer",
        lines=5,
        interactive=False
    )

    retrieved_verses = gr.Markdown(
        label="Retrieved Quran Verses"
    )

    ask_button.click(
        fn=answer_question,
        inputs=[question, language],
        outputs=[answer, retrieved_verses]
    )

    gr.Markdown(
        """
        ---
        **Technology:** BGE-M3 · ChromaDB · LangChain · Qwen2.5 3B
        """
    )


if __name__ == "__main__":
    demo.launch()
