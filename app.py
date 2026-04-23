import gradio as gr

from rag_pipeline import RAGPipeline

pipeline = RAGPipeline()


def ingest_fn(files):
    if not files:
        return "No files selected. Please upload at least one PDF."
    file_paths = [f.name for f in files]
    return pipeline.ingest(file_paths)


def chat_fn(message, history):
    if not pipeline.is_ready():
        return "Please upload and ingest PDF(s) before asking questions."
    answer, sources = pipeline.query(message)
    source_line = f"\n\n**Sources:** {', '.join(sources)}" if sources else ""
    return f"{answer}{source_line}"


def evaluate_fn(question, ground_truth):
    if not pipeline.is_ready():
        return "Please ingest PDFs before running evaluation.", ""
    if not question.strip():
        return "Please enter a question to evaluate.", ""
    try:
        results = pipeline.evaluate_rag(question, ground_truth)
    except Exception as e:
        return f"Evaluation error: {e}", ""

    answer = results.pop("answer")
    metric_lines = "\n".join(
        f"**{k.replace('_', ' ').title()}**: {v:.4f}  {'🟢' if v >= 0.7 else '🟡' if v >= 0.4 else '🔴'}"
        for k, v in results.items()
    )
    return answer, metric_lines


with gr.Blocks(title="PDF RAG — Gemma (llama.cpp)") as demo:
    gr.Markdown("# PDF RAG with Gemma\nUpload PDFs on the left, then ask questions on the right.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Documents")
            pdf_input = gr.File(
                label="Upload PDFs",
                file_types=[".pdf"],
                file_count="multiple",
            )
            ingest_btn = gr.Button("Ingest PDFs", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False, lines=2)
            ingest_btn.click(fn=ingest_fn, inputs=[pdf_input], outputs=[status_box])

        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("Chat"):
                    gr.ChatInterface(fn=chat_fn)

                with gr.Tab("Evaluate (RAGAS)"):
                    gr.Markdown(
                        "Run RAGAS metrics against a single question. "
                        "**Ground truth** is optional — omit it to skip *Context Recall*."
                    )
                    eval_question = gr.Textbox(label="Question", lines=2, placeholder="Ask something from your PDFs…")
                    eval_ground_truth = gr.Textbox(
                        label="Ground Truth Answer (optional)",
                        lines=2,
                        placeholder="Expected answer — enables Context Recall scoring",
                    )
                    eval_btn = gr.Button("Run Evaluation", variant="primary")
                    eval_answer = gr.Textbox(label="Generated Answer", lines=4, interactive=False)
                    eval_metrics = gr.Markdown(label="RAGAS Metrics")
                    eval_btn.click(
                        fn=evaluate_fn,
                        inputs=[eval_question, eval_ground_truth],
                        outputs=[eval_answer, eval_metrics],
                    )

demo.launch()
