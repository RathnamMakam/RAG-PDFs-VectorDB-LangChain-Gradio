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
            gr.Markdown("### Chat")
            gr.ChatInterface(fn=chat_fn)

demo.launch()
