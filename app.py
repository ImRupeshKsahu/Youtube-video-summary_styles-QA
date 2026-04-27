import gradio as gr

from src.config import ConfigError, load_config
from src.service import VideoAssistantService


def build_interface(service: VideoAssistantService) -> gr.Blocks:
    with gr.Blocks(title="YouTube Video Summary and Q&A") as interface:
        gr.Markdown("## YouTube Video Summary and Q&A")

        with gr.Row():
            video_url = gr.Textbox(
                label="YouTube Video URL",
                placeholder="Paste a YouTube watch, share, or shorts URL",
                scale=4,
            )
            model_name = gr.Dropdown(
                choices=service.available_models,
                value=service.default_model,
                label="DeepSeek Model",
                scale=1,
            )

        with gr.Tabs():
            with gr.Tab("Summary"):
                summary_style = gr.Dropdown(
                    choices=[
                        "Concise",
                        "Detailed",
                        "Bullet Points",
                        "Key Takeaways",
                        "Chapter Outline",
                    ],
                    value="Concise",
                    label="Summary Style",
                )
                summarize_button = gr.Button("Summarize Video", variant="primary")
                summary_output = gr.Textbox(label="Summary", lines=10)

            with gr.Tab("Q&A"):
                question_input = gr.Textbox(
                    label="Question About the Video",
                    placeholder="Ask something specific about the video",
                    lines=3,
                )
                question_button = gr.Button("Ask a Question", variant="primary")
                answer_output = gr.Textbox(label="Answer", lines=8)
                sources_output = gr.Textbox(label="Evidence Moments", lines=8)

        status_output = gr.Textbox(label="Status", interactive=False)

        summarize_button.click(
            fn=service.summarize_video,
            inputs=[video_url, model_name, summary_style],
            outputs=[summary_output, status_output],
        )
        question_button.click(
            fn=service.answer_question,
            inputs=[video_url, question_input, model_name],
            outputs=[answer_output, sources_output, status_output],
        )
        question_input.submit(
            fn=service.answer_question,
            inputs=[video_url, question_input, model_name],
            outputs=[answer_output, sources_output, status_output],
        )

    return interface


def main() -> None:
    config = load_config()
    service = VideoAssistantService(config)
    interface = build_interface(service)
    interface.launch(server_name=config.server_host, server_port=config.server_port)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as error:
        raise SystemExit(str(error)) from error
