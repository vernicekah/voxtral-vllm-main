import json
import os
import gradio as gr
from openai import OpenAI


# Reuse existing inference function (and prompt) from qwen3.py
from qwen3_ver2 import constrained_gen, text_prompt 


def make_client(vllm_endpt: str) -> OpenAI:
    openai_api_key = "EMPTY"
    openai_api_base = f"http://{vllm_endpt}/v1"
    return OpenAI(api_key=openai_api_key, base_url=openai_api_base)


def predict_intent(
    audio_path: str,
):
    if audio_path is None or not os.path.exists(audio_path):
        return {"error": "No audio file provided."}
    
    vllm_endpt = os.getenv("VLLM_ENDPT", "192.168.100.32:8000")
    model_name = os.getenv("MODEL_NAME", "Qwen3-Omni-30B-A3B-Instruct")

    client = make_client(vllm_endpt)

    try:
        resp = constrained_gen(audio_path, client, model_name)
        # resp should be dict like {"intent": "..."} or {"intent":"unknown","raw":...}
        # intent = resp.get("intent", "")
        # raw = resp.get("raw", "")
        # return resp, intent, raw


        # return resp.get("intent", "")
        return resp
    except Exception as e:
        return {"error": str(e)}, "", ""


def build_ui():
    with gr.Blocks(title="Qwen3 Audio Intent Classification") as demo:
        gr.Markdown("<h1 style='text-align: center;'>Qwen3-Omni-30B-A3B-Instruct</h1>")
        gr.Markdown("<h2 style='text-align: center;'>Audio → Intent Classification</h2>")
        
        # ---- AUDIO INPUT -----
        audio = gr.Audio(
            label="Upload audio (.wav)",
            sources=["upload", "microphone"],
            type="filepath",   # <-- gives us a real file path on disk
        )

        # ---- BUTTONS -----
        with gr.Row():
            run_btn = gr.Button("Run intent classification")
            clear_btn = gr.Button("Clear all")

        with gr.Row():
            # json_out = gr.JSON(label="Full JSON response")
            intent_out = gr.Textbox(label="Predicted intent", lines=2)
            # raw_out = gr.Textbox(label="Raw model output (if any)", lines=6)

        def clear_all():
            return None, ""

        run_btn.click(
            fn=predict_intent,
            inputs=[audio],
            outputs=[intent_out],
        )

        clear_btn.click(
            fn=clear_all,
            inputs=[],
            outputs=[audio, intent_out],
        )


    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=True,
    )
