import gradio as gr
import traceback
from agents import OrchestratorAgent

orchestrator = OrchestratorAgent()


def clean_text(value):
    """
    Cleans LLM/AG2 output so raw list/dict format does not appear in chat.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, dict):
        if "content" in value:
            return clean_text(value["content"])
        if "text" in value:
            return clean_text(value["text"])
        return str(value).strip()

    if isinstance(value, list):
        parts = []

        for item in value:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(clean_text(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(clean_text(item))

        return " ".join(parts).strip()

    return str(value).strip()


def convert_chat_history_for_agents(chat_history):
    """
    Converts Gradio chat history into agent-compatible history.
    """

    agent_history = []

    if chat_history is None:
        return agent_history

    for msg in chat_history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            agent_history.append({
                "role": msg["role"],
                "content": clean_text(msg["content"])
            })

        elif isinstance(msg, (list, tuple)) and len(msg) == 2:
            user_msg, bot_msg = msg

            if user_msg:
                agent_history.append({
                    "role": "user",
                    "content": clean_text(user_msg)
                })

            if bot_msg:
                agent_history.append({
                    "role": "assistant",
                    "content": clean_text(bot_msg)
                })

    return agent_history


def analyze_image(image, user_text, chat_history):
    try:
        if chat_history is None:
            chat_history = []

        user_message = clean_text(user_text)

        if user_message == "":
            user_message = "Please analyze this image."

        agent_history = convert_chat_history_for_agents(chat_history)

        result = orchestrator.run(
            image,
            user_message,
            agent_history
        )

        bot_reply = clean_text(result["reply"])
        overlay = result["overlay"]

        chat_history.append({
            "role": "user",
            "content": user_message
        })

        chat_history.append({
            "role": "assistant",
            "content": bot_reply
        })

        return chat_history, overlay, ""

    except Exception as e:
        err = f"System error: {str(e)}\n\n{traceback.format_exc()}"

        if chat_history is None:
            chat_history = []

        chat_history.append({
            "role": "assistant",
            "content": err
        })

        return chat_history, None, ""


def clear_all():
    return None, "", [], None


custom_css = """
html, body {
    overflow: hidden !important;
}

body {
    background: linear-gradient(135deg, #14345b 0%, #1c5d91 48%, #0f2748 100%) !important;
}

footer {
    display: none !important;
}

/* Make the whole Gradio app wider */
.gradio-container {
    width: 94vw !important;
    max-width: 1500px !important;
    height: 100vh !important;
    margin: 0 auto !important;
    padding: 10px 14px !important;
    background: transparent !important;
    overflow: hidden !important;
}

/* Some Gradio versions add an inner max-width. This removes that compression. */
.gradio-container .contain,
.gradio-container .main,
.gradio-container main {
    max-width: none !important;
    width: 100% !important;
}

/* Header */
#header_box {
    height: 86px;
    width: 100%;
    background: linear-gradient(135deg, #ffffff 0%, #eaf8ff 100%);
    border-radius: 24px;
    padding: 14px 26px;
    margin-bottom: 12px;
    box-shadow: 0 14px 34px rgba(0,0,0,0.20);
    border: 1px solid rgba(255,255,255,0.75);
    display: flex;
    align-items: center;
    justify-content: center;
}

#header_inner {
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 16px;
}

#bot_icon {
    width: 58px;
    height: 58px;
    border-radius: 18px;
    background: linear-gradient(135deg, #5bb8ff, #7ee7e1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 31px;
    box-shadow: 0 10px 22px rgba(91,184,255,0.35);
    flex-shrink: 0;
}

#main_title {
    font-size: 31px;
    font-weight: 900;
    color: #10233d;
    line-height: 1.1;
    white-space: nowrap;
}

#subtitle {
    color: #5f7086;
    font-size: 13px;
    margin-top: 4px;
}

/* Cards */
.card {
    height: calc(100vh - 122px) !important;
    background: rgba(255,255,255,0.97) !important;
    border: 1px solid rgba(255,255,255,0.75) !important;
    border-radius: 24px !important;
    padding: 16px !important;
    box-shadow: 0 16px 36px rgba(0,0,0,0.18) !important;
    overflow: hidden !important;
}

.left_card {
    background: linear-gradient(180deg, #ffffff 0%, #effaff 100%) !important;
}

.right_card {
    background: linear-gradient(180deg, #ffffff 0%, #f7fcff 100%) !important;
}

.section_header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 9px;
}

.section_icon {
    width: 34px;
    height: 34px;
    border-radius: 12px;
    background: linear-gradient(135deg, #e0f6ff, #dcfbf6);
    border: 1px solid #c9eefb;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 17px;
    flex-shrink: 0;
}

.section_title {
    font-size: 17px;
    font-weight: 900;
    color: #11243d;
}

.section_desc {
    font-size: 12px;
    color: #61738a;
    margin-top: 1px;
}

.feature_chip {
    display: inline-block;
    background: #e9f5ff;
    color: #1d5f9b;
    border: 1px solid #cbe7ff;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 800;
    margin-right: 5px;
    margin-bottom: 7px;
}

button {
    border-radius: 14px !important;
    font-weight: 800 !important;
    min-height: 40px !important;
}

#analyze_btn {
    background: linear-gradient(135deg, #2f83d5, #59c8df) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 8px 18px rgba(47,131,213,0.28) !important;
}

#clear_btn {
    background: white !important;
    color: #18385f !important;
    border: 1px solid #d8e8f8 !important;
}

textarea, input {
    border-radius: 14px !important;
}

label {
    font-size: 12px !important;
}

/* Keep things tidy */
#question_block {
    margin-top: 10px;
}

@media (max-width: 1000px) {
    html, body {
        overflow: auto !important;
    }

    .gradio-container {
        width: 100% !important;
        height: auto !important;
        overflow: visible !important;
    }

    .card {
        height: auto !important;
    }

    #header_box {
        height: auto;
    }

    #header_inner {
        flex-direction: column;
        text-align: center;
    }

    #main_title {
        white-space: normal;
        font-size: 26px;
    }
}
"""


with gr.Blocks(
    title="Multi-Agent Fake Image Detection Chatbot",
    css=custom_css
) as demo:

    gr.HTML(
        """
        <div id="header_box">
            <div id="header_inner">
                <div id="bot_icon">🤖</div>
                <div>
                    <div id="main_title">Multi-Agent Fake Image Detection Chatbot</div>
                    <div id="subtitle">
                        Upload an image, ask a question, and receive an AI-assisted authenticity analysis.
                    </div>
                </div>
            </div>
        </div>
        """
    )

    with gr.Row(equal_height=True):

        with gr.Column(scale=5, min_width=430):
            with gr.Column(elem_classes=["card", "left_card"]):

                gr.HTML(
                    """
                    <div class="section_header">
                        <div class="section_icon">📤</div>
                        <div>
                            <div class="section_title">Upload Image</div>
                            <div class="section_desc">Add an image for forgery and manipulation checking.</div>
                        </div>
                    </div>
                    """
                )

                image_input = gr.Image(
                    type="numpy",
                    label="Image",
                    height=270
                )

                gr.HTML(
                    """
                    <div class="section_header" id="question_block">
                        <div class="section_icon">💬</div>
                        <div>
                            <div class="section_title">Ask a Question</div>
                            <div class="section_desc">Type your question and press Enter.</div>
                        </div>
                    </div>
                    """
                )

                user_text = gr.Textbox(
                    label="",
                    placeholder="Example: Is this image fake or real?",
                    lines=1,
                    max_lines=1
                )

                with gr.Row():
                    analyze_btn = gr.Button(
                        "🔎 Analyze",
                        variant="primary",
                        elem_id="analyze_btn"
                    )

                    clear_btn = gr.Button(
                        "🗑️ Clear",
                        elem_id="clear_btn"
                    )

        with gr.Column(scale=8, min_width=650):
            with gr.Column(elem_classes=["card", "right_card"]):

                gr.HTML(
                    """
                    <div class="section_header">
                        <div class="section_icon">📊</div>
                        <div>
                            <div class="section_title">Results Dashboard</div>
                            <div class="section_desc">View chatbot explanation or highlighted suspicious region.</div>
                        </div>
                    </div>

                    <div>
                        <span class="feature_chip">Multi-Agent Workflow</span>
                        <span class="feature_chip">Segmentation Tool</span>
                        <span class="feature_chip">Human Support</span>
                    </div>
                    """
                )

                with gr.Tabs():
                    with gr.Tab("💬 Chat Response"):
                        chatbot = gr.Chatbot(
                            label="Chat History",
                            height=405
                        )

                    with gr.Tab("🖼️ Highlighted Region"):
                        overlay_output = gr.Image(
                            label="Detection Overlay",
                            height=405
                        )

    analyze_btn.click(
        fn=analyze_image,
        inputs=[image_input, user_text, chatbot],
        outputs=[chatbot, overlay_output, user_text],
    )

    user_text.submit(
        fn=analyze_image,
        inputs=[image_input, user_text, chatbot],
        outputs=[chatbot, overlay_output, user_text],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[image_input, user_text, chatbot, overlay_output],
    )


if __name__ == "__main__":
    try:
        demo.launch(show_api=False)
    except TypeError:
        demo.launch()