# Multi-Agent Fake Image Detection Chatbot

## Project Overview

This project is a multi-agent image forensics chatbot that helps users assess whether an uploaded image appears authentic or manipulated. The system combines a deep-learning-based forgery segmentation model with a language-model-based explanation pipeline.

The chatbot allows a user to upload an image and ask questions such as:

- "Please analyze this image."
- "Can I trust this image?"
- "Is this image fake or real?"
- "Where is the manipulation?"
- "What are the limitations of this model?"

The system returns a natural-language response and, when manipulation is detected, an overlay image highlighting suspicious regions.

## Multi-Agent System

The system uses a lightweight custom multi-agent framework implemented with Python classes. The agents are coordinated by an orchestrator using a sequential routing pattern.

### Agents

1. **InputAgent**
   - Prepares the uploaded image, user message, and chat history.

2. **ConversationAgent**
   - Handles greetings, help requests, and general conversational questions.
   - Passes image-analysis requests to the detection pipeline.

3. **DetectionAgent**
   - Calls the image segmentation tool.
   - Runs the forgery detection model and produces a label, mask, score, and overlay.

4. **PlanningAgent**
   - Uses the OpenRouter model through the provided AWS proxy.
   - Selects the best response mode, such as decision, explanation, method, limitation, or follow-up.

5. **ExplanationAgent**
   - Uses the OpenRouter model through the provided AWS proxy.
   - Produces a concise research-style explanation based on the detection result.

6. **OrchestratorAgent**
   - Coordinates all agents and controls the overall workflow.

## Orchestration Pattern

The system uses a **sequential orchestration pattern with conditional routing**.

Workflow:

1. User uploads an image and enters a question.
2. InputAgent prepares the input.
3. ConversationAgent checks whether the message can be handled directly.
4. If image analysis is needed, DetectionAgent calls the segmentation tool.
5. PlanningAgent decides the response type.
6. ExplanationAgent generates the final answer.
7. The Gradio interface displays the chatbot response and highlighted image overlay.

## Tool Call

The system makes a tool call through:

```python
run_segmentation_tool(img)
```

This tool loads the trained image forgery segmentation model, performs inference, post-processes the mask, and generates the highlighted overlay image.

## External API

The system uses the provided OpenRouter API through the AWS proxy:

```text
https://5f5832nb90.execute-api.eu-central-1.amazonaws.com/v1
```

No API key is required when using this proxy URL. The code uses:

```text
openai/gpt-4.1-mini
```

as the language model for planning and explanation.

## Project Files

The main project files are:

```text
app.py          # Gradio user interface
agents.py       # Multi-agent system and orchestration logic
tools.py        # Segmentation tool and inference pipeline
model.py        # Dual Swin U-Net model definition
dataset.py      # Dataset and image preprocessing utilities
config.py       # Configuration values
utils.py        # Utility functions and post-processing
best_model.pth  # Trained model checkpoint
requirements.txt
README.md
```

## Important Note About Model Checkpoint

The file `best_model.pth` is required for the system to run.

Place `best_model.pth` in the same folder as `app.py` before running the project.

Expected structure:

```text
final_project/
├── app.py
├── agents.py
├── tools.py
├── model.py
├── dataset.py
├── config.py
├── utils.py
├── best_model.pth
├── requirements.txt
└── README.md
```

## Installation Instructions

Create and activate a virtual environment if desired.

### Option 1: Using venv

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## How to Run

Run the Gradio app:

```bash
python app.py
```

After running the command, Gradio will display a local URL in the terminal. Open that URL in a browser.

Usually it looks like:

```text
http://127.0.0.1:7860
```

## How to Use

1. Upload an image.
2. Type a question, for example:
   - "Please analyze this image."
   - "Is this image fake?"
   - "Can I trust this image?"
   - "Where is the manipulation?"
3. Click **Analyze**.
4. The chatbot will return an explanation.
5. If suspicious regions are detected, an overlay image will be shown.

## System Requirements

Recommended:

- Python 3.10 or later
- CUDA-compatible GPU for faster inference
- CPU execution may work but can be slower
- Internet connection for the OpenRouter/AWS proxy language model calls

## Notes

- The system supports image authenticity analysis but does not provide absolute certainty.
- The output should support human judgement, not replace expert forensic review.
- The model checkpoint must match the architecture defined in `model.py`.
- If the app cannot find `best_model.pth`, make sure the checkpoint file is placed in the project root directory.

## Declaration

This project was implemented as a multi-agent image forensics chatbot. The system uses a custom Python-based multi-agent framework, an orchestration agent, a segmentation-based detection tool, and the provided OpenRouter API through the AWS proxy for language-model-based planning and explanation.
