from openai import OpenAI
from tools import run_segmentation_tool

try:
    import autogen
    AG2_AVAILABLE = True
except Exception:
    autogen = None
    AG2_AVAILABLE = False


PROXY_BASE_URL = "https://5f5832nb90.execute-api.eu-central-1.amazonaws.com/v1"
MODEL_NAME = "openai/gpt-4.1-mini"


client = OpenAI(
    base_url=PROXY_BASE_URL,
    api_key="not-needed"
)


AG2_LLM_CONFIG = {
    "config_list": [
        {
            "model": MODEL_NAME,
            "api_key": "not-needed",
            "base_url": PROXY_BASE_URL,
            "api_type": "openai",
        }
    ],
    "temperature": 0.0,
    "timeout": 120,
}


def clean_llm_text(response):
    """
    Converts different LLM/AG2 response formats into clean plain text.

    Fixes cases like:
    [{'text': 'hello', 'type': 'text'}]

    into:
    hello
    """

    if response is None:
        return ""

    # If response is already a string
    if isinstance(response, str):
        return response.strip()

    # If response is a dictionary
    if isinstance(response, dict):
        if "content" in response:
            return clean_llm_text(response["content"])

        if "text" in response:
            return clean_llm_text(response["text"])

        if "message" in response:
            return clean_llm_text(response["message"])

        return str(response).strip()

    # If response is a list
    if isinstance(response, list):
        parts = []

        for item in response:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(clean_llm_text(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(clean_llm_text(item))

        return " ".join(parts).strip()

    return str(response).strip()


class InputAgent:
    """
    Prepares image, user message, and chat history.
    """

    def process(self, img, user_message, chat_history):
        if user_message is None or str(user_message).strip() == "":
            user_message = "Please analyze this image."

        if chat_history is None:
            chat_history = []

        return {
            "success": True,
            "image": img,
            "user_message": user_message,
            "chat_history": chat_history
        }


class ConversationAgent:
    """
    LLM-based conversation agent.

    It decides whether the user wants:
    1. image_analysis: run the image detector
    2. general_chat: answer normal conversation using the LLM
    """

    def classify_intent(self, user_message, image_loaded):
        system_prompt = (
            "You are an intent classifier for a multi-agent fake image detection chatbot.\n\n"
            "Classify the user's message into exactly one of these labels:\n"
            "image_analysis\n"
            "general_chat\n\n"
            "Use image_analysis when the user wants the system to analyse an uploaded image, "
            "detect whether an image is fake or real, find manipulation, locate suspicious regions, "
            "or judge the authenticity of the current uploaded image.\n\n"
            "Use general_chat when the user asks about the system, its purpose, reliability, trust, "
            "limitations, workflow, greetings, or follow-up discussion.\n\n"
            "Return only one label."
        )

        prompt = (
            f"Image loaded: {image_loaded}\n"
            f"User message: {user_message}\n\n"
            "Label:"
        )

        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=10,
            )

            label = clean_llm_text(completion.choices[0].message.content).lower()

            if "image_analysis" in label:
                return "image_analysis"

            return "general_chat"

        except Exception:
            text = user_message.lower()

            image_words = [
                "fake", "real", "image", "manipulation", "tampered",
                "photoshopped", "edited", "forged", "suspicious",
                "detect", "analyze", "analyse"
            ]

            if any(word in text for word in image_words):
                return "image_analysis"

            return "general_chat"

    def answer_general_chat(self, user_message, chat_history, image_loaded):
        system_prompt = (
            "You are a helpful assistant inside a multi-agent fake image detection chatbot.\n\n"
            "Your job is to answer normal conversation naturally.\n\n"
            "Important rules:\n"
            "- Explain the system clearly.\n"
            "- Be friendly and concise.\n"
            "- Do not repeat the same generic answer every time.\n"
            "- Do not claim the detector is always correct.\n"
            "- Explain that the system supports human judgement and is not absolute forensic proof.\n"
            "- If the user asks whether the system is trustable, explain that it is useful but not perfect.\n"
            "- If the user asks the key role of the system, say it analyses uploaded images for possible visual manipulation and explains results.\n"
            "- If the user asks about limitations, explain that it may miss subtle edits, context-based misinformation, memes, screenshots, or manipulations outside its training pattern.\n"
            "- If no image is uploaded and the user wants image detection, ask them to upload an image.\n"
            "- Keep the answer between 2 and 5 sentences."
        )

        messages = [{"role": "system", "content": system_prompt}]

        for msg in chat_history[-6:]:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                messages.append({
                    "role": msg["role"],
                    "content": clean_llm_text(msg["content"])
                })

        messages.append({
            "role": "user",
            "content": (
                f"Image loaded: {image_loaded}\n"
                f"User message: {user_message}"
            )
        })

        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.5,
                max_tokens=180,
            )

            return clean_llm_text(completion.choices[0].message.content)

        except Exception:
            return (
                "The key role of this system is to help analyse uploaded images for possible visual manipulation. "
                "It can highlight suspicious regions and explain the detector's result. "
                "However, the result should support human judgement and should not be treated as absolute proof."
            )

    def process(self, prepared_input):
        user_message = prepared_input["user_message"]
        img = prepared_input["image"]
        chat_history = prepared_input.get("chat_history", [])

        image_loaded = img is not None

        intent = self.classify_intent(
            user_message=user_message,
            image_loaded=image_loaded
        )

        if intent == "image_analysis":
            if img is None:
                return {
                    "handled": True,
                    "reply": (
                        "Please upload an image first. After that, I can run the detector, "
                        "check for possible manipulated regions, and explain the result."
                    ),
                    "overlay": None
                }

            return {"handled": False}

        reply = self.answer_general_chat(
            user_message=user_message,
            chat_history=chat_history,
            image_loaded=image_loaded
        )

        return {
            "handled": True,
            "reply": clean_llm_text(reply),
            "overlay": None
        }


class DetectionAgent:
    """
    Calls the image-forensics segmentation tool.
    This is the explicit tool call in the multi-agent system.
    """

    def process(self, prepared_input):
        img = prepared_input["image"]

        if img is None:
            return {
                "success": False,
                "error": (
                    "No image is currently loaded. Please upload an image so that the "
                    "forensics model can analyse it for possible manipulation."
                ),
                "chat_history": prepared_input["chat_history"],
                "user_message": prepared_input["user_message"]
            }

        tool_result = run_segmentation_tool(img)

        return {
            "success": True,
            "user_message": prepared_input["user_message"],
            "chat_history": prepared_input["chat_history"],
            "tool_result": tool_result
        }


def _make_ag2_assistant(name, system_message, temperature=0.0):
    """
    Creates an AG2 AssistantAgent.
    """

    if not AG2_AVAILABLE:
        return None

    llm_config = dict(AG2_LLM_CONFIG)
    llm_config["temperature"] = temperature

    return autogen.AssistantAgent(
        name=name,
        system_message=system_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
    )


def _ag2_generate(agent, prompt):
    """
    Generates a single clean text response from an AG2 agent.
    """

    reply = agent.generate_reply(
        messages=[{"role": "user", "content": prompt}]
    )

    return clean_llm_text(reply)


def _openai_generate(system_prompt, user_prompt, temperature=0.0, max_tokens=220):
    """
    Backup LLM call using OpenAI-compatible client.
    """

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return clean_llm_text(completion.choices[0].message.content)


class PlanningAgent:
    """
    AG2-based planning agent.
    Chooses the best response mode for the final answer.
    """

    def __init__(self):
        self.system_prompt = (
            "You are a planning agent in a research-style multi-agent image forensics system. "
            "Your task is ONLY to choose the most suitable response mode.\n\n"
            "Choose exactly one word from this list:\n"
            "decision, explanation, method, limitation, followup\n\n"
            "Definitions:\n"
            "- decision: user asks if the image is fake/real or can be trusted.\n"
            "- explanation: user asks why, how, or where manipulation is detected.\n"
            "- method: user asks what model, pipeline, or technique is used.\n"
            "- limitation: user asks about accuracy, reliability, or weaknesses.\n"
            "- followup: any other general conversational follow-up.\n\n"
            "Return only one word."
        )

        self.agent = _make_ag2_assistant(
            name="planning_agent",
            system_message=self.system_prompt,
            temperature=0.0
        )

    def plan(self, detection_result):
        if not detection_result["success"]:
            return {"mode": "followup"}

        res = detection_result["tool_result"]
        user_message = detection_result["user_message"]
        chat_history = detection_result["chat_history"]

        prompt = (
            f"Current model result: label={res['label']}, "
            f"tampered_pixels={res['tampered_pixels']}, "
            f"avg_confidence={res['fake_score']:.3f}.\n"
            f"Recent chat history: {chat_history[-4:]}\n"
            f"User question: {user_message}\n\n"
            "Return only one mode."
        )

        try:
            if self.agent is not None:
                raw_mode = _ag2_generate(self.agent, prompt)
            else:
                raw_mode = _openai_generate(
                    self.system_prompt,
                    prompt,
                    temperature=0.0,
                    max_tokens=16
                )

        except Exception:
            raw_mode = _openai_generate(
                self.system_prompt,
                prompt,
                temperature=0.0,
                max_tokens=16
            )

        raw_mode = clean_llm_text(raw_mode).lower()
        raw_mode = raw_mode.replace("mode:", "").replace(".", "").strip()

        valid_modes = {
            "decision",
            "explanation",
            "method",
            "limitation",
            "followup"
        }

        mode = raw_mode if raw_mode in valid_modes else "followup"

        return {"mode": mode}


class ExplanationAgent:
    """
    AG2-based explanation agent.
    Converts detector output into a concise user-facing explanation.
    """

    def __init__(self):
        self.system_prompt = (
            "You are a research-style assistant embedded in an image forensics system. "
            "A separate vision model has already analysed the image. "
            "You only have access to the model summary, not raw reasoning.\n\n"
            "Instructions:\n"
            "- Write in clear academic English, but keep it readable.\n"
            "- Be concise: 2 to 5 sentences.\n"
            "- Do not sound repetitive.\n"
            "- Do not invent technical facts, architecture details, datasets, or exact accuracy values.\n"
            "- Clearly separate model findings from interpretation.\n"
            "- Never claim certainty; mention that this system supports human judgement.\n"
            "- If the detector label is REAL or no tampered pixels are detected, do NOT say the image is definitely real or trustworthy. "
            "Say that the detector did not find visible manipulated regions, but this does not prove authenticity.\n"
            "- If relevant, mention that the highlighted output image shows suspicious regions."
        )

        self.agent = _make_ag2_assistant(
            name="explanation_agent",
            system_message=self.system_prompt,
            temperature=0.4
        )

    def respond(self, detection_result, plan):
        if not detection_result["success"]:
            return {
                "reply": detection_result.get("error", "Unknown error occurred."),
                "overlay": None
            }

        res = detection_result["tool_result"]
        user_message = detection_result["user_message"]
        chat_history = detection_result["chat_history"]
        mode = plan.get("mode", "followup")

        prompt = (
            f"Detection summary for the current image:\n"
            f"- Decision label: {res['label']}\n"
            f"- Tampered pixels: {res['tampered_pixels']}\n"
            f"- Average mask confidence: {res['fake_score']:.3f}\n"
            f"- Planned response mode: {mode}\n"
            f"- Recent chat history: {chat_history[-6:]}\n\n"
            f"User question: {user_message}\n\n"
            "Response guidance:\n"
            "- If mode is decision, explain whether the detector found manipulation. "
            "Do not claim the image is definitely real or definitely trustworthy.\n"
            "- If mode is explanation, explain why the detector reached this conclusion "
            "and how the highlighted regions should be interpreted.\n"
            "- If mode is method, give a high-level explanation of how a deep-learning-based "
            "forgery detector works.\n"
            "- If mode is limitation, explain that the system is useful but imperfect and "
            "should support, not replace, human review.\n"
            "- If mode is followup, answer naturally using the available detection result.\n"
            "Avoid repeating the full summary."
        )

        try:
            if self.agent is not None:
                reply = _ag2_generate(self.agent, prompt)
            else:
                reply = _openai_generate(
                    self.system_prompt,
                    prompt,
                    temperature=0.4,
                    max_tokens=220
                )

        except Exception:
            reply = _openai_generate(
                self.system_prompt,
                prompt,
                temperature=0.4,
                max_tokens=220
            )

        return {
            "reply": clean_llm_text(reply),
            "overlay": res["overlay"]
        }


class OrchestratorAgent:
    """
    Main orchestrator.
    Uses sequential orchestration with conditional routing.
    """

    def __init__(self):
        self.input_agent = InputAgent()
        self.conversation_agent = ConversationAgent()
        self.detection_agent = DetectionAgent()
        self.planner = PlanningAgent()
        self.explainer = ExplanationAgent()

    def run(self, img, user_message, chat_history):
        step1 = self.input_agent.process(
            img,
            user_message,
            chat_history
        )

        convo = self.conversation_agent.process(step1)

        if convo["handled"]:
            return {
                "reply": clean_llm_text(convo["reply"]),
                "overlay": convo["overlay"]
            }

        step2 = self.detection_agent.process(step1)

        if not step2["success"]:
            return {
                "reply": step2["error"],
                "overlay": None
            }

        plan = self.planner.plan(step2)

        final_response = self.explainer.respond(
            step2,
            plan
        )

        final_response["reply"] = clean_llm_text(final_response["reply"])

        return final_response