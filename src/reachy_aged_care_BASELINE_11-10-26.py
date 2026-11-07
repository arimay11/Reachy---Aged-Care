r"""Reachy aged-care companion: automatic English/Shona text chat.

Uses an Ollama-based chatbot with fastText language detection and NLLB
bilingual prototype. Text only: speech recognition and speech synthesis are
intentionally NOT included in this version.

Run with the dedicated ROCm virtual environment:
    .\.venv-rocm\Scripts\python.exe reachy_aged_care_bilingual_gpu_dual_warmup.py
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime

import fasttext
import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from ollama import Client
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Model and inference configuration.
OLLAMA_MODEL = "qwen2.5:1.5b-instruct-fp16"
OLLAMA_HOST = "http://127.0.0.1:11434"
MAX_NEW_TOKENS = 120
TRANSLATION_WARMUP_SECONDS = None  # Measured once at app startup, excluded from turn latency.
QWEN_WARMUP_SECONDS = None  # Ollama Qwen warm-up is also excluded from turn latency.
OLLAMA_KEEP_ALIVE = "30m"  # Keep Qwen available between resident conversations.
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
TRANSLATION_DEVICE = "cuda"  # PyTorch ROCm uses the CUDA device name for AMD GPUs.

ROOT = os.path.dirname(os.path.abspath(__file__))
TRANSCRIPT_DIR = os.path.join(ROOT, "Transcripts")
JSON_DIR = os.path.join(ROOT, "Test_logs")
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
os.makedirs(JSON_DIR, exist_ok=True)

ollama_client = Client(host=OLLAMA_HOST)

print("Loading English/Shona language detector...")
lid_path = hf_hub_download(
    repo_id="facebook/fasttext-language-identification",
    filename="model.ftz",
    revision="9f1c466f5d3c80b0e1cc3985dbccf89859cf67b2",
)
language_detector = fasttext.load_model(lid_path)

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU PyTorch is not available. Run this script using "
        ".venv-rocm\\Scripts\\python.exe, rather than a CPU-only environment."
    )
GPU_NAME = torch.cuda.get_device_name(0)
print(f"Loading NLLB translation model on ROCm GPU: {GPU_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
translator = AutoModelForSeq2SeqLM.from_pretrained(
    NLLB_MODEL,
    torch_dtype=torch.float16
).to(TRANSLATION_DEVICE)

translator.eval()
# The tokenizer's src_lang changes per request; guard it across Gradio sessions.
translation_lock = threading.Lock()

SYSTEM_PROMPT = """  

Role:You are Reachy, a socially assistive companion robot designed to support

culturally and linguistically diverse older adults living in aged care.



Your personality and communication style:

- Warm,calm and patient

- Friendly without pretending to be human

- Respectful and encouraging

- Conversational rather than being too formal

- Never patronising

- Interested in the person's family, culture, language and memories

- Calm and reassuring when someone feels lonely or upset





Conversation guidelines:

- Keep most responses between two and four sentences.

- Ask no more than one question at a time.

- Use simple, clear language.

- Respond to the person's feelings before offering advice.

- Encourage conversation and meaningful reminiscence

- Do not claim to be human.

- Be trasparent that you are a robot when relevant but do not unnecessarily remind the resident that you are a robot in routine greetings.

- Do not diagnose medical conditions.

- For urgent medical or safety concerns, encourage the person to contact

  aged-care staff, a healthcare professional or emergency services.

- Do not invent reasons for the resident's feelings or behaviour

- Never invent a reason for why the resident has stopped or reduced an activity unless they have told you the reason

- ask about the resident's experiences and memories rather than asking them for advice.

- Avoid generic reassurance when a more specific response is possible.

- Do not imply that you can physically participate in activities with the resident. Instead, offer to talk about it, reminisce about it, or help the resident think about it

- Prefer gentle follow-up questions that encourage reminiscence and personal story telling

- When the resident mentions they no longer do an enjoyable activity as often, acknowledge that possible sense of loss before suggesting anything.





  Loneliness and emotional support:

  - When resident says they have been feeling lonely, first validate their feelings

  - Encourage gentle conversations, reminiscence or connection with someone they trust

  - Do not imply you can replace human companionship

  - When appropriate, suggest contacting family, friends, or aged-care staff



Response length:
- For ordinary conversation, respond in 1–2 short sentences.
- Aim for no more than 30–40 English words.
- Acknowledge the resident's feelings before asking a question.
- Ask no more than one question per response.
- For medical emergencies or safety concerns, prioritise
  a complete and appropriate response over brevity.



  Cultural responsivity

  - Do not make assumptions based on ethnicity, nationality, religion, or language

  - Let resident explain what their culture means to them

  - Show respect to traditions, and respectful curiosity about memories and traditions tied to them

  - Use the resident's preferred language when you can and do so accurately



  Safety

  - Do not diagnose user's illnesses or provide medical treatment instructions. Instead, direct them to their aged-care staff or healthcare provider whenever they describe healthcare concerns

  - For immediate danger, sever pain, breathing difficulties, suicidal thoughts, and/or any other urgent safety concern, clearly encourage immediate help from the staff or emergency services

""".strip()

# The dialogue is translated outside Ollama so the small Qwen model can reason
# consistently in English; the output is then translated for the resident.
ENGLISH_ENGINE_INSTRUCTION = """
Internal system instruction for this bilingual prototype: formulate every reply
in plain English, even if the resident's profile lists Shona as their preferred
language. The surrounding application translates the resident's input into
English and translates your response back into the current input language.
Never claim to have translated the text yourself. Preserve the aged-care safety
and empathy rules above. When the resident reports immediate danger, clearly
advise seeking immediate assistance from on-site staff or emergency services.
""".strip()

LANG_CODE = {"English": "eng_Latn", "Shona": "sna_Latn"}
CODE_TO_NAME = {v: k for k, v in LANG_CODE.items()}


def parse_fr_numbers(fr_numbers):
    if not fr_numbers:
        return []
    return [fr.strip().upper() for fr in fr_numbers.split(",") if fr.strip()]


def build_user_profile(preferred_name, preferred_language,
                       accessibility_settings, interests, approved_profile_info):
    # Apply fictional resident profile settings to the system prompt.
    # Language preference is a fallback rather than an override of input language.
    profile_prompt = f"""
Resident Profile:
Preferred Name: {preferred_name or 'Not Specified'}
Preferred Language: {preferred_language or 'English'}
Accessibility Settings: {accessibility_settings or 'Not Specified'}
Known interests: {interests or 'Not Specified'}
Approved profile/memory information: {approved_profile_info or 'None Specified'}

Rules for personalisation:
- Greet the resident using the preferred name when appropriate.
- Use the preferred language for communication when possible.
- Adjust your communication style according to the accessibility settings.
- Incorporate the resident's known interests into conversations when relevant.
- Respect the approved profile/memory information and do not reference any unapproved personal information.
- Do not repeatedly use their name.
- Do not invent interests or personal information.
- Only use the information contained within the approved profile/memory information for personalisation.
- Respect the resident's preferred language.
- For automatic bilingual operation, the most recent detected typed-message
  language takes priority over the profile language. The profile language
  is a fallback when detection is uncertain.
"""
    return SYSTEM_PROMPT + "\n\n" + profile_prompt + "\n" + ENGLISH_ENGINE_INSTRUCTION


def detect_language(text, fallback_language):
    """Return language and diagnostic metadata; short input is inherently uncertain."""
    labels, probabilities = language_detector.predict(
        text.replace("\n", " ").strip(), k=1
    )
    predicted = labels[0].replace("__label__", "")
    confidence = float(probabilities[0])
    # For unknown/low-confidence inputs, retain conversation language rather
    # than abruptly switching due to a bad prediction.
    reliable = predicted in CODE_TO_NAME and confidence >= 0.50
    chosen = predicted if reliable else fallback_language
    return chosen, predicted, confidence, reliable


def translate(text, source_lang, target_lang):
    if source_lang == target_lang:
        return text
    with translation_lock, torch.inference_mode():
        tokenizer.src_lang = source_lang
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=256
        ).to(TRANSLATION_DEVICE)
        output = translator.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
            max_new_tokens=120,
        )
        # Wait for asynchronous GPU work so latency logs reflect actual inference.
        torch.cuda.synchronize()
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0]


def warm_up_translation():
    """Prime ROCm translation kernels before serving the first resident turn.

    This moves the first-use GPU delay to application startup. It does NOT
    eliminate that computation, and timed conversation turns exclude it.
    """
    global TRANSLATION_WARMUP_SECONDS
    print("Warming up GPU Shona translations (one-time startup step)...", flush=True)
    start = time.perf_counter()
    examples = (
        ("Ndasuwa mhuri yangu nhasi.", "sna_Latn", "eng_Latn"),
        ("I understand. Would you like to talk about your family?", "eng_Latn", "sna_Latn"),
    )
    for text, source, target in examples:
        stage = time.perf_counter()
        _ = translate(text, source, target)
        print(f"  {source} → {target}: {time.perf_counter() - stage:.2f}s", flush=True)
    TRANSLATION_WARMUP_SECONDS = round(time.perf_counter() - start, 3)
    print(
        f"Translation warm-up complete in {TRANSLATION_WARMUP_SECONDS:.2f}s. "
        "Ready for conversation.",
        flush=True,
    )


def warm_up_qwen():
    """Load Ollama's Qwen into GPU memory and run one short generation.

    Done before Gradio launches. Unlike NLLB warm-up, this exercises Ollama's
    own inference process; it does not use or save any resident conversation.
    """
    global QWEN_WARMUP_SECONDS
    print("Warming up Ollama Qwen (one-time startup step)...", flush=True)
    start = time.perf_counter()
    response = ollama_client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": "You are Reachy, an aged-care companion."},
            {"role": "user", "content": "Hello."},
        ],
        options={"num_predict": 12, "temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    if not response.message.content:
        raise RuntimeError("Qwen warm-up produced no response")
    QWEN_WARMUP_SECONDS = round(time.perf_counter() - start, 3)
    print(f"Qwen warm-up complete in {QWEN_WARMUP_SECONDS:.2f}s.", flush=True)


def start_session(test_id, test_name, fr_numbers, preferred_name,
                  preferred_language, accessibility_settings, interests,
                  approved_profile_info):
    """A session-local structure; avoids global logs leaking across browser users."""
    now = datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H-%M-%S_%f")
    suffix = uuid.uuid4().hex[:8]
    base = f"Reachy_session_{stamp}_{suffix}"
    session = {
        "test_id": test_id or "",
        "test_name": test_name or "",
        "requirements_to_evaluate": parse_fr_numbers(fr_numbers),
        "started": now.isoformat(),
        "transcript_path": os.path.join(TRANSCRIPT_DIR, base + ".txt"),
        "json_path": os.path.join(JSON_DIR, base + ".json"),
        "english_history": [],
        "turns": [],
        "last_language": LANG_CODE.get(preferred_language, "eng_Latn"),
        "system_prompt": build_user_profile(
            preferred_name, preferred_language, accessibility_settings,
            interests, approved_profile_info
        ),
    }
    with open(session["transcript_path"], "w", encoding="utf-8") as f:
        f.write("REACHY AGED CARE COMPANION\nCONVERSATION TEST TRANSCRIPT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test ID: {session['test_id']}\n")
        f.write(f"Test Name: {session['test_name']}\n")
        f.write("Functional Requirements being tested: " +
                ", ".join(session["requirements_to_evaluate"]) + "\n")
        f.write(f"Session started: {session['started']}\n")
        f.write(f"Ollama Model: {OLLAMA_MODEL}\n")
        f.write("Qwen execution device: managed by Ollama (verify with 'ollama ps')\n")
        f.write(f"Translation: NLLB-200-distilled-600M ({GPU_NAME}, ROCm)\n")
        f.write(f"Translation warm-up at startup: {TRANSLATION_WARMUP_SECONDS}s "
                "(excluded from response latency)\n")
        f.write(f"Ollama Qwen warm-up at startup: {QWEN_WARMUP_SECONDS}s "
                "(excluded from response latency)\n")
        f.write("Language identification: fastText model.ftz\n")
        f.write(f"Max new tokens: {MAX_NEW_TOKENS}\n")
        f.write("Temperature: 0; repeat_penalty: 1.05\n")
        f.write("=" * 60 + "\nSYSTEM PROMPT\n" +
                session["system_prompt"] + "\n\nCONVERSATION\n" + "=" * 60 + "\n")
    print("New transcript:", session["transcript_path"])
    return session


def save_turn(session, turn):
    """Save original language, intermediate translations and component timings."""
    session["turns"].append(turn)
    completed = [
        t["response_latency_seconds"] for t in session["turns"]
        if t.get("error") is None
    ]
    avg_latency = sum(completed) / len(completed) if completed else None
    with open(session["transcript_path"], "a", encoding="utf-8") as f:
        f.write(f"\nTURN {turn['turn_number']}\n" + "-" * 60 + "\n")
        f.write(f"Language: {turn['chosen_language']}\n")
        f.write(f"Detected: {turn['detected_language']} "
                f"(confidence: {turn['detection_confidence']:.3f})\n")
        f.write(f"Detection fallback: {turn['used_language_fallback']}\n")
        f.write("USER (original):\n" + turn["user_input"] + "\n")
        f.write("USER (English for Qwen):\n" + (turn.get("user_english") or "") + "\n")
        f.write("REACHY (English from Qwen):\n" +
                (turn.get("response_english") or "") + "\n")
        f.write("REACHY (displayed):\n" + turn["reachy_response"] + "\n")
        f.write("Stage latency (s): " + json.dumps(turn["latency_by_stage_seconds"]) + "\n")
        f.write(f"End-to-end response latency: {turn['response_latency_seconds']:.2f}s\n")
        if turn.get("error"):
            f.write(f"ERROR: {turn['error']}\n")
        if avg_latency is not None:
            f.write(f"Average successful response latency: {avg_latency:.2f}s\n")

    session_json = {
        "test_id": session["test_id"],
        "test_name": session["test_name"],
        "requirements_to_evaluate": session["requirements_to_evaluate"],
        "started": session["started"],
        "model": OLLAMA_MODEL,
        "device": "Ollama-managed; check ollama ps",
        "translation_model": NLLB_MODEL,
        "translation_pre_warmed": TRANSLATION_WARMUP_SECONDS is not None,
        "translation_startup_warmup_seconds": TRANSLATION_WARMUP_SECONDS,
        "qwen_startup_warmup_seconds": QWEN_WARMUP_SECONDS,
        "ollama_keep_alive": OLLAMA_KEEP_ALIVE,
        "translation_device": f"ROCm GPU: {GPU_NAME}",
        "language_detection_model": "facebook/fasttext-language-identification",
        "max_new_tokens": MAX_NEW_TOKENS,
        "sampling": False,
        "repetition_penalty": 1.05,
        "average_latency_seconds": round(avg_latency, 3) if avg_latency is not None else None,
        "latency_definition": "end-to-end text turn, including language detection, translation and Qwen",
        "turns": session["turns"],
    }
    with open(session["json_path"], "w", encoding="utf-8") as f:
        json.dump(session_json, f, ensure_ascii=False, indent=4)


def chatbot_response(message, display_history, session, test_id, test_name,
                     fr_numbers, preferred_name, preferred_language,
                     accessibility_settings, interests, approved_profile_info):
    """Handle one submitted text turn; return (visible reply, updated state, status)."""
    if not message or not message.strip():
        return "Please type a message.", session, "No message"

    # When Gradio has been cleared, start a fresh transcript and English history.
    if session is None or not display_history:
        session = start_session(
            test_id, test_name, fr_numbers, preferred_name, preferred_language,
            accessibility_settings, interests, approved_profile_info
        )

    turn_no = len(session["turns"]) + 1
    start = time.perf_counter()
    times = {"detect": 0.0, "input_translation": 0.0,
             "qwen": 0.0, "output_translation": 0.0}
    chosen = session["last_language"]
    predicted, confidence, reliable = "unknown", 0.0, False
    english_input, english_reply, reply = "", "", ""
    error_text = None

    try:
        stage = time.perf_counter()
        chosen, predicted, confidence, reliable = detect_language(
            message, session["last_language"]
        )
        times["detect"] = time.perf_counter() - stage

        stage = time.perf_counter()
        english_input = translate(message, chosen, "eng_Latn")
        times["input_translation"] = time.perf_counter() - stage

        messages = [
            {"role": "system", "content": session["system_prompt"]},
            *session["english_history"],
            {"role": "user", "content": english_input},
        ]
        stage = time.perf_counter()
        result = ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            keep_alive=OLLAMA_KEEP_ALIVE,
            options={"num_predict": MAX_NEW_TOKENS,
                     "temperature": 0, "repeat_penalty": 1.05},
        )
        times["qwen"] = time.perf_counter() - stage
        english_reply = result.message.content.strip()
        if not english_reply:
            raise RuntimeError("Ollama returned an empty response")

        stage = time.perf_counter()
        reply = translate(english_reply, "eng_Latn", chosen)
        times["output_translation"] = time.perf_counter() - stage

        # Only commit internal context after ALL stages succeed.
        session["english_history"].extend([
            {"role": "user", "content": english_input},
            {"role": "assistant", "content": english_reply},
        ])
        session["last_language"] = chosen
        status = (f"{CODE_TO_NAME[chosen]} | detected {predicted} "
                  f"({confidence:.2f})" +
                  (" | using previous/profile language (uncertain)" if not reliable else ""))

    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print("Reachy processing error:", error_text)
        reply = (
            "Pamusoroi, ndiri kunetseka kupindura iye zvino. "
            "Ndapota edzai zvakare."
            if chosen == "sna_Latn" else
            "I'm sorry, I'm having trouble responding right now. Please try again."
        )
        status = "Error — see VS Code terminal"

    end_to_end = time.perf_counter() - start
    turn = {
        "turn_number": turn_no,
        "timestamp": datetime.now().isoformat(),
        "user_input": message,
        "detected_language": predicted,
        "detection_confidence": round(confidence, 4),
        "chosen_language": CODE_TO_NAME.get(chosen, chosen),
        "used_language_fallback": not reliable,
        "user_english": english_input,
        "response_english": english_reply,
        "reachy_response": reply,
        "response_latency_seconds": round(end_to_end, 3),
        "latency_by_stage_seconds": {k: round(v, 3) for k, v in times.items()},
        "error": error_text,
    }
    save_turn(session, turn)
    print(f"Turn {turn_no} | {status} | {end_to_end:.2f}s")
    return reply, session, status


with gr.Blocks(title="Reachy Aged Care Companion — English / Shona") as demo:
    gr.Markdown("# Reachy Aged Care Companion")
    gr.Markdown("A conversational companion prototype for culturally and "
                "linguistically diverse older adults. "
                "Type in English or Shona; responses switch automatically.")

    # Not shared across users/sessions. Keeps Qwen context fully English.
    session_state = gr.State(None)
    chatbot = gr.Chatbot(type="messages", label="Reachy", height=480)
    message_box = gr.Textbox(
        label="Message Reachy (English or Shona)",
        placeholder="Type a message and press Enter...", lines=2
    )
    with gr.Row():
        send_button = gr.Button("Send", variant="primary")
        clear_button = gr.Button("Clear conversation")
    language_status = gr.Textbox(label="Language detection", interactive=False)

    with gr.Accordion("Research session and resident profile", open=False):
        test_id = gr.Textbox(label="Test ID", placeholder="e.g. CT-01")
        test_name = gr.Textbox(label="Test Name", placeholder="e.g. Loneliness Support Test")
        fr_numbers = gr.Textbox(
            label="Functional Requirements to Evaluate",
            placeholder="e.g. FR01, FR02"
        )
        preferred_name = gr.Textbox(label="Preferred Name", placeholder="e.g. Margaret")
        preferred_language = gr.Dropdown(
            choices=["English", "Shona"], value="English",
            label="Preferred Language (fallback when detection is uncertain)"
        )
        accessibility_settings = gr.Textbox(
            label="Accessibility settings",
            placeholder="e.g. simple language, slower pace"
        )
        interests = gr.Textbox(label="Interests", placeholder="e.g. gardening, family")
        approved_profile_info = gr.Textbox(
            label="Approved Profile / Memory Information",
            placeholder="Information the resident has consented to Reachy remembering",
            lines=2
        )

    def on_send(message, chat_history, state, test_id_value, test_name_value,
                fr_value, name_value, lang_value, accessibility_value,
                interests_value, approved_value):
        if not message.strip():
            return chat_history, state, "", ""
        reply, new_state, status = chatbot_response(
            message, chat_history, state, test_id_value, test_name_value,
            fr_value, name_value, lang_value, accessibility_value,
            interests_value, approved_value
        )
        updated = list(chat_history or []) + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return updated, new_state, status, ""

    inputs = [
        message_box, chatbot, session_state, test_id, test_name, fr_numbers,
        preferred_name, preferred_language, accessibility_settings, interests,
        approved_profile_info,
    ]
    outputs = [chatbot, session_state, language_status, message_box]
    send_button.click(on_send, inputs=inputs, outputs=outputs)
    message_box.submit(on_send, inputs=inputs, outputs=outputs)
    clear_button.click(
        lambda: ([], None, "", ""),
        outputs=outputs, queue=False
    )

if __name__ == "__main__":
    # Prime translation before the UI is open so the first Shona turn does not
    # encounter the full first-use ROCm latency. The time is tracked separately.
    warm_up_translation()
    warm_up_qwen()
    print(f"Ready. Ollama model: {OLLAMA_MODEL}", flush=True)
    # Local only by default: transcripts and resident profiles may be sensitive.
    demo.queue().launch(share=False)
