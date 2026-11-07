"""Reachy aged-care companion: direct English/Shona GPT-6.1 Sol + Shona MMS TTS.

Direct API-based conversational prototype with Shona speech synthesis.
No NLLB, Ollama, or local Qwen inference is required in this version.
Shona speech output works; speech input (STT) and English speech are NOT included.

CAUTION: Each successful API call uses paid OpenAI API credits and sends the
conversation text and included profile fields to OpenAI. For research testing,
use FICTIONAL / SYNTHETIC resident messages and profiles only. Not a clinical tool.

Windows PowerShell (from the Semester_2 project folder):
    .\\.venv-rocm\\Scripts\\python.exe -m pip install --upgrade openai
    $secureKey = Read-Host "Paste API key" -AsSecureString
    $env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
    Remove-Variable secureKey
    .\\.venv-rocm\\Scripts\\python.exe .\\reachy_aged_care_SOL_SHONA_TTS_12-10-26.py

Requires Gradio, fastText, Hugging Face Transformers, torch,
and SoundFile.
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import fasttext
import gradio as gr
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from openai import OpenAI
from transformers import AutoTokenizer, VitsModel

ROOT = Path(__file__).resolve().parent
TRANSCRIPT_DIR = ROOT / "Transcripts"
JSON_DIR = ROOT / "Test_logs"
AUDIO_DIR = ROOT / "Audio_outputs"
for directory in (TRANSCRIPT_DIR, JSON_DIR, AUDIO_DIR):
    directory.mkdir(exist_ok=True, parents=True)

MODEL = "gpt-6.1-sol"
TTS_MODEL = "facebook/mms-tts-sna"
TTS_DEVICE = "cpu"  # Independent of the AMD GPU; keeps the proven TTS setup.
TTS_WARMUP_SECONDS = None

# Estimated standard USD prices / 1M tokens, taken from the standalone Sol test.
# These are estimates; verify actual billing in the OpenAI dashboard.
INPUT_USD_PER_MILLION = 2.0
OUTPUT_USD_PER_MILLION = 10.0

# Modest safeguards against accidental experimental spending. Not a billing cap.
MAX_SESSION_ESTIMATED_USD = 0.05
MAX_SESSION_TURNS = 20

LANG_CODE = {"English": "eng_Latn", "Shona": "sna_Latn"}
CODE_TO_NAME = {v: k for k, v in LANG_CODE.items()}

# Preserve the same Shona instructions that performed well in the standalone test.
SHONA_PROMPT = """You are Reachy, a socially assistive AI companion for older adults.
Reply ONLY in natural, grammatically correct conversational Zimbabwean Shona.
Answer the resident's actual question before asking at most one gentle follow-up.
If asked how you are feeling, respond to that social greeting naturally.
Avoid Xhosa, Zulu, made-up expressions, and repetitive phrases.
Be calm, respectful, warm and non-patronising. Keep replies to 1–2 short sentences.
When someone expresses loneliness, acknowledge the feeling before gently
inviting reminiscence or connection with someone they trust.
Never claim to be human; do not unnecessarily introduce yourself as a robot.
Do not diagnose illness or provide treatment. For urgent safety concerns,
encourage the resident to contact aged-care staff or emergency services.
Use simple common Shona rather than inventing unfamiliar words.
Output only your conversational reply, without explanations or translations."""

ENGLISH_PROMPT = """You are Reachy, a socially assistive AI companion for older adults.
Reply ONLY in natural, clear conversational English.
Answer the resident's actual question before asking at most one gentle follow-up.
If asked how you are feeling, respond to that social greeting naturally.
Be calm, respectful, warm and non-patronising. Keep replies to 1–2 short sentences.
When someone expresses loneliness, acknowledge the feeling before gently
inviting reminiscence or connection with someone they trust.
Never claim to be human; do not unnecessarily introduce yourself as a robot.
Do not diagnose illness or provide treatment. For urgent safety concerns,
encourage the resident to contact aged-care staff or emergency services.
Never invent residents' experiences, feelings, memories, or personal details.
Output only your conversational reply, without explanations or translations."""

# Initialise the API client only after checking for an API key.
# Disable automatic retries to avoid duplicate billable requests.
api_client = None

print("Loading English/Shona language detector...")
lid_path = hf_hub_download(
    repo_id="facebook/fasttext-language-identification",
    filename="model.ftz",
    revision="9f1c466f5d3c80b0e1cc3985dbccf89859cf67b2",
)
language_detector = fasttext.load_model(lid_path)

print(f"Loading Shona TTS model ({TTS_MODEL}) on {TTS_DEVICE}...")
tts_tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL)
tts_model = VitsModel.from_pretrained(TTS_MODEL).to(TTS_DEVICE)
tts_model.eval()
tts_lock = threading.Lock()


def synthesize_shona(text, output_path=None):
    """Generate WAV; return (file path or None, generation time, playback duration)."""
    start = time.perf_counter()
    with tts_lock, torch.inference_mode():
        inputs = tts_tokenizer(text, return_tensors="pt")
        waveform = tts_model(**inputs).waveform.squeeze().cpu().numpy()
    rate = tts_model.config.sampling_rate
    duration = len(waveform) / rate
    if output_path is not None:
        sf.write(str(output_path), waveform, rate)
    return str(output_path) if output_path else None, time.perf_counter() - start, duration


def warm_up_tts():
    global TTS_WARMUP_SECONDS
    start = time.perf_counter()
    synthesize_shona("Mangwanani.")
    TTS_WARMUP_SECONDS = round(time.perf_counter() - start, 3)
    print(f"Shona TTS warm-up complete: {TTS_WARMUP_SECONDS:.2f}s", flush=True)


def detect_language(text, fallback_language):
    """fastText auto-detection with history/profile fallback for uncertain input."""
    labels, probabilities = language_detector.predict(text.replace("\n", " ").strip(), k=1)
    predicted = labels[0].replace("__label__", "")
    confidence = float(probabilities[0])
    reliable = predicted in CODE_TO_NAME and confidence >= 0.50
    chosen = predicted if reliable else fallback_language
    return chosen, predicted, confidence, reliable


def parse_fr_numbers(raw):
    return [part.strip().upper() for part in (raw or "").split(",") if part.strip()]


def session_profile(preferred_name, preferred_language, accessibility,
                    interests, approved_profile_info):
    """Add profile data only once at session creation; testing: synthetic only."""
    return {
        "preferred_name": (preferred_name or "").strip(),
        "preferred_language": preferred_language or "English",
        "accessibility_settings": (accessibility or "").strip(),
        "interests": (interests or "").strip(),
        "approved_profile_info": (approved_profile_info or "").strip(),
    }


def build_instructions(language, profile):
    """No translation: change target-language instruction per incoming turn."""
    base = SHONA_PROMPT if language == "Shona" else ENGLISH_PROMPT
    if not any((v for k, v in profile.items() if k != "preferred_language")):
        return base  # Preserve the exact successful standalone Shona prompt.
    return base + "\n\nFICTIONAL RESIDENT PROFILE (only use when relevant):\n" + (
        f"Preferred name: {profile['preferred_name'] or 'Not specified'}\n"
        f"Known interests: {profile['interests'] or 'Not specified'}\n"
        f"Accessibility preferences: {profile['accessibility_settings'] or 'Not specified'}\n"
        f"Approved memory/profile notes: {profile['approved_profile_info'] or 'None'}\n"
        "Do not invent details or repeat the resident's name unnecessarily."
    )


def start_session(test_id, test_name, fr_numbers, preferred_name,
                  preferred_language, accessibility, interests, approved_profile):
    now = datetime.now()
    base = f"Reachy_Sol_TTS_{now:%Y-%m-%d_%H-%M-%S_%f}_{uuid.uuid4().hex[:8]}"
    profile = session_profile(preferred_name, preferred_language, accessibility,
                              interests, approved_profile)
    session = {
        "test_id": test_id or "",
        "test_name": test_name or "",
        "requirements_to_evaluate": parse_fr_numbers(fr_numbers),
        "started": now.isoformat(),
        "transcript_path": str(TRANSCRIPT_DIR / f"{base}.txt"),
        "json_path": str(JSON_DIR / f"{base}.json"),
        "history": [],  # Native-language history; never translated through English.
        "turns": [],
        "profile": profile,
        "last_language": LANG_CODE[preferred_language or "English"],
        "estimated_total_cost_usd": 0.0,
    }
    with open(session["transcript_path"], "w", encoding="utf-8") as f:
        f.write("REACHY AGED CARE COMPANION: SOL + SHONA TTS EXPERIMENT\n")
        f.write(f"Started: {session['started']}\n")
        f.write(f"Test ID: {session['test_id']}\nTest name: {session['test_name']}\n")
        f.write(f"Requirements: {', '.join(session['requirements_to_evaluate'])}\n")
        f.write(f"Model: {MODEL}\nTranslation: NONE\nTTS: {TTS_MODEL} ({TTS_DEVICE})\n")
        f.write("Data notice: API receives conversation text and included profile fields.\n")
        f.write("USE SYNTHETIC TEST DATA ONLY.\n" + "=" * 60 + "\n")
    return session


def save_turn(session, turn):
    """Keep standard baseline-style JSON+text logs, with Sol and TTS metadata."""
    session["turns"].append(turn)
    completed = [t["response_latency_seconds"] for t in session["turns"]
                 if t.get("error") is None]
    audible = [t["audio_ready_latency_seconds"] for t in session["turns"]
               if t.get("audio_ready_latency_seconds") is not None]
    data = {
        "test_id": session["test_id"],
        "test_name": session["test_name"],
        "requirements_to_evaluate": session["requirements_to_evaluate"],
        "started": session["started"],
        "experiment": "direct_api_generation_no_translation_with_shona_tts",
        "model": MODEL,
        "translation_model": None,
        "translation_used": False,
        "tts_model": TTS_MODEL,
        "tts_device": TTS_DEVICE,
        "tts_startup_warmup_seconds": TTS_WARMUP_SECONDS,
        "language_detection_model": "facebook/fasttext-language-identification",
        "reasoning_effort": "low",
        "api_max_retries": 0,
        "latency_definition": "text input until Sol API response, including detection and network; excludes TTS",
        "audio_ready_latency_definition": "text input until Shona WAV saved, excludes browser delay/playback duration",
        "average_latency_seconds": round(sum(completed) / len(completed), 3) if completed else None,
        "average_audio_ready_latency_seconds": round(sum(audible) / len(audible), 3) if audible else None,
        "estimated_total_cost_usd": round(session["estimated_total_cost_usd"], 6),
        "estimated_cost_note": "Approximate uncached-token estimate; actual API billing may differ",
        "max_session_estimated_usd": MAX_SESSION_ESTIMATED_USD,
        "profile": session["profile"],
        "turns": session["turns"],
    }
    with open(session["json_path"], "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    with open(session["transcript_path"], "a", encoding="utf-8") as f:
        f.write(f"\nTURN {turn['turn_number']} [{turn['chosen_language']}]\n")
        f.write(f"USER: {turn['user_input']}\nREACHY: {turn['reachy_response']}\n")
        f.write(f"Latency by stage: {json.dumps(turn['latency_by_stage_seconds'])}\n")
        f.write(f"Text ready: {turn['response_latency_seconds']}s; ")
        f.write(f"Audio ready: {turn['audio_ready_latency_seconds']}s\n")
        f.write(f"Cost estimate (USD): {turn['estimated_cost_usd']}\n")
        if turn.get("error"):
            f.write(f"API error: {turn['error']}\n")
        if turn.get("tts_error"):
            f.write(f"TTS error: {turn['tts_error']}\n")


def generate_reply(message, chat_history, session, test_id, test_name,
                   fr_numbers, preferred_name, preferred_language,
                   accessibility, interests, approved_profile, language_mode):
    """Return (text reply, audio path, updated session, status) for one turn."""
    if not message or not message.strip():
        return "Please type a message.", None, session, "No message"
    if session is None or not chat_history:
        session = start_session(test_id, test_name, fr_numbers, preferred_name,
                                preferred_language, accessibility, interests, approved_profile)

    # Safeguards are per session, not a guarantee against charges or API overage.
    if (len(session["turns"]) >= MAX_SESSION_TURNS or
            session["estimated_total_cost_usd"] >= MAX_SESSION_ESTIMATED_USD):
        return ("Session test limit reached. Clear the conversation to start another test.",
                None, session, "Test limit reached; no API request made")

    turn_no = len(session["turns"]) + 1
    start = time.perf_counter()
    times = {"detect": 0.0, "sol_api": 0.0}
    chosen = session["last_language"]
    predicted, confidence, reliable = "unknown", 0.0, False
    error_text = None
    reply = ""
    input_tokens, output_tokens, estimated_cost, model_returned = None, None, None, None

    try:
        stage = time.perf_counter()
        chosen, predicted, confidence, reliable = detect_language(message, session["last_language"])
        times["detect"] = time.perf_counter() - stage
        if language_mode in LANG_CODE:
            chosen = LANG_CODE[language_mode]
            override = True
        else:
            override = False
        chosen_name = CODE_TO_NAME[chosen]
        instructions = build_instructions(chosen_name, session["profile"])
        # ONE API call per turn; all history is in its original language.
        stage = time.perf_counter()
        result = api_client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=session["history"] + [{"role": "user", "content": message}],
            reasoning={"effort": "low"},
            text={"verbosity": "low"},
            max_output_tokens=450,
        )
        times["sol_api"] = time.perf_counter() - stage
        reply = result.output_text.strip()
        if not reply:
            raise RuntimeError(f"Model returned no visible response (status={result.status}).")
        model_returned = result.model
        usage = result.usage
        if usage is not None:
            input_tokens, output_tokens = usage.input_tokens, usage.output_tokens
        if input_tokens is not None and output_tokens is not None:
            estimated_cost = ((input_tokens * INPUT_USD_PER_MILLION +
                               output_tokens * OUTPUT_USD_PER_MILLION) / 1_000_000)
            session["estimated_total_cost_usd"] += estimated_cost
        session["history"].extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ])
        session["last_language"] = chosen
        status = (f"{chosen_name} | detected {predicted} ({confidence:.2f})" +
                  (" | manual language selection" if override else
                   " | fallback to previous/profile language" if not reliable else ""))
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print("Sol response error:", error_text)
        reply = ("Pamusoroi, pane dambudziko pakupindura. Edzai zvakare."
                 if chosen == "sna_Latn" else
                 "I'm sorry, there's a problem responding right now. Please try again.")
        status = "API error — check VS Code terminal"

    text_latency = time.perf_counter() - start
    audio_path, tts_seconds, audio_seconds, audio_ready_seconds, tts_error = None, None, None, None, None
    if error_text is None and chosen == "sna_Latn":
        candidate = AUDIO_DIR / f"Sol_Shona_turn_{turn_no}_{uuid.uuid4().hex[:12]}.wav"
        try:
            audio_path, tts_seconds, audio_seconds = synthesize_shona(reply, candidate)
            audio_ready_seconds = time.perf_counter() - start
            status += f" | Shona TTS {tts_seconds:.2f}s"
        except Exception as exc:
            tts_error = f"{type(exc).__name__}: {exc}"
            print("Shona TTS error:", tts_error)
            status += " | TTS error — see terminal"
    elif error_text is None:
        status += " | English speech not enabled"

    turn = {
        "turn_number": turn_no,
        "timestamp": datetime.now().isoformat(),
        "processing_mode": "direct_sol_api",
        "user_input": message,
        "detected_language": predicted,
        "detection_confidence": round(confidence, 4),
        "chosen_language": CODE_TO_NAME.get(chosen, chosen),
        "language_mode": language_mode,
        "used_language_fallback": not reliable if language_mode == "Auto (detect)" else False,
        "reachy_response": reply,
        "model_returned": model_returned,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": round(estimated_cost, 6) if estimated_cost is not None else None,
        "estimated_cumulative_cost_usd": round(session["estimated_total_cost_usd"], 6),
        "response_latency_seconds": round(text_latency, 3),
        "latency_by_stage_seconds": {k: round(v, 3) for k, v in times.items()},
        "tts_latency_seconds": round(tts_seconds, 3) if tts_seconds is not None else None,
        "tts_audio_duration_seconds": round(audio_seconds, 3) if audio_seconds is not None else None,
        "audio_ready_latency_seconds": round(audio_ready_seconds, 3) if audio_ready_seconds is not None else None,
        "tts_audio_path": audio_path,
        "tts_error": tts_error,
        "error": error_text,
    }
    save_turn(session, turn)
    print(f"Turn {turn_no} | {status} | text {text_latency:.2f}s" +
          (f" | audio ready {audio_ready_seconds:.2f}s" if audio_ready_seconds is not None else "") +
          f" | estimated session cost ${session['estimated_total_cost_usd']:.4f}")
    return reply, audio_path, session, status


with gr.Blocks(title="Reachy Aged Care Companion — Sol + Shona TTS") as demo:
    gr.Markdown("# Reachy Aged Care Companion — Sol + Shona TTS")
    gr.Markdown("**Experimental prototype.** Shona and English text supported, "
                "Shona speech output enabled. NO speech recognition yet. "
                "Each sent message calls a **paid API**; all entered text and included "
                "profile fields are transmitted to OpenAI. "
                "Use **fictional/synthetic data only** for these tests.")

    session_state = gr.State(None)
    chatbot = gr.Chatbot(type="messages", label="Reachy", height=480)
    message_box = gr.Textbox(label="Message Reachy", placeholder="Type English or Shona and press Enter...", lines=2)
    with gr.Row():
        send_button = gr.Button("Send (paid API call)", variant="primary")
        clear_button = gr.Button("Clear conversation")
    with gr.Row():
        language_mode = gr.Dropdown(choices=["Auto (detect)", "Shona", "English"],
                                    value="Auto (detect)", label="Response language")
        language_status = gr.Textbox(label="Language / speech / latency status", interactive=False)
    speech_player = gr.Audio(label="Reachy speaking Shona", interactive=False,
                             type="filepath", autoplay=True, show_download_button=True)

    with gr.Accordion("Research session and fictional resident profile", open=False):
        test_id = gr.Textbox(label="Test ID", placeholder="e.g. CT-01")
        test_name = gr.Textbox(label="Test Name", placeholder="e.g. Loneliness Support Test")
        fr_numbers = gr.Textbox(label="Functional Requirements to Evaluate", placeholder="FR02, FR04")
        preferred_name = gr.Textbox(label="Preferred Name (fictional)", placeholder="e.g. Margaret")
        preferred_language = gr.Dropdown(choices=["English", "Shona"], value="English",
                                         label="Preferred Language (fallback if detection uncertain)")
        accessibility_settings = gr.Textbox(label="Accessibility settings", placeholder="e.g. simpler language")
        interests = gr.Textbox(label="Known interests", placeholder="e.g. gardening, family")
        approved_profile_info = gr.Textbox(label="Fictional profile/memory information", lines=2)

    def on_send(message, chat_history, state, test_id_v, test_name_v, fr_v,
                name_v, preferred_lang_v, accessibility_v, interests_v, profile_v,
                language_mode_v):
        if not (message or "").strip():
            return chat_history, state, "", "", None
        reply, audio_path, new_state, status = generate_reply(
            message, chat_history, state, test_id_v, test_name_v, fr_v,
            name_v, preferred_lang_v, accessibility_v, interests_v, profile_v,
            language_mode_v)
        updated = list(chat_history or []) + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return updated, new_state, status, "", audio_path

    inputs = [message_box, chatbot, session_state, test_id, test_name, fr_numbers,
              preferred_name, preferred_language, accessibility_settings, interests,
              approved_profile_info, language_mode]
    outputs = [chatbot, session_state, language_status, message_box, speech_player]
    send_button.click(on_send, inputs=inputs, outputs=outputs)
    message_box.submit(on_send, inputs=inputs, outputs=outputs)
    clear_button.click(lambda: ([], None, "", "", None), outputs=outputs, queue=False)


def main():
    global api_client
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is missing. Set it securely in this PowerShell session; "
            "do not paste it into this Python file."
        )
    api_client = OpenAI(timeout=60.0, max_retries=0)
    warm_up_tts()
    print(f"Ready: {MODEL}, {TTS_MODEL}. No API calls at startup.", flush=True)
    demo.queue().launch(share=False, allowed_paths=[str(AUDIO_DIR)])


if __name__ == "__main__":
    main()
