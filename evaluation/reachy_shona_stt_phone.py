r"""Reachy Shona STT evaluation: phone microphone -> desktop ASR -> CSV.

Interactive Shona speech-recognition evaluation using a mobile microphone.
Model: manassehzw/sna-w2v-bert-2.0-asr.

From Semester_2/Evaluation in PowerShell:
    $env:REACHY_STT_PASSWORD = Read-Host "Set a temporary STT demo password"
    ..\.venv-rocm\Scripts\python.exe .\reachy_shona_stt_phone.py

Open the HTTPS gradio.live share link on your phone. Username: researcher.
Use only synthetic/self-recorded samples, not private resident or patient data.
"""

import argparse
import csv
import os
import statistics
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

MODEL_ID = "manassehzw/sna-w2v-bert-2.0-asr"
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "STT_results"
AUDIO_DIR = OUT_DIR / "audio"
RESULTS_CSV = OUT_DIR / "shona_stt_results.csv"

COLUMNS = [
    "recording_id", "timestamp_utc", "test_id", "speaker_code", "condition",
    "reference_text", "transcription", "reference_words", "edits", "wer",
    "audio_duration_seconds", "resample_seconds",
    "inference_seconds", "total_processing_seconds", "device", "model",
    "audio_file", "notes", "error",
]


def normalize_words(text: str) -> list[str]:
    """Simple, explicit word-level normalization (not a linguistic Shona tokenizer).

    Keep letters/digits including Unicode letters, lowercase, remove punctuation.
    Apply exactly the same normalization to reference and hypothesis. Record raw
    unmodified strings as well to make any problems auditable.
    """
    words = []
    for token in (text or "").casefold().split():
        token = "".join(c for c in token if c.isalnum() or c in "'-")
        token = token.strip("'-")
        if token:
            words.append(token)
    return words


def levenshtein_words(ref_words: list[str], hyp_words: list[str]) -> int:
    """Levenshtein edit distance: substitutions + deletions + insertions."""
    prev = list(range(len(hyp_words) + 1))
    for i, ref in enumerate(ref_words, start=1):
        curr = [i]
        for j, hyp in enumerate(hyp_words, start=1):
            curr.append(min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + (ref != hyp),  # substitution
            ))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, transcription: str):
    ref_words = normalize_words(reference)
    hyp_words = normalize_words(transcription)
    if not ref_words:
        return None, None, 0
    edits = levenshtein_words(ref_words, hyp_words)
    # WER can legitimately exceed 100% when many words are inserted.
    return edits / len(ref_words), edits, len(ref_words)


def append_csv(row):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existed = RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if not existed:
            writer.writeheader()
        writer.writerow(row)



def make_summary():
    """Summarise existing recordings without loading the model or modifying data."""
    if not RESULTS_CSV.exists():
        print("No results CSV yet. Run at least one successful phone test.")
        return
    with RESULTS_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    good = [r for r in rows if not r.get("error")]
    scored = [r for r in good if r.get("reference_words") and int(r["reference_words"]) > 0]
    def total_wer(items):
        denom = sum(int(r["reference_words"]) for r in items)
        edits = sum(int(r["edits"]) for r in items)
        return f"{100 * edits / denom:.1f}% ({edits} word edits / {denom} reference words)" if denom else "not available"
    def fmt_secs(items, key):
        vals = [float(r[key]) for r in items if r.get(key)]
        return f"{statistics.mean(vals):.2f}s (median {statistics.median(vals):.2f}s)" if vals else "n/a"
    lines = [
        "REACHY SHONA STT EXPERIMENT SUMMARY",
        f"Total submitted: {len(rows)}",
        f"Successful transcripts: {len(good)}",
        f"Failed tests: {len(rows) - len(good)}",
        f"Tests with supplied references: {len(scored)}",
        f"Corpus WER (all scored tests): {total_wer(scored)}",
        f"Model inference time mean/median: {fmt_secs(good, 'inference_seconds')}",
        f"Desktop processing time mean/median: {fmt_secs(good, 'total_processing_seconds')}",
        "Note: Mobile upload/network delay and microphone capture time are not included.",
        "Note: Corpus WER weights tests by the number of reference words.",
        "",
        "BY RECORDING CONDITION",
    ]
    for condition in sorted({r.get("condition", "") for r in rows}):
        group = [r for r in good if r.get("condition", "") == condition]
        subset = [r for r in scored if r.get("condition", "") == condition]
        lines.append(f"{condition or 'Unspecified'}: {len(group)} successful; "
                     f"corpus WER: {total_wer(subset)}; "
                     f"mean/median inference: {fmt_secs(group, 'inference_seconds')}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "stt_summary.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved report: {report_path}")

def launch_app(public: bool):
    import gradio as gr
    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, AutoModelForCTC

    password = os.environ.get("REACHY_STT_PASSWORD", "").strip()
    if public and len(password) < 8:
        raise SystemExit(
            "Public mode requires a password of at least 8 characters. In PowerShell:\n"
            '    $env:REACHY_STT_PASSWORD = Read-Host "Choose an STT link password"\n'
            "Then rerun this script. Don't post the public link or password."
        )

    print(f"Loading local Shona speech recognizer: {MODEL_ID}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForCTC.from_pretrained(MODEL_ID)
    model.eval()
    # Match the original standalone STT experiment; CPU is a reliable baseline.
    device = "cpu"
    model.to(device)
    model_lock = threading.Lock()
    save_lock = threading.Lock()

    def process(audio_path, reference, test_id, speaker, condition, notes):
        if not audio_path:
            return "", "Please record or upload a clip first.", "", ""

        uid = "STT_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        row = {key: "" for key in COLUMNS}
        row.update({"recording_id": uid, "timestamp_utc": now,
                    "test_id": (test_id or "").strip(),
                    "speaker_code": (speaker or "S01").strip(),
                    "condition": condition or "Quiet room",
                    "reference_text": (reference or "").strip(),
                    "notes": (notes or "").strip(),
                    "device": device, "model": MODEL_ID})
        start = time.perf_counter()
        try:
            stage = time.perf_counter()
            samples, _ = librosa.load(str(audio_path), sr=16000, mono=True)
            resample_seconds = time.perf_counter() - stage
            duration = len(samples) / 16000
            if not 0.4 <= duration <= 45:
                raise ValueError("Use a speech recording between 0.4 and 45 seconds.")

            # Keep the actual waveform used by ASR for reproducibility.
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            saved_audio = AUDIO_DIR / f"{uid}.wav"
            sf.write(saved_audio, samples, 16000, subtype="PCM_16")

            with model_lock:
                stage = time.perf_counter()
                inputs = processor(samples, sampling_rate=16000, return_tensors="pt")
                with torch.inference_mode():
                    logits = model(**inputs).logits
                predicted_ids = torch.argmax(logits, dim=-1)
                hypothesis = processor.batch_decode(predicted_ids)[0].strip()
                inference_seconds = time.perf_counter() - stage

            wer, edits, reference_words = compute_wer(reference, hypothesis)
            row.update({
                "transcription": hypothesis,
                "reference_words": reference_words,
                "edits": edits if edits is not None else "",
                "wer": round(wer, 5) if wer is not None else "",
                "audio_duration_seconds": round(duration, 3),
                "resample_seconds": round(resample_seconds, 3),
                "inference_seconds": round(inference_seconds, 3),
                "total_processing_seconds": round(time.perf_counter() - start, 3),
                "audio_file": str(saved_audio.relative_to(ROOT)),
            })
            result = (
                f"**WER:** {wer * 100:.1f}% ({edits} word edits / {reference_words} reference words). "
                "Lower is better."
                if wer is not None else
                "**WER:** Not calculated. Enter the exact words you spoke as the reference."
            )
            metrics = (
                f"{result}\n\n"
                f"**Audio length:** {duration:.2f} s  |  "
                f"**Model inference:** {inference_seconds:.2f} s  |  "
                f"**Preprocessing:** {resample_seconds:.2f} s  |  "
                f"**Full desktop processing:** {row['total_processing_seconds']:.2f} s\n\n"
                "Phone upload/network delay is **not** included in these timings."
            )
            status = f"Saved {uid} in `STT_results/shona_stt_results.csv` and `STT_results/audio/`."
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["total_processing_seconds"] = round(time.perf_counter() - start, 3)
            metrics = "The test failed. See status below and the desktop terminal."
            status = f"ERROR: {row['error']}"
        with save_lock:
            append_csv(row)
        return row["transcription"], metrics, status, ""

    with gr.Blocks(title="Reachy — Shona Speech Recognition Test") as demo:
        gr.Markdown("# Reachy · Shona STT evaluation")
        gr.Markdown(
            "**Record Shona speech using your phone, then select Transcribe + Save.** "
            "Your desktop runs the model, not your phone. "
            "Use only synthetic/self-recorded speech; this demo is not for real resident data."
        )
        with gr.Row():
            test_id = gr.Textbox(label="Test ID", value="STT-01", placeholder="STT-01")
            speaker = gr.Textbox(label="Anonymous speaker code", value="S01")
        condition = gr.Dropdown(
            ["Quiet room", "Background conversation", "Outdoor/noisy", "Longer distance", "Other"],
            value="Quiet room", label="Recording condition",
        )
        reference = gr.Textbox(
            label="Reference transcript (exact words you intend to say)",
            placeholder="Type the Shona sentence before you record. WER is based on this text.",
            lines=2,
        )
        audio = gr.Audio(
            label="Phone microphone (or upload an audio file)",
            sources=["microphone", "upload"], type="filepath",
        )
        notes = gr.Textbox(label="Notes (optional)", lines=1,
                           placeholder="e.g. fast speech, phone 30 cm away")
        go = gr.Button("Transcribe + Save test", variant="primary")
        transcription = gr.Textbox(label="ASR transcription (as produced by the model)", lines=3)
        metrics = gr.Markdown("Your WER and latency will appear here.")
        status = gr.Markdown("")
        go.click(
            process,
            inputs=[audio, reference, test_id, speaker, condition, notes],
            outputs=[transcription, metrics, status, notes],
            concurrency_limit=1,
        )
        gr.Markdown(
            "**Requirements covered:** FR-02 (speech input: STT component), FR-04 "
            "(Shona recognition evidence), NFR-01 (voice interface), NFR-02 "
            "(processing latency), NFR-05 (error handling). "
            "NFR-03 privacy needs a separate access/retention review. "
            "This does **not** establish complete FR-02, FR-07 or full speech-to-speech integration."
        )

    print("STT recordings and logs are saved locally under:", OUT_DIR, flush=True)
    print("Phone access uses the public HTTPS gradio.live URL printed below.", flush=True)
    demo.queue().launch(
        share=public,
        auth=("researcher", password) if public else None,
        show_error=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Reachy Shona STT phone microphone testing")
    parser.add_argument("--local", action="store_true", help="Do not create a public link")
    parser.add_argument("--self-test", action="store_true", help="Test scoring helpers; does not load model")
    parser.add_argument("--summary", action="store_true", help="Summarise CSV; does not load model")
    args = parser.parse_args()
    if args.self_test:
        assert compute_wer("ndiri kunzwa zvakanaka", "ndiri kunzwa zvakanaka") == (0, 0, 3)
        assert compute_wer("ndiri kunzwa zvakanaka", "ndiri zvakanaka") == (1 / 3, 1, 3)
        assert compute_wer("Mangwanani, Reachy!", "mangwanani reachy") == (0, 0, 2)
        assert compute_wer("", "anything") == (None, None, 0)
        print("WER helper checks passed. No model loaded and no recordings processed.")
        return
    if args.summary:
        make_summary()
        return
    launch_app(public=not args.local)


if __name__ == "__main__":
    main()
