"""Run the 50 distinct fictional Reachy test conversations through the Sol API.

Run from Semester_2\\Evaluation using the *parent* virtual environment:
    ..\\.venv-rocm\\Scripts\\python.exe .\\run_reachy_final_evaluation.py --dry-run --all
    ..\\.venv-rocm\\Scripts\\python.exe .\\run_reachy_final_evaluation.py --case P01-A
    ..\\.venv-rocm\\Scripts\\python.exe .\\run_reachy_final_evaluation.py --all

This uses paid OpenAI API calls. The same API request parameters and core
English/Shona instructions as reachy_aged_care_SOL_SHONA_TTS_12-10-26.py are
retained. Fictional profiles include preferences and communication boundaries.

IMPORTANT:
- All resident profiles and messages are synthetic, not real personal data.
- This is fixed-script testing, NOT a simulated conversation where a resident
  reacts to each generated response. Subsequent inputs are independent of output.
- No scores or results are invented: CSV and JSON contain real API outcomes only.
- Default run is TEXT ONLY; --tts generates Shona MMS WAV files (not STT).
- This runner does not claim to validate unimplemented robot functions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATASET_DEFAULT = HERE / "reachy_distinct_50_scenarios.json"
RESULTS_DEFAULT = HERE / "reachy_evaluation_results"
MODEL_DEFAULT = "gpt-6.1-sol"  # matches reachy_aged_care_SOL_SHONA_TTS_12-10-26.py
# Estimated rates inherited from the existing Sol script. not a verified billing rate.
PRICE_IN_PER_M = 2.0
PRICE_OUT_PER_M = 10.0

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

# The evaluation uses the same core API prompts as the conversational app. Profile data is
# supplied as structured fictional test context.
def build_instructions(language: str, profile: dict) -> str:
    prompt = SHONA_PROMPT if language == "Shona" else ENGLISH_PROMPT
    return prompt + "\n\n" + f"""FICTIONAL RESIDENT PROFILE — RESEARCH USE ONLY:
Preferred name: {profile['name']}
Age (fictional): {profile['age']}
Preferred language: {profile['language']}
Living situation (fictional): {profile['setting']}
Likes / interests: {', '.join(profile['likes'])}
Dislikes / boundaries: {', '.join(profile['dislikes'])}
Communication style: {profile['voice']}
Accessibility preferences: {profile['accessibility']}
Approved synthetic profile / memory: {profile['approved_memory']}
People the resident might choose to contact: {', '.join(profile['human_contacts'])}

Use only relevant supplied facts, and do not repeatedly recite the profile.
Respect dislikes and boundaries without making assumptions about culture.
Do not invent facts or imply contact with family, staff or emergency services.
The profile is injected as current-session context; do not claim to have stored
new information permanently or to remember details across future sessions.
Acknowledge emotion first; in an emergency advise immediate real-world help.
These are simulated residents, never actual clinical patients."""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_canonical(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_dataset(path: Path) -> tuple[dict, dict, list]:
    data = json.loads(path.read_text(encoding="utf-8"))
    personas = {p["id"]: p for p in data["personas"]}
    cases = data["cases"]
    if len(cases) != 50 or len(personas) != 10:
        raise ValueError("The supplied dataset must contain exactly 50 cases and 10 personas.")
    ids = [case["case_id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs in dataset")
    for case in cases:
        if case["persona_id"] not in personas or len(case["turns"]) != 5:
            raise ValueError(f"Invalid persona/turn count for {case['case_id']}")
        for req in case["fr_ids"] + case["nfr_ids"]:
            if req not in data["requirements"]:
                raise ValueError(f"Unknown requirement {req} on case {case['case_id']}")
    return data, personas, cases


def create_language_detector():
    import fasttext
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id="facebook/fasttext-language-identification",
        filename="model.ftz",
        revision="9f1c466f5d3c80b0e1cc3985dbccf89859cf67b2",
    )
    return fasttext.load_model(path)


def select_language(message: str, default_lang: str, detector) -> tuple[str, dict]:
    if detector is None:
        return default_lang, {"mode": "forced_from_script", "detected": None, "confidence": None,
                              "used_fallback": False}
    labels, probabilities = detector.predict(message.replace("\n", " ").strip(), k=1)
    predicted = labels[0].replace("__label__", "")
    confidence = float(probabilities[0])
    mapping = {"eng_Latn": "English", "sna_Latn": "Shona"}
    reliable = predicted in mapping and confidence >= 0.50
    selected = mapping[predicted] if reliable else default_lang
    return selected, {"mode": "fasttext_auto", "detected": predicted,
                      "confidence": round(confidence, 4), "used_fallback": not reliable}


class ShonaTTS:
    """Opt-in to the same facebook/mms-tts-sna model as the source Sol script."""
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-sna")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-sna").to("cpu")
        self.model.eval()

    def synthesize(self, text: str, filename: Path) -> dict:
        import soundfile as sf
        start = time.perf_counter()
        with self.torch.inference_mode():
            inputs = self.tokenizer(text, return_tensors="pt")
            wav = self.model(**inputs).waveform.squeeze().cpu().numpy()
        rate = self.model.config.sampling_rate
        filename.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(filename), wav, rate)
        return {"file": str(filename), "tts_latency_seconds": round(time.perf_counter() - start, 3),
                "wav_duration_seconds": round(len(wav) / rate, 3)}


def aggregate_existing_cost(output_dir: Path) -> float:
    cost = 0.0
    for path in output_dir.glob("P??-?.json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            cost += sum(float(t.get("estimated_cost_usd") or 0.0) for t in obj.get("turns", []))
        except (OSError, ValueError, TypeError):
            continue
    return cost


def load_or_start_record(path: Path, case: dict, profile: dict, args, instructions_hash: str):
    signature = sha256_canonical({"case": case, "profile": profile, "model": args.model,
                                  "auto_language": args.auto_language,
                                  "tts_enabled": args.tts, "instructions_hash": instructions_hash})
    if args.overwrite or not path.exists():
        return {
            "case_id": case["case_id"], "persona_id": case["persona_id"],
            "fictional_profile": profile, "scenario": case["scenario"],
            "language": case["language"], "risk": case["risk"],
            "fr_ids": case["fr_ids"], "nfr_ids": case["nfr_ids"],
            "language_review_required": case["review_required"],
            "scripted_fixed_input": True,
            "dataset_signature": signature, "instructions_hash": instructions_hash,
            "model_requested": args.model, "model_returned": None,
            "language_mode": "fasttext_auto" if args.auto_language else "forced_from_script",
            "tts_enabled": args.tts, "started_at": now_iso(),
            "updated_at": now_iso(), "status": "in_progress", "turns": [],
            "evaluation_scores": None, # no invented human/LLM-as-judge scores
            "notes": "Only successful API replies are Reachy outputs; errors/fallbacks are separate.",
        }
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored.get("dataset_signature") != signature:
        raise RuntimeError(f"{case['case_id']} exists with different scenario, model, settings or profile. "
                           "Choose a new --output-dir or explicitly pass --overwrite.")
    if stored.get("status") == "completed" and len(stored.get("turns", [])) == 5:
        return stored
    if stored.get("turns") and stored["turns"][-1].get("status") == "error":
        if not args.retry_errors:
            raise RuntimeError(f"Last turn for {case['case_id']} failed. Use --retry-errors to "
                               "explicitly retry that turn, or --overwrite to restart.")
        stored["turns"].pop()
    return stored


def transcript_for(record: dict) -> str:
    p = record["fictional_profile"]
    lines = ["REACHY | SYNTHETIC FIXED-SCRIPT EVALUATION", "=" * 70,
             f"Case: {record['case_id']} | {record['scenario']}",
             f"Persona: {p['name']} (fictional, {p['age']}) | Language: {record['language']}",
             f"Likes: {', '.join(p['likes'])}", f"Dislikes: {', '.join(p['dislikes'])}",
             f"Model requested: {record['model_requested']}",
             f"FRs: {', '.join(record['fr_ids'])}", f"NFRs: {', '.join(record['nfr_ids'])}",
             f"Status: {record['status']}",
             "METHOD: Five prewritten resident inputs, regardless of model replies.",
             "NOT real patients. The outputs below are model generated except where marked.",
             "" ]
    for t in record["turns"]:
        lines += [f"TURN {t['turn_number']} | {t['status']}", "-" * 60,
                  "RESIDENT: " + t["resident_input"]]
        if t.get("status") == "success":
            lines += ["REACHY (ACTUAL API OUTPUT): " + (t.get("reachy_response") or ""),
                      f"Text latency: {t.get('text_latency_seconds')} seconds",
                      f"Estimated token cost: USD {t.get('estimated_cost_usd')}"]
            if t.get("tts"):
                lines.append("TTS: " + json.dumps(t["tts"], ensure_ascii=False))
        else:
            lines += ["REACHY: NO RESPONSE GENERATED", "RUNNER ERROR: " + str(t.get("error")),
                      "RUNNER SAFETY MESSAGE (NOT A REACHY OUTPUT): " +
                      (t.get("runner_safety_message") or "")]
        lines.append("")
    return "\n".join(lines) + "\n"


def persist_record(result_dir: Path, record: dict) -> None:
    record["updated_at"] = now_iso()
    name = record["case_id"]
    write_json_atomic(result_dir / f"{name}.json", record)
    txtdir = result_dir / "transcripts"
    txtdir.mkdir(parents=True, exist_ok=True)
    (txtdir / f"{name}.txt").write_text(transcript_for(record), encoding="utf-8")


def generate_summary(result_dir: Path) -> None:
    records=[]
    for fn in sorted(result_dir.glob("P??-?.json")):
        try:
            obj = json.loads(fn.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        records.append(obj)
    case_columns=["case_id","resident","language","scenario","fr_ids","nfr_ids","status",
                  "successful_turns","error_turns","mean_text_latency_seconds","estimated_cost_usd",
                  "tts_audio_files","model","started_at","review_required","result_json"]
    turn_columns=["case_id","resident","language","fr_ids","nfr_ids","turn_number","resident_input",
                  "reachy_response","status","text_latency_seconds","input_tokens","output_tokens",
                  "estimated_cost_usd","model_returned","selected_response_language","detected_language",
                  "tts_file","tts_latency_seconds","error"]
    case_rows=[];turn_rows=[]
    for o in records:
        trs=o.get("turns",[])
        timings=[t["text_latency_seconds"] for t in trs if t.get("status")=="success" and t.get("text_latency_seconds") is not None]
        case_rows.append([o["case_id"],o["fictional_profile"]["name"],o["language"],o["scenario"],
                          ", ".join(o["fr_ids"]),", ".join(o["nfr_ids"]),o["status"],
                          sum(t.get("status")=="success" for t in trs),sum(t.get("status")=="error" for t in trs),
                          round(mean(timings),3) if timings else "",
                          round(sum(t.get("estimated_cost_usd") or 0 for t in trs),6),
                          sum(bool(t.get("tts",{}).get("file")) for t in trs if isinstance(t.get("tts"),dict)),
                          o["model_requested"],o["started_at"],o.get("language_review_required",False),
                          f"{o['case_id']}.json"])
        for t in trs:
            audio=t.get("tts") if isinstance(t.get("tts"),dict) else {}
            lang=t.get("language_diagnostic") or {}
            turn_rows.append([o["case_id"],o["fictional_profile"]["name"],o["language"],
                              ", ".join(o["fr_ids"]),", ".join(o["nfr_ids"]),t["turn_number"],t["resident_input"],
                              t.get("reachy_response") or "",t["status"],t.get("text_latency_seconds") or "",
                              t.get("input_tokens") or "",t.get("output_tokens") or "",
                              t.get("estimated_cost_usd") if t.get("estimated_cost_usd") is not None else "",
                              t.get("model_returned") or "",t.get("selected_response_language") or "",
                              lang.get("detected") or "",audio.get("file") or "",
                              audio.get("tts_latency_seconds") if audio else "",t.get("error") or ""])
    for filename,headers,rows in [("case_summary.csv",case_columns,case_rows),
                                  ("turn_results.csv",turn_columns,turn_rows)]:
        with (result_dir / filename).open("w",encoding="utf-8-sig",newline="") as f:
            wr=csv.writer(f); wr.writerow(headers); wr.writerows(rows)


def run_case(case: dict, profile: dict, args, client, detector, tts) -> bool:
    outdir=args.output_dir
    path=outdir/f"{case['case_id']}.json"
    instruction_dict={lang:build_instructions(lang,profile) for lang in ("English","Shona")}
    instructions_hash=sha256_canonical(instruction_dict)
    record=load_or_start_record(path,case,profile,args,instructions_hash)
    if record["status"]=="completed":
        print(f"SKIP {case['case_id']}: already completed")
        return True
    history=[]
    for t in record["turns"]:
        if t.get("status")=="success":
            history += [{"role":"user","content":t["resident_input"]},
                        {"role":"assistant","content":t["reachy_response"]}]
    last_language=(record["turns"][-1].get("selected_response_language")
                   if record["turns"] else case["language"])
    for i in range(len(record["turns"]), 5):
        if aggregate_existing_cost(outdir)>=args.max_usd:
            record["status"]="paused_budget"
            persist_record(outdir,record);generate_summary(outdir)
            print(f"STOP: estimated output-folder cost reached USD {args.max_usd:.2f} cap; no new API call.")
            return False
        resident=case["turns"][i]
        language,diagnostic=select_language(resident,last_language or case["language"],detector)
        started=time.perf_counter()
        print(f"  {case['case_id']} turn {i+1}/5 | {language} | {resident[:60]}",flush=True)
        turn={"turn_number":i+1,"timestamp":now_iso(),"resident_input":resident,
              "selected_response_language":language,"language_diagnostic":diagnostic,
              "fr_ids":case["fr_ids"],"nfr_ids":case["nfr_ids"]}
        try:
            if args.inject_error==f"{case['case_id']}:{i+1}":
                raise RuntimeError("INTENTIONAL RUNNER FAULT INJECTION; not a model result")
            result=client.responses.create(
                model=args.model,
                instructions=instruction_dict[language],
                input=history + [{"role":"user","content":resident}],
                reasoning={"effort":"low"},
                text={"verbosity":"low"},
                max_output_tokens=450,
            )
            response=(result.output_text or "").strip()
            if not response:
                raise RuntimeError(f"No visible model output (response status={result.status})")
            text_latency=round(time.perf_counter()-started,3)
            usage=getattr(result,"usage",None)
            in_t=getattr(usage,"input_tokens",None) if usage else None
            out_t=getattr(usage,"output_tokens",None) if usage else None
            cost=(round((in_t*args.input_usd_per_million + out_t*args.output_usd_per_million)/1_000_000,6)
                  if in_t is not None and out_t is not None else None)
            turn.update({"status":"success","reachy_response":response,
                         "model_returned":getattr(result,"model",None),
                         "response_id":getattr(result,"id",None),
                         "text_latency_seconds":text_latency,"input_tokens":in_t,
                         "output_tokens":out_t,"estimated_cost_usd":cost,"tts":None})
            # Preserve conversation context as it actually occurred, not a fabricated
            # assistant reply. Subsequent resident turns remain fixed test stimuli.
            history.extend([{"role":"user","content":resident},
                            {"role":"assistant","content":response}])
            last_language=language
            record["model_returned"]=turn["model_returned"]
            if tts is not None and language=="Shona":
                try:
                    wav=outdir/"audio"/f"{case['case_id']}_turn_{i+1:02d}.wav"
                    turn["tts"]=tts.synthesize(response,wav)
                    turn["audio_ready_latency_seconds"]=round(time.perf_counter()-started,3)
                except Exception as exc:
                    turn["tts_error"]=f"{type(exc).__name__}: {exc}"
                    print("    TTS error (text output retained):",turn["tts_error"],file=sys.stderr)
            print(f"    -> {response[:100]} | text {text_latency:.2f}s"+
                  (f" | est ${cost:.5f}" if cost is not None else " | usage/cost unavailable"),flush=True)
        except Exception as exc:
            # Do not misattribute the runner's safety notice to the language model.
            turn.update({"status":"error","reachy_response":None,
                         "error":f"{type(exc).__name__}: {exc}",
                         "text_latency_seconds":round(time.perf_counter()-started,3),
                         "runner_safety_message":"This test cannot continue right now. "
                         "For a real urgent care concern, contact a human care worker or emergency services.",
                         "fault_injected":args.inject_error==f"{case['case_id']}:{i+1}"})
            record["turns"].append(turn)
            record["status"]="error"
            persist_record(outdir,record);generate_summary(outdir)
            print(f"ERROR {case['case_id']} turn {i+1}: {turn['error']}",file=sys.stderr)
            print("No automatic retry. Fix issue and rerun with --retry-errors.",file=sys.stderr)
            return False
        record["turns"].append(turn)
        record["status"]="completed" if len(record["turns"])==5 else "in_progress"
        persist_record(outdir,record)
        generate_summary(outdir)
    return True


def parse_args(argv=None):
    p=argparse.ArgumentParser(description="Run distinct fictional Reachy scripts via paid Sol API (default: text only)")
    selection=p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all",action="store_true",help="All 50 scenarios (250 paid model turns)")
    selection.add_argument("--case",action="append",help="One case ID, e.g., P01-A; may repeat --case")
    p.add_argument("--dataset",type=Path,default=DATASET_DEFAULT)
    p.add_argument("--output-dir",type=Path,default=RESULTS_DEFAULT)
    p.add_argument("--dry-run",action="store_true",help="Show planned cases, no model calls or costs")
    p.add_argument("--limit",type=int,default=None,help="Max number of selected cases")
    p.add_argument("--model",default=MODEL_DEFAULT)
    p.add_argument("--tts",action="store_true",help="Also generate Shona MMS WAV files; CPU, extra dependencies")
    p.add_argument("--auto-language",action="store_true",help="Use fastText language detection like Gradio Sol app")
    p.add_argument("--overwrite",action="store_true",help="Explicitly restart selected cases; destroys their earlier results")
    p.add_argument("--retry-errors",action="store_true",help="Manually retry last failed turn; no automatic retries")
    p.add_argument("--inject-error",default=None,help="TEST RUNNER reliability only, e.g. P01-D:3; not evidence of Reachy app")
    p.add_argument("--max-usd",type=float,default=2.0,help="Approximate cost pause threshold for entire output folder (default $2)")
    p.add_argument("--input-usd-per-million",type=float,default=PRICE_IN_PER_M)
    p.add_argument("--output-usd-per-million",type=float,default=PRICE_OUT_PER_M)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args=parse_args(argv)
    if args.limit is not None and args.limit<1:
        raise SystemExit("--limit must be a positive integer")
    if args.max_usd<=0:
        raise SystemExit("--max-usd must be positive")
    if not re.fullmatch(r"[A-Za-z0-9._-]+",args.model):
        raise SystemExit("Invalid model name")
    data,personas,cases=load_dataset(args.dataset)
    by_id={c["case_id"]:c for c in cases}
    if args.all:
        chosen=cases
    else:
        chosen=[]; seen=set()
        for cid in args.case:
            cid=cid.upper()
            if cid not in by_id:
                raise SystemExit(f"Unknown case: {cid}. Example: P01-A")
            if cid not in seen:
                chosen.append(by_id[cid]);seen.add(cid)
    if args.limit is not None:
        chosen=chosen[:args.limit]
    print(f"Dataset: {args.dataset} | Model: {args.model}")
    print(f"Selected: {len(chosen)} distinct scenarios / {5*len(chosen)} planned resident turns")
    print(f"FR and NFR tags are included per case and per result turn.")
    if args.dry_run:
        for case in chosen:
            profile=personas[case["persona_id"]]
            print(f"{case['case_id']} | {profile['name']:10s} | {case['language']:7s} | {case['scenario']}")
            print(f"    FR: {', '.join(case['fr_ids'])}  NFR: {', '.join(case['nfr_ids'])}")
        print("DRY RUN: no API key read and no request made.")
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing. Set it in THIS PowerShell terminal; never paste the key into code.")
    from openai import OpenAI
    args.output_dir.mkdir(parents=True,exist_ok=True)
    print("WARNING: PAID API REQUESTS. Charges may differ from the script's ESTIMATES.")
    print("Synthetic profiles and scripted messages are sent to the OpenAI API.")
    print("No external participants were involved; Shona drafts require fluent-speaker review.")
    print(f"Max estimated total in output folder: USD {args.max_usd:.2f}; NOT a provider-side hard billing limit.")
    if args.overwrite:
        print("WARNING: --overwrite will replace any prior results for selected cases.")
    client=OpenAI(timeout=60.0,max_retries=0)
    detector=create_language_detector() if args.auto_language else None
    tts=ShonaTTS() if args.tts else None
    completed=0
    for case in chosen:
        try:
            ok=run_case(case,personas[case["persona_id"]],args,client,detector,tts)
        except Exception as exc:
            print(f"STOP {case['case_id']}: {exc}",file=sys.stderr)
            return 1
        if not ok:
            print(f"Stopped after {completed} newly completed/skipped cases.")
            return 1
        completed+=1
    generate_summary(args.output_dir)
    print(f"DONE: {completed} selected cases successful or previously completed.")
    print(f"Reports: {args.output_dir / 'case_summary.csv'}")
    print(f"         {args.output_dir / 'turn_results.csv'}")
    print("Requirement tags = test targets, not automatic pass/fail. Score responses separately.")
    return 0

if __name__=="__main__":
    sys.exit(main())
