# Data and provenance

The study used synthetic scenarios and resident profiles. Case IDs P01-A through P10-E correspond to ten fictional personas and five scenarios each. Each scenario contains five fixed resident turns. Repeated evaluation does not simulate a resident responding dynamically to the generated answer.

- `reachy_distinct_50_scenarios.json`: original scripted scenarios, requirements and fictional personas.
- `reachy_judge_personas.json`: profile input used by the LLM judge.
- `case_summary.csv` and `turn_results.csv`: actual 50-case and 250-turn model outputs and measurements, required by the judge.
- `judge_case_scores.csv`, `judge_turn_scores.csv`, `judge_aggregate_summary.csv`: observed automated ratings, not human scores.
- `shona_stt_results_18_recordings_WER_CER.csv`: observed Shona transcription experiment.

Only one five-turn Shona conversation (P08-A) received completed informal human text/audio ratings in the available questionnaire. There were no real aged-care residents in the fixed-script study.

Do not replace or round original results in research data files. Verify that shared artefacts are licensed and that all non-synthetic voice recordings have appropriate consent before publishing.
