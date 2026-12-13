# Accuracy experiment

Measures how much answer accuracy changes when the vision encoder of Qwen2-VL runs on the device
(8-bit weights and activations) and its output is compressed before transmission.
All tables and conclusions are in `RESULT.md`.

## Layout

| Path | Content |
|---|---|
| `RESULT.md` | Every measured table, with the judgement drawn from it. Section S holds the 72B runs. |
| `src/` | `exp.py`, `exp2.py`: measurement (`calib*`, `run`). `analyze*.py`: paired comparison, bootstrap interval, exact test. `lmms_vqa_eval_metric.py`: VQA scoring taken from lmms-eval. |
| `runs/2b-7b/` | Scripts as they ran on the lab server (RTX A4000 16GB): `run_all.sh` for the first tables, then `stepAB.sh` to `stepR.sh`. The letter is the section of `RESULT.md` (`stepN.sh` is the native-resolution check of TextVQA). |
| `runs/72b/` | `step72.sh`, `step72b.sh`: scripts as they ran on a rented A100 80GB. `step72b.sh` was stopped after its TextVQA stage. `an72.sh`: recomputes the tables of section S from `results/`. |
| `logs/2b-7b/`, `logs/72b/` | Output of those scripts. `NIGHT.log` and `NIGHT72.log` have one line per stage with its time. `sX*.log` belongs to `stepX.sh`. |
| `results/` | Per-question outputs (`.jsonl`, one line per question) of the 72B runs and of the twelve 2B and 7B conditions they are compared with. RealWorldQA is directly under the model folder, the other benchmarks in `vizwiz/` and `textvqa/`. |

Not in this repository: model caches, calibration tensors (`*.pt`) and the remaining per-question
outputs of the 2B and 7B runs (460 MB, `~/AIoT/out` on the lab server).

## Running

The run scripts expect one flat working directory (`~/AIoT` on the lab server, `/workspace/AIoT` on
the rented server). Copy `src/*.py` and the script there, then start it (the lab scripts activate a Python environment in `venv/`):

```bash
mkdir -p ~/AIoT && cp src/*.py runs/2b-7b/stepR.sh ~/AIoT/ && cd ~/AIoT && nohup bash stepR.sh &
```

A condition whose output file already exists is skipped, so a script can be restarted.

The analysis needs no GPU and no model:

```bash
runs/72b/an72.sh                      # tables of section S
python3 src/analyze2.py table results/Qwen2-VL-72B-Instruct b448 jpeg
```
