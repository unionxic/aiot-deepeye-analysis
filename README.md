# Beyond DeepEye: split inference and heterogeneous batteries for wearable cameras (AIoT team project)

Team 1 report for the Intelligent IoT course (Ajou University, 2026 fall).
Paper analyzed: DeepEye (MobiSys 2017). Proposal: on-demand split inference and a heterogeneous battery.

## Layout

| Path | Content |
|---|---|
| `report/ko` | Korean report, KICS conference format. Build with XeLaTeX (`latexmk`). |
| `report/ko/Team1_report.pdf` | Korean report as edited by the team for submission (2026-12-19). `report/ko/main.tex` carries the same text. |
| `report/en` | English report, IEEE conference format. Build with pdfLaTeX (`latexmk -pdf`). |
| `report/ko/figs/figs.py` | Generates every figure. `python3 figs.py` for Korean labels, `python3 figs.py en <outdir>` for English. |
| `sim` | Battery simulation (PyBaMM equivalent-circuit model). Snapshot of 2026-12-03. |
| `exp` | Accuracy experiment with Qwen2-VL (encoder quantization, feature compression). `RESULT.md` holds every table; `src` the code, `runs` the scripts as they ran, `logs` their output, `results` per-question outputs. See `exp/README.md`. |

## Notes

- `exp` was run in `~/AIoT` on the lab server. Model caches (`hf/`), per-question outputs (`out/`, 460 MB) and calibration tensors (`*.pt`) are not in this repository. The 72B runs were made on a rented GPU server that is deleted afterwards, so their per-question outputs are kept in `exp/results/Qwen2-VL-72B-Instruct/`, together with the twelve 2B and 7B files they are compared against.
- The numbers in the report come from `sim/results/V7.json`, `V8_size.json`, `V9_2400.json`, `V10_crate.json` and `exp/RESULT.md`.
