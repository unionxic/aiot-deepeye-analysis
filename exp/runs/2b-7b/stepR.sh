#!/bin/bash
# step R (2026-12-12): fill the cells that the report's method table left unmeasured.
# R-A: on-device condition (2B, LLM 4-bit, ENC_BEST) on VizWiz.
# R-B: combined setting (fc2 input 16-bit + pca2048) on RealWorldQA with 2B.
# R-C: the same combined setting on RealWorldQA with 7B (LLM 4-bit).
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
log() { echo "$(date '+%F %T') $1" >> NIGHT.log; }
log "R-A 시작 (2B VizWiz llm4+encw+a8ch)"
python exp2.py run --bench vizwiz llm4+encw+a8ch > sR.log 2>&1
log "R-B 시작 (2B RealWorldQA encw+amix_fc2+pca2048)"
python exp2.py run encw+amix_fc2+pca2048 >> sR.log 2>&1
log "R-C 시작 (7B RealWorldQA encw+amix_fc2+pca2048)"
QWEN=$HOME/AIoT/hf/local/Qwen2-VL-7B-Instruct LLM4=1 python exp2.py run encw+amix_fc2+pca2048 >> sR.log 2>&1
log "R 끝"
echo STEP_R_DONE >> sR.log
