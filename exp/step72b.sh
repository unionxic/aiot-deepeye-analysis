#!/bin/bash
# step 72b: optional 72B configs, started after step72.sh has finished. Finished configs are skipped.
# 1) TextVQA: baseline, combined setting (fc2 input 16-bit + pca2048, 494 kB) and JPEG.
# 2) VizWiz and 3) RealWorldQA: weights 8-bit only, compression only (pca2048, pca512).
cd /workspace/AIoT && export HF_HOME=/workspace/AIoT/hf TRANSFORMERS_VERBOSITY=error
export QWEN=/workspace/AIoT/hf/local/Qwen2-VL-72B-Instruct LLM4=1
log() { echo "$(date '+%F %T') $1" >> NIGHT72.log; }
while pgrep -f step72.sh > /dev/null; do sleep 30; done
log "72b 시작 | TextVQA: b448 encw+amix_fc2+pca2048 jpeg"
python exp2.py run --bench textvqa b448 encw+amix_fc2+pca2048 jpeg >> s72b_tvqa.log 2>&1
echo STEP_72B_TVQA_DONE >> s72b_tvqa.log
log "72b VizWiz: encw pca2048 pca512"
python exp2.py run --bench vizwiz encw pca2048 pca512 >> s72b_viz.log 2>&1
echo STEP_72B_VIZ_DONE >> s72b_viz.log
log "72b RealWorldQA: encw pca2048 pca512"
python exp2.py run encw pca2048 pca512 >> s72b_rwqa.log 2>&1
echo STEP_72B_DONE >> s72b_rwqa.log
log "72b 끝"
