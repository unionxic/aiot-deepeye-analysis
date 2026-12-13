#!/bin/bash
# step 72: Qwen2-VL-72B (LLM 4-bit by bitsandbytes, vision bf16) on a rented A100 80GB.
# Same code and settings as step C (7B); only the model changes. Finished configs are skipped,
# so the script can be started again after an interruption.
# The four configs of the report's method table come first; EXTRA (optional) runs after them.
cd /workspace/AIoT && export HF_HOME=/workspace/AIoT/hf TRANSFORMERS_VERBOSITY=error
export QWEN=/workspace/AIoT/hf/local/Qwen2-VL-72B-Instruct LLM4=1
O=out/Qwen2-VL-72B-Instruct
log() { echo "$(date '+%F %T') $1" >> NIGHT72.log; }
log "72 시작"
[ -f $O/pca.pt ] || { log "calibpca"; python exp2.py calibpca > s72_calibpca.log 2>&1; }
[ -f $O/act_calib.pt ] || { log "calib2"; python exp2.py calib2 > s72_calib2.log 2>&1; }
C="b448 encw+amix_fc2+pca2048 jpeg encw+a8ch+pca512 $EXTRA"
log "RealWorldQA: $C"
python exp2.py run $C >> s72_rwqa.log 2>&1
echo STEP_72_RWQA_DONE >> s72_rwqa.log
log "VizWiz: $C"
python exp2.py run --bench vizwiz $C >> s72_viz.log 2>&1
echo STEP_72_DONE >> s72_viz.log
log "72 끝"
