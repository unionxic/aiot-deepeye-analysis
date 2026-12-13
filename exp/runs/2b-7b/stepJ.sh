#!/bin/bash
# step J: combined conditions (encoder activation scheme + pca2048). Finished configs are skipped.
# 2B: VizWiz and TextVQA workers side by side. 7B afterwards, alone on the GPU.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
log() { echo "$(date '+%F %T') $1" >> NIGHT.log; }
O=out/Qwen2-VL-2B-Instruct
log "J 시작 | 2B act_calib_viz.pt 만들기"
[ -f $O/act_calib_viz.pt ] || python exp2.py calibact viz > sJ_cal_viz.log 2>&1
log "J-B 시작 (2B TextVQA 결합 3개)"
( python exp2.py run --bench textvqa encw+a8ch_tvqa+pca2048 encw+amix_fc2+pca2048 encw+a8ch_coco+pca2048 >> sJ.log 2>&1
  echo STEP_JB_DONE >> sJ.log; log "J-B 끝" ) &
B=$!
log "J-A, J-D 시작 (2B VizWiz 5개와 encw+a8ch_viz+pca512)"
python exp2.py run --bench vizwiz encw+a8ch_viz+pca2048 encw+amix_fc2+pca2048 encw+a8ch_coco+pca2048 encw+a8ch_viz encw+amix_fc2 encw+a8ch_viz+pca512 >> sJ.log 2>&1
echo STEP_JA_DONE >> sJ.log; log "J-A, J-D 끝"
wait $B
log "J-C 시작 (7B VizWiz 결합 3개)"
QWEN=$HOME/AIoT/hf/local/Qwen2-VL-7B-Instruct LLM4=1 python exp2.py run --bench vizwiz encw+a8ch_viz+pca2048 encw+amix_fc2+pca2048 encw+a8ch_coco+pca2048 >> sJ.log 2>&1
log "J-C 끝"
echo STEP_J_DONE >> sJ.log
