#!/bin/bash
# step H (7B, VizWiz): extra activation schemes after step C. Finished configs are skipped.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
export QWEN=$HOME/AIoT/hf/local/Qwen2-VL-7B-Instruct LLM4=1
until grep -q STEP_C_DONE sC_viz.log; do sleep 30; done
O=out/Qwen2-VL-7B-Instruct
[ -f $O/act_calib_viz.pt ] || python exp2.py calibact viz > sH_cal_viz.log 2>&1
[ -f $O/act_calib_coco.pt ] || python exp2.py calibact coco > sH_cal_coco.log 2>&1
python exp2.py run --bench vizwiz encw+a16 encw+amix_fc2 encw+a8ch_viz encw+a8ch_viz100 encw+a8ch_coco >> sH.log 2>&1
echo STEP_H_DONE >> sH.log
