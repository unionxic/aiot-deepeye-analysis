#!/bin/bash
# step G (2B, TextVQA): extra activation schemes after step D. Finished configs are skipped.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
until grep -q STEP_D_DONE sD.log; do sleep 30; done
O=out/Qwen2-VL-2B-Instruct
[ -f $O/act_calib_tvqa.pt ] || python exp2.py calibact tvqa > sG_cal_tvqa.log 2>&1
[ -f $O/act_calib_coco.pt ] || python exp2.py calibact coco > sG_cal_coco.log 2>&1
python exp2.py run --bench textvqa encw+a16 encw+amix_fc2 encw+a8ch_tvqa encw+a8ch_tvqa100 encw+a8ch_coco >> sG.log 2>&1
echo STEP_G_DONE >> sG.log
