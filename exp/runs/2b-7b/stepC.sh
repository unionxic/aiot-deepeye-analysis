#!/bin/bash
# step C: 7B (LLM 4-bit, vision bf16), one worker. Finished configs are skipped.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
export QWEN=$HOME/AIoT/hf/local/Qwen2-VL-7B-Instruct LLM4=1
O=out/Qwen2-VL-7B-Instruct
[ -f $O/pca.pt ] || python exp2.py calibpca > sC_calibpca.log 2>&1
[ -f $O/act_calib.pt ] || python exp2.py calib2 > sC_calib2.log 2>&1
C="b448 jpeg encw encw+a8ch pca512 pca256 pca128 encw+a8ch+pca512"
python exp2.py run $C >> sC_rwqa.log 2>&1
echo STEP_C_RWQA_DONE >> sC_rwqa.log
python exp2.py run --bench vizwiz $C pca2048 pca1024 >> sC_viz.log 2>&1
echo STEP_C_DONE >> sC_viz.log
