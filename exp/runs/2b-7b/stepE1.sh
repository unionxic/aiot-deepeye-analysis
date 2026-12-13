#!/bin/bash
# step E part 1 (2B, budget 672 only), runs beside the 7B job with a GPU memory cap on this process.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error GPU_FRAC=0.40
until grep -q STEP_G_DONE sG.log 2>/dev/null; do sleep 30; done
python exp2.py run r672 r672+encw+a8ch+pca512 >> sE1.log 2>&1
python exp2.py run --bench vizwiz r672 r672+encw+a8ch+pca512 >> sE1.log 2>&1
echo STEP_E1_DONE >> sE1.log
