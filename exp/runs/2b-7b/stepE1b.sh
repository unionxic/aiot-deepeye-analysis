#!/bin/bash
# step E part 1b (2B, budget 896), beside the 7B job with the memory cap. If it runs out of memory, E2 redoes it.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error GPU_FRAC=0.40
until grep -q STEP_E1_DONE sE1.log 2>/dev/null; do sleep 30; done
python exp2.py run r896 r896+encw+a8ch+pca512 >> sE1b.log 2>&1
python exp2.py run --bench vizwiz r896 r896+encw+a8ch+pca512 >> sE1b.log 2>&1
echo STEP_E1B_DONE >> sE1b.log
