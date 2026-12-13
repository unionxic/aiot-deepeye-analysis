#!/bin/bash
# step D: TextVQA val (2B), one worker
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
python exp2.py run --bench textvqa --subset 500 native > sD_check.log 2>&1
echo STEP_D_CHECK_DONE >> sD_check.log
python exp2.py run --bench textvqa b448 jpeg pca512 pca2048 encw encw+a8ch pca256 pca128 jpeg30 encw+a8ch+pca512 encw+a8ch+pca1024b2 pca1024 > sD.log 2>&1
echo STEP_D_DONE >> sD.log
