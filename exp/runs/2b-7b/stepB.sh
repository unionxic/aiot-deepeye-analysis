#!/bin/bash
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
[ -f out/Qwen2-VL-2B-Instruct/pca_mix.pt ] || python exp2.py fitpca_viz > sB_fit2.log 2>&1
python exp2.py run --bench vizwiz pca512@viz pca256@viz pca1024b2@viz pca512@mix pca256@mix pca1024b2@mix > sB2.log 2>&1
python exp2.py run pca512@mix pca256@mix pca512@viz pca256@viz >> sB2.log 2>&1
echo STEP_B_DONE >> sB2.log
