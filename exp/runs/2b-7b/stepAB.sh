#!/bin/bash
# steps A and B (2B). Finished configs are skipped by exp2.py.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
(
python exp2.py lowbit 2048:4 > sA_lowbit.log 2>&1
python exp2.py run --bench vizwiz pca1024 pca2048 int8 pca2048b4 pca1024b4 > sA.log 2>&1
python exp2.py run --bench vizwiz pca1024b2 >> sA.log 2>&1
) &
(
[ -f out/Qwen2-VL-2B-Instruct/pca_mix.pt ] || python exp2.py fitpca_viz > sB_fit.log 2>&1
python exp2.py run --bench vizwiz pca512@viz pca256@viz pca1024b2@viz pca512@mix pca256@mix pca1024b2@mix > sB.log 2>&1
python exp2.py run pca512@mix pca256@mix pca512@viz pca256@viz >> sB.log 2>&1
) &
wait
echo STEP_AB_DONE >> sB.log
