#!/bin/bash
# calibration (PCA), then two workers on the same GPU, then the paired analysis
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
python exp.py calib > calib.log 2>&1 || { echo CALIB_FAILED >> calib.log; exit 1; }
python exp.py run native b448 jpeg encw encwa int8 pca256fp > runA.log 2>&1 &
python exp.py run pca256 pca1024 pca512 pca2048 pca128 pca64 pca32 encwa+pca256 encw+pca256 > runB.log 2>&1 &
wait
python analyze.py out/Qwen2-VL-2B-Instruct > analysis.log 2>&1
echo ALL_DONE >> analysis.log
