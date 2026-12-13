#!/bin/bash
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
python exp2.py run --bench textvqa --subset 500 native b448 > sN.log 2>&1
echo STEP_N_DONE >> sN.log
