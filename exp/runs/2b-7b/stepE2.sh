#!/bin/bash
# step E part 2 (2B, GPU free of 7B): whatever is missing of 672/896, then 1344 with one worker,
# the TextVQA native-resolution check, and a8ch with COCO-500 ranges on RealWorldQA and VizWiz.
cd ~/AIoT && source venv/bin/activate && export HF_HOME=~/AIoT/hf TRANSFORMERS_VERBOSITY=error
until grep -q STEP_E1B_DONE sE1b.log 2>/dev/null && grep -q STEP_H_DONE sH.log 2>/dev/null; do sleep 30; done
X=encw+a8ch+pca512
( python exp2.py run r672 r672+$X r896 r896+$X encw+a8ch_coco >> sE2a.log 2>&1
  python exp2.py run --bench textvqa --subset 500 native b448 >> sE2a.log 2>&1 ) &
A=$!
python exp2.py run --bench vizwiz r672 r672+$X r896 r896+$X encw+a8ch_coco >> sE2b.log 2>&1
wait $A
python exp2.py run r1344 r1344+$X >> sE2c.log 2>&1
python exp2.py run --bench vizwiz r1344 r1344+$X >> sE2c.log 2>&1
echo STEP_E2_DONE >> sE2c.log
