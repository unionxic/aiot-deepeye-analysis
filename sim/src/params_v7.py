"""Inputs added on 2026-12-03 for the single on-demand scenario (split inference).
Every value is a published value or is computed from published values. Device, cell and radio
inputs stay in params_v4.py."""
import params_v4 as V

# ---- models (Qwen2-VL, arXiv 2409.12191, Table 1) ----
ENC_PARAMS_M = 675.0                  # vision encoder, same size for the 2B, 7B and 72B models
LLM_PARAMS_B = {"2B": 1.5, "72B": 72.0}
# accuracy of the same family, small vs large (same paper, Tables 2 and 4)
ACC = [("RealWorldQA", 62.9, 77.8), ("EgoSchema", 54.9, 77.9), ("MMMU", 41.1, 64.5), ("DocVQA", 90.1, 96.5)]

# ---- device-side load per request (arXiv 2610.20136, Qwen2-VL-2B on Pi 5 + Hailo-10H, see params_v4) ----
E_FIXED_J = 9.23                      # Table V fit at 448 px: energy that does not depend on the answer length
E_TOKEN_J = 0.384                     # same fit: energy per output token
T_ENC = E_FIXED_J / V.NPU_MEAN_W      # 1.41 s: upper bound for the encoder-only part (includes LLM prefill)
N_OUT_LOCAL = V.N_TOK["describe"]     # 119-token answer (Table III of the same paper)
# Whole model on the device at 448 px, from the same fit as the encoder time: 54.9 J -> 8.37 s.
# Until 2026-12-11 this was V.T_NPU["describe"] = 9.79 s, the Table II measurement, whose image input
# averages 1204 visual tokens (Table III) and is therefore not comparable with the 448 px encoder time.
T_LOCAL = (E_FIXED_J + E_TOKEN_J * N_OUT_LOCAL) / V.NPU_MEAN_W

# ---- what leaves the device ----
N_VIS_TOK = 265                       # Qwen2-VL-2B at 448 x 448 (arXiv 2607.09520, Table 1)
SAGE_WIDTH_B = 256                    # SAGE (arXiv 2610.14089, Sec. 3.2): INT8 tokens of width 256
SAGE_HDR_B = 4 + 12                   # FP32 scale + shape header
FEAT_KB = (N_VIS_TOK * SAGE_WIDTH_B + SAGE_HDR_B) / 1000.0      # 67.9 kB
T_BLE_FEAT = FEAT_KB * 8.0 / V.BLE_KBPS                          # 0.409 s
T_BLE_PHOTO = V.T_BLE                                            # 0.363 s (60.2 kB JPEG)

# ---- how often a request comes ----
PERIODS_S = [30.0, 60.0, 90.0, 120.0]             # DeepEye (MobiSys 2017), Fig. 15 capture periods
DIARY = dict(entries=551, people=20, days=14, most=62, fewest=5)   # arXiv 2602.13469, Table 2: two-week diary study with BLV users
REQ_PER_DAY = DIARY["entries"] / DIARY["people"] / DIARY["days"]   # 1.97
PERIOD_DIARY_S = 86400.0 / REQ_PER_DAY                              # 43 900 s
REQ_PER_DAY_MAX = DIARY["most"] / DIARY["days"]                     # 4.43 (the participant with the most entries)
REQ_PER_DAY_MIN = DIARY["fewest"] / DIARY["days"]                   # 0.36
PERIOD_MAX_S = 86400.0 / REQ_PER_DAY_MAX                            # 19 500 s

CLIP_S = 5.0                          # shortest recording unit of the device (Looki L1, 1 min / 5 s mode)
