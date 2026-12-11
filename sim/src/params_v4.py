"""Inputs added on 2026-12-01 for the wearable-camera rerun (clip-type devices and real cells).
Every value is a published value or is computed from published values; the arithmetic is in
this file. Source tables: ../research/A..D_*.md. Glasses inputs stay in params_v3.py."""

# ================= device W: body-worn camera (AXIS W120) =================
W_WH = 3.6 * 3.7          # 3600 mAh (W120 datasheet) x 3.7 V (AXIS TW1906 battery kit) = 13.32 Wh
W_H_BASE = 15.0           # 720p, 60 s pre-buffer, no connectivity (datasheet; Axis white paper 2026)
W_H_LTE_LIGHT = 13.0      # Axis white paper: LTE on, no streaming, GNSS every 5 min
W_H_LTE_MOD = 11.0        # LTE, 30 min of streaming per shift
W_H_LTE_HEAVY = 7.0       # LTE, continuous 720p streaming
W_P_BASE = W_WH / W_H_BASE            # 0.888 W  (buffering and recording, 720p)
W_P_LTE = W_WH / W_H_LTE_LIGHT        # 1.025 W  (same, LTE attached)
W_P_STREAM = W_WH / W_H_LTE_HEAVY     # 1.903 W  (LTE streaming)
W_G = 200.0               # weight, g (datasheet)
# Usage scenario: Axon's stated condition behind the 14 h runtime of Axon Body 4
# (axon.com webinar Q&A, 2023-05-22): 720p, 10 h buffering + 3.5 h recording + 0.5 h livestreaming.
AXON = dict(total_h=14.0, buffer_h=10.0, rec_h=3.5, stream_h=0.5)

# ================= device L: AI clip camera (Looki L1) =================
L_MAH = 375.0             # looki.ai product page; 32 g; 50.53 x 16.84 x 48.02 mm
L_DUTY = [(60.0, 5.0, 9.0), (120.0, 9.0, 11.0), (180.0, 11.0, 13.0)]   # (period s, clip s, hours)


def looki_model():
    """Three published runtimes -> three unknowns (exactly determined):
    standby current i_s (mA), extra current while recording d_i (mA), fixed charge per clip q0 (mA s).
    Per hour: 3600 i_s + n q0 + rec_s d_i = 3600 * 375 / hours."""
    rows = []
    for period, clip, hours in L_DUTY:
        n = 3600.0 / period
        rows.append((3600.0, n, n * clip, 3600.0 * L_MAH / hours))
    (a1, b1, c1, y1), (a2, b2, c2, y2), (a3, b3, c3, y3) = rows
    # eliminate i_s (a1 = a2 = a3)
    e1 = (b1 - b2, c1 - c2, y1 - y2)
    e2 = (b2 - b3, c2 - c3, y2 - y3)
    det = e1[0] * e2[1] - e1[1] * e2[0]
    q0 = (e1[2] * e2[1] - e1[1] * e2[2]) / det
    d_i = (e1[0] * e2[2] - e1[2] * e2[0]) / det
    i_s = (y1 - b1 * q0 - c1 * d_i) / a1
    return dict(i_s_ma=i_s, d_i_ma=d_i, q0_mas=q0)


# ================= on-device VLM (measured) =================
# arXiv 2610.20136 "Seeing at the Edge": Qwen2-VL-2B (W4A8) on Raspberry Pi 5 + Hailo-10H NPU,
# INA228 at the board input (whole board). Table II: 6.56 W mean, 64.2 J per query (119 tokens out),
# 16.31 token/s, prefill 2.325 s. Sec. V-A: idle 4.02-4.57 W. Table V fit at 448 px: 9.23 J + 0.384 J/token.
NPU_MEAN_W = 6.56
NPU_IDLE_W = (4.02, 4.57)
NPU_ADD_W = NPU_MEAN_W - NPU_IDLE_W[0]         # 2.54 W added over idle (upper end of 1.99-2.54)
E_GROSS = {"short": 9.23 + 3 * 0.384,          # 3-token answer, 448 px image: 10.38 J
           "describe": 64.2}                   # 119-token answer, native resolution (measured)
T_NPU = {k: v / NPU_MEAN_W for k, v in E_GROSS.items()}     # 1.58 s, 9.79 s
N_TOK = {"short": 3, "describe": 119}

# ================= cloud path =================
PHOTO_KB = 60.2           # same photo as the glasses runs (448 x 448 JPEG)
BLE_KBPS = 1327.5         # Nordic S140 spec, 2M PHY (as in params_v3)
T_BLE = PHOTO_KB * 8.0 / BLE_KBPS              # 0.363 s
BLE_TX_W = 0.176 * 3.3    # ESP32-S3 datasheet: BLE TX 176 mA at 3.3 V = 0.581 W (whole chip)
# direct LTE
LTE_TX_W = 0.754 * 3.8    # Quectel EC25-E, band 1, max power: 754 mA at 3.8 V = 2.87 W
LTE_PROMO_S = 0.2601      # Huang et al., MobiSys 2012: promotion delay
LTE_UP_MBPS = 6.0         # same paper: median uplink
T_LTE_UP = PHOTO_KB * 8.0 / (LTE_UP_MBPS * 1000.0)          # 0.080 s
LTE_TAIL_W, LTE_TAIL_S = 0.178, 10.2           # Narayanan et al., SIGCOMM 2021: 4G tail (upper case)
CLOUD_TTFT_S = 1.675      # OpenGlass (arXiv 2607.03213): Qwen-VL-Max end-to-end P50

# ================= accuracy (small on-device vs large cloud model, same family) =================
ACC = {"egoschema": (64.8, 76.2),      # Qwen2.5-VL 3B vs 72B
       "realworldqa": (63.9, 79.2),    # Qwen3-VL 2B vs 235B
       "mmmu": (43.4, 72.2)}           # InternVL3 1B vs 78B (as before)

# ================= cells =================
# "paper": MixMax (MobiSys 2023) values from its own coin cells (params.py E_REL, S_REL).
# "real":  cells with a public datasheet.
#   Li-ion 3.7 V : EEMB LP104765, 3300 mAh, 66 x 47.5 x 10.3 mm, 66 g -> 378 Wh/L, 185 Wh/kg, 2C / 1C
#   Li-S         : Lyten L0009-P4, 6.1 Ah, 323 Wh/L, 246 Wh/kg, 1.0C discharge, 0.30C charge
#   LTO          : Nichicon SLB12400L151, 150 mAh, 73 Wh/L, 40 Wh/kg, 20C / 20C
REAL = dict(wh_l={"LCO": 378.0, "LiS": 323.0, "LTO": 73.0},
            wh_kg={"LCO": 185.0, "LiS": 246.0, "LTO": 40.0},
            dis_c={"LCO": 2.0, "LiS": 1.0, "LTO": 20.0},
            chg_c={"LCO": 1.0, "LiS": 0.30, "LTO": 20.0})
REAL_ALT = dict(wh_l={"LCO": 427.0, "LiS": 291.0, "LTO": 132.0},      # VARTA 2000 mAh, Lyten P1,
                wh_kg={"LCO": 176.0, "LiS": 248.0, "LTO": 65.0})      # Toshiba SCiB 4.2 Ah
DCDC_LOSS_REAL = 0.037    # TI TPS61094 datasheet: 96.3 % at 0.36 W out (MixMax reports 1.57 %)
LCO_DIS_C = 2.0           # EEMB LP series and CPS 955255 datasheets
LCO_CHG_C = 1.0           # EEMB datasheet (clip devices). Glasses keep Meta's 1.5C.
LIS_PAPER = {"0.4C": 0.4, "1C": 1.0}
