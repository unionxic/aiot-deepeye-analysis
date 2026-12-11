"""All inputs of the simulation in one place, each with its source.
(Full source tables: ../inputs/*.md)"""

# ---------------- device (DeepEye, MobiSys 2017) ----------------
Q_REF_AH = 2.4          # DeepEye Sec. 4.1: 2400 mAh LiPo
PERIOD_S = 30.0         # DeepEye: one photo every 30 s
T_INF = {"life": 10.10, "vision": 8.23}   # DeepEye Table 3 (optimised pipeline), seconds
IDLE_W = 0.015          # deep sleep between photos: smartwatch asleep 14.5 mW (Liu et al.,
                        # MobiSys 2017, Table 8); APQ8016 retention 11.8 mW (Qualcomm datasheet)
P_INF_W = 1.569           # calibrated so that the 30 s Lifelogging lifetime matches DeepEye's
                        # 16.85 h (see calibrate()); independent check: DragonBoard 410c
                        # 1.19 W typical, 1.8 W under 4-core stress (Qualcomm app note)
E_SMALL_J = 0.12        # one MobileNetV1 inference on a phone CPU: 120 mJ
                        # (Tu et al., ACM/IEEE SEC 2023, Table 1). Proxy for a small on-device model.

# accuracy proxies: ImageNet-1K top-1 from the torchvision weights table
ACC = {"big_local": 71.59,   # VGG-16 (DeepEye's ObjectNet is VGG-16)
       "small_local": 75.27, # MobileNetV3-Large (V2 weights)
       "offload": 88.23}     # RegNetY-128GF (SWAG E2E), an off-device model

# ---------------- radios ----------------
AWAKE_W = 0.15          # CPU awake while the radio works: wake base 47 mW + CPU 214 mW x 0.5
                        # (LG Urbane watch, Liu et al. 2017, Table 8). Taken from a watch.
BT = dict(tx_w=0.12,    # watch Bluetooth Tx 111.5-132.9 mW (Liu et al. 2017, Table 8)
          tail_w=0.0341, tail_s=4.77,          # same table
          kbps=200.0)   # classic-BT wearable links were studied at 20-200 kbps (DeepWear, TMC)
WIFI = dict(tx_w=0.67,  # watch Wi-Fi Tx 669-841 mW (Liu et al. 2017, Table 9)
            promo_w=0.2425, promo_s=0.30, tail_w=0.1212, tail_s=0.18,   # same table
            mbps=5.0)   # "good" Wi-Fi about 5 Mbps (DeepWear Sec. 6.3)
LTE = dict(promo_w=1.2107, promo_s=0.2601, tail_w=1.060, tail_s=11.576,  # Huang et al.,
           beta_w=1.28804, alpha_u=0.43839,    # MobiSys 2012, Tables 3 and 4 (2011 phone)
           mbps=5.64)   # median uplink in the same paper
IMG_KB = 152.0          # image sent for inference in Neurosurgeon (ASPLOS 2017, Sec. 3)
SERVER_S = 0.1          # ASSUMPTION: server compute + round trip (cloud GPU AlexNet 6 ms in Neurosurgeon)

# ---------------- cells (equivalent circuit, per-Ah normalised) ----------------
# resistance scales as 1/capacity:  R = RQ / Q
CHEM = {
 "LCO": dict(  # Chen & Rincon-Mora, IEEE Trans. Energy Conversion 2006 (850 mAh polymer Li-ion)
    ocv=[(0.0, 3.0), (0.05, 3.516), (0.1, 3.675), (0.2, 3.725), (0.3, 3.748), (0.4, 3.773),
         (0.5, 3.803), (0.6, 3.841), (0.7, 3.888), (0.8, 3.946), (0.9, 4.017), (1.0, 4.103)],
    v_min=3.0, v_max=4.2, r0q=0.0745 * 0.85, r1q=(0.0467 + 0.0498) * 0.85, tau=33.0),
 "LTO": dict(  # OCV: Nichicon SLB12400L151 datasheet; R: Madani et al., Batteries 2019 (13 Ah)
    ocv=[(0.0, 2.1), (0.05, 2.31), (0.1, 2.33), (0.2, 2.38), (0.3, 2.42), (0.4, 2.44),
         (0.5, 2.48), (0.6, 2.515), (0.7, 2.54), (0.8, 2.56), (0.9, 2.59), (0.95, 2.62), (1.0, 2.68)],
    v_min=1.8, v_max=2.8, r0q=1.615e-3 * 13, r1q=(1.077e-3 + 0.462e-3) * 13, tau=1.7),
 "LiS": dict(  # Propp et al., J. Power Sources 2016 (OXIS 3.4 Ah, 30 C)
    ocv=[(0.0, 2.1), (0.05, 2.112), (0.1, 2.111), (0.2, 2.113), (0.3, 2.113), (0.4, 2.112),
         (0.5, 2.11), (0.6, 2.106), (0.7, 2.098), (0.75, 2.126), (0.8, 2.217), (0.85, 2.303),
         (0.9, 2.369), (0.95, 2.411), (1.0, 2.44)],
    v_min=1.5, v_max=2.45, r0q=0.0738 * 3.4, r1q=0.0407 * 3.4, tau=94.0),
}
# MixMax (MobiSys 2023): volume ratio and per-volume properties relative to LCO
RATIO = {"LTO": 0.0998, "LCO": 0.6962, "LiS": 0.204}      # Sec. 4.4
E_REL = {"LTO": 0.5, "LCO": 1.0, "LiS": 1.99}              # Sec. 2.2: -50 % / +99 % capacity
S_REL = {"LTO": 16.2 / 5.28, "LCO": 1.0, "LiS": 3.6 / 5.28}  # charging speed, journal Fig. 13(c)
P_REL = {"LTO": 0.09 / 0.05, "LCO": 1.0, "LiS": 0.09 / 0.18}  # max discharge power per volume,
                        # from the lower bounds R_A>=0.05, R_B>=0.09, R_C>=0.18 (Sec. 4.4)
LCO_CHG_C = 1.0         # LCO max charge 0.5-1C (LiPo datasheets)
LCO_DIS_C = 1.5         # LCO max continuous discharge 1-2C (LiPo datasheets)
LBT_FRAC = 0.20         # low-battery threshold: 20 % of the single-LCO capacity (MixMax Sec. 3.1)

# ---------------- photo size and link variants (added 2026-11-30) ----------------
# JPEG size = width x height x 3 bytes / JPEG_RATIO.
JPEG_RATIO = 10.0       # JPEG quality 80 is about 10:1; a 12 MP photo is 36 MB raw and about
                        # 3.6 MB as JPEG (usecalcpro.com, "High Resolution Photo File Size
                        # Estimates"); other guides give 3-6 MB for 12 MP (lensespro.org);
                        # Nikon D90 12.2 MP: fine 6.0 / normal 3.0 / basic 1.5 MB (manual p. 261)
PHOTO_PX = {            # name: (width, height)
    "in224": (224, 224),      # input of the small on-device model
    "in384": (384, 384),      # input of the server model (RegNetY-128GF SWAG E2E, torchvision: 384)
    "imagenet": (472, 405),   # average ImageNet-2012 image (arXiv 2212.00470, Fig. 20)
    "fhd": (1920, 1080),
    "full12mp": (3024, 4032), # Ray-Ban Meta photo (ray-ban.com spec page)
}
def photo_kb(name):
    w, h = PHOTO_PX[name]
    return w * h * 3 / JPEG_RATIO / 1000.0
BT_KBPS = {"classic200": 200.0,   # DeepWear upper end (already used above)
           "ble1m": 702.8,        # Nordic S140 SoftDevice spec, Table 2 (1M PHY, 50 ms CI)
           "ble2m": 1327.5}       # same table, 2M PHY
WIFI_MBPS_FAST = 20.0   # ASSUMPTION for sensitivity only (no measured wearable value found)
WIFI_PSM_W = (0.008, 0.026)  # power to stay associated in power-save mode, phones
                        # (Saha et al., "Power-Throughput Tradeoffs of 802.11n/ac in Smartphones",
                        # Table III). The watch paper gives no standby value.
E_SMALL_RANGE_J = (0.031, 0.175)  # MobileNetV2 variants on 8 phone CPUs (Tu et al. 2023, Table 6)
# accuracy of ResNet-50 trained at 224 px when the test image is smaller or larger
# (Touvron et al., "Fixing the train-test resolution discrepancy", NeurIPS 2019, Table 5)
RES_ACC_R50 = {64: 29.4, 128: 65.4, 224: 77.0, 288: 78.4, 384: 77.7, 448: 76.6}
