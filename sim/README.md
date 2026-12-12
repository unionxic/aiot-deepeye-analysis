# 배터리 simulation 코드 (2026-12-03)

`DeepEye_실험보고서_1203.pdf`와 발표 자료 v12의 배터리 결과를 만든 코드다.

## 실행

```
pip install "pybamm<26.12" numpy
cd src
python3 v7_runs.py                 # 54회 전부. 결과는 ../results/V7.json
python3 v7_runs.py split_P30       # 이름에 split_P30이 들어간 것만. 결과는 ../results/V7_part.json
python3 v8_size_runs.py            # 분할 추론의 전송 크기 10가지 (2026-12-11 추가). 결과는 ../results/V8_size.json
python3 v9_2400_runs.py            # 배터리만 2400mAh로 바꾼 30초 주기 실행 (2026-12-11 추가). 결과는 ../results/V9_2400.json
python3 v10_crate_runs.py          # 단일 cell의 최대 전류만 바꾼 민감도 실행 (2026-12-12 추가). 결과는 ../results/V10_crate.json
```

- 확인한 환경: Python 3, PyBaMM 26.11, numpy 2.5. CPU 2개에서 전체 실행에 약 2분.
- PyBaMM 26.12에서는 `ParameterValues.update()`의 인자가 바뀌어 실행되지 않는다. 26.11을 써야 한다.
- 2026-12-11에 PyBaMM 26.11.0.1로 `split_P30_lco`, `split_P30_ph1`, `split_Pdmax_lco`, `split_Pdmax_ph1`을 다시 돌려 `V7.json`과 같은 값이 나오는 것을 확인했다.
- `results/V7.json`은 보고서에 쓴 실행 결과다. 2026-12-11에 온디바이스 방식의 실행 시간을 9.79초에서 8.37초로 바꾸고 전체를 다시 돌렸다. 9.79초는 시각 token이 평균 1204개인 측정값이라 448×448 기준인 encoder 시간과 조건이 달랐다. 지금은 둘 다 같은 논문의 448×448 식으로 계산한다 (`params_v7.py`의 `T_LOCAL`). `split`과 `cloud`의 결과는 바뀌지 않았다.

## 파일

| 파일 | 역할 | 출처 |
|---|---|---|
| `pb_cell.py`, `pbwrap.py` | cell 모델. PyBaMM의 Thevenin 등가 회로 모델을 감싼 것 | 계산은 open source인 PyBaMM |
| `cell.py` | PyBaMM 없이 도는 간단한 cell 모델 (비교용, 기본으로는 쓰지 않음) | 직접 작성 |
| `pack.py` | 여러 cell을 묶은 배터리와 방전 규칙 | 직접 작성 |
| `sim.py` | 시간에 따라 부하를 배터리에 거는 loop | 직접 작성 |
| `build.py` | cell과 배터리를 만드는 함수 | 직접 작성 |
| `params.py`, `params_v4.py`, `params_v7.py` | 입력값. 값마다 출처와 계산식을 주석으로 적음 | 공개된 값 |
| `v4_runs.py` | 기기의 전력 모델과 배터리 구성 | 직접 작성 |
| `v7_runs.py` | 이번 실험. 구성 3개, 배터리 3개, 요청 빈도 6개 | 직접 작성 |
| `v8_size_runs.py` | 분할 추론에서 시각 특징의 전송 크기만 바꾼 실행 (7.4kB에서 1182.7kB까지 10가지). 크기는 `exp/RESULT.md`의 평균 전송 byte | 직접 작성 |
| `v9_2400_runs.py` | 배터리 용량만 DeepEye와 같은 2400mAh로 바꾼 실행 (구성 3개, 단일 cell과 이기종 배터리). 2026-12-12부터 분할 추론을 494kB로 보내는 경우도 함께 실행 | 직접 작성 |
| `v10_crate_runs.py` | 분할 추론, 30초 주기에서 LCO의 최대 전류만 2C에서 4C까지 7가지로 바꾼 민감도 실행 (전송 크기 67.9kB와 494kB, 단일 cell과 이기종 배터리). 2C 밖의 값은 출처가 있는 입력이 아니라 민감도를 보려고 바꾼 값 | 직접 작성 |

## 실험의 이름

실행 하나의 이름은 `구성_P빈도_배터리`다. 예: `split_P30_ph1`.

- 구성: `split` (encoder만 기기에서), `cloud` (사진을 보냄), `local` (모델 전체를 기기에서)
- 빈도: `30`, `60`, `90`, `120` (초마다), `day` (하루 1.97회), `dmax` (하루 4.43회)
- 배터리: `lco` (단일 cell), `ph1` (이기종 배터리, 보고서의 방전 규칙), `pm1` (이기종 배터리, MixMax 논문의 방전 정책)

보고서에는 `30`, `day`, `dmax`와 `lco`, `ph1`만 썼다.

## 결과 파일의 값

`V7.json`의 `runs`에 실행마다 한 항목이 있다.

- `life_h`: 요청에 처음으로 답하지 못하거나 대기 중에 꺼질 때까지의 시간
- `fail`: 멈춘 이유. `req`는 요청에 답하지 못함, `idle`은 대기 중에 꺼짐
- `requests`: 그때까지 답한 요청 수
- `e_full_wh`: 가득 찼을 때의 에너지
- `left_wh`, `left_cell_wh`: 멈췄을 때 남은 에너지 (전체, cell별)
- `log`: (시간, 남은 에너지 Wh)의 목록. 30초 주기와 하루 단위 빈도의 실행에만 있음

`const`에는 실험에 쓴 전력, 시간, 에너지 값이 들어 있다.

## 방전 규칙이 있는 곳

`pack.py`의 `Pack.discharge`. 정책 이름은 `maximin` (MixMax 논문), `hybrid` (보고서의 규칙: 큰 부하를 본 뒤에는 `reserve`로 전환), `reserve` (출력이 가장 큰 cell을 마지막까지 남기고 나머지를 고르게 씀)다.
