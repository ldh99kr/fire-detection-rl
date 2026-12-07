# YOLO11m 기반 불꽃 탐지 강화학습

## 초록 (Abstract)

이 프로젝트는 YOLO11 기반 화재 탐지 연구를 확장한 고급강화학습 기말 과제입니다. FASDD_CV로 미세조정한 YOLO11m의 가중치를 고정한 상태에서, 정지 이미지의 어느 영역을 확대할지와 언제 최종 판정을 내릴지를 학습했습니다. FASDD_CV 테스트 이미지 15,884장에서 DQN Dense, DQN Sparse, PPO Dense, A2C Dense의 네 정책을 비교했습니다. 이미지 성공률은 DQN Dense(95.13%), 균형 성공률은 DQN Sparse(95.2948%)가 가장 높았습니다. 두 DQN의 균형 성공률 차이는 0.0032%p였고, Dense 조건의 이미지당 평균 확대 횟수는 Sparse 조건의 0.706회에서 0.102회로 약 86% 줄었습니다.

(개인적인 실력 부족으로 인해 ai에게 대부분의 작업을 시켰습니다. 사용한 모델은 GPT-6.2 Sol High (Codex) 모델입니다.)

## 1. 데이터와 YOLO11m 학습

MS COCO로 사전 학습된 Ultralytics `yolo11m.pt`를 FASDD_CV로 200 epoch 동안 지도 미세조정했습니다. `train`으로 가중치를 업데이트하고 매 epoch가 끝날 때 `val`로 검증했습니다. 검증에서 선택된 104번째 epoch의 `best.pt`를 `yolo11m_fasdd_best.pt`로 저장해 네 정책의 공통 탐지기로 사용했습니다. 체크포인트에는 `fire`와 `smoke`가 정의되어 있으며, 강화학습의 관측과 평가는 `fire` 클래스만 대상으로 합니다. [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) · [YOLO11m 학습 기록](weights/README.md)

| FASDD_CV 공식 분할 | 이미지 수 | 사용 목적 |
| --- | ---: | --- |
| `train` | 47,660 | YOLO 가중치와 강화학습 정책 학습 |
| `val` | 31,770 | YOLO `best.pt` 및 실험군별 정책 `best.zip` 선택 |
| `test` | 15,884 | 학습한 네 정책의 최종 평가 |

전체 테스트에는 불꽃이 있는 이미지 5,449장과 불꽃이 없는 이미지 10,435장이 있습니다. [FASDD_CV 공식 배포](https://doi.org/10.57760/sciencedb.j00104.00103) · [FASDD 논문](https://doi.org/10.1080/10095020.2024.2347922)

## 2. 확대 검사 환경과 보상

Gymnasium 사용자 정의 환경에서 이미지 한 장을 한 에피소드로 다뤘습니다. 정책은 YOLO가 전체 이미지에서 찾은 불꽃 후보의 신뢰도와 박스 좌표를 보고 시작합니다. 네 사분면 중 한 곳을 확대하거나, 불꽃 있음·없음 중 하나를 최종 선택합니다. 확대는 최대 두 번이며, 지금까지 본 영역에서 신뢰도가 가장 높은 유효 후보 박스를 대표 박스로 유지합니다. 두 번 검사한 뒤 또 확대를 요청하면 대표 박스의 신뢰도 `0.25`를 기준으로 자동 판정합니다.

YOLO의 전체 이미지와 네 사분면 예측은 미리 계산해 캐시에 저장했습니다. 정책은 실제로 고른 영역의 결과만 관측합니다. YOLO 가중치는 고정하고 확대 검사와 최종 판정을 담당하는 정책만 학습했습니다. 정답 박스는 보상과 평가 점수 계산에 사용했습니다. [환경 구현](scripts/fire_inspection_env.py) · [탐지 캐시 구현](scripts/inspection_data.py)

**Dense** 조건의 확대 보상은 `확대 후 IoU − 확대 전 IoU − 0.05`입니다. IoU는 예측 박스와 정답 박스의 교집합 넓이를 합집합 넓이로 나눈 값입니다. 예를 들어 한 번의 확대로 IoU가 `0.34`에서 `0.77`로 좋아지면 중간 보상은 `+0.38`입니다. 박스 품질이 그대로라면 확대 비용 `−0.05`를 받습니다. **Sparse** 조건에서는 매 확대의 중간 보상이 `0`입니다. 최종 보상은 두 조건에 동일하게 적용합니다.

| 최종 판정 결과 | 보상 |
| --- | ---: |
| 불꽃 있음으로 판정하고 대표 박스의 정답 IoU가 `0.50` 이상 | +2 |
| 불꽃 없는 이미지에 불꽃 없음으로 판정 | +1 |
| 불꽃 없는 이미지에 불꽃 있음으로 판정 | −2 |
| 불꽃을 놓치거나 제출한 박스의 정답 IoU가 `0.50` 미만 | −3 |

## 3. 비교 실험과 학습 환경

| 실험군 | 알고리즘 | 보상 |
| --- | --- | --- |
| DQN Dense | DQN | 확대 중간 보상 + 최종 보상 |
| DQN Sparse | DQN | 최종 보상 |
| PPO Dense | PPO | DQN Dense와 동일 |
| A2C Dense | A2C | DQN Dense와 동일 |

네 정책에 같은 YOLO 체크포인트, 데이터 분할, **시드 27**, 정책당 **32,768 환경 스텝**을 적용했습니다. `val`에서 8,192스텝마다 평가하여 균형 성공률이 가장 높은 정책을 저장했습니다. 동률이면 오경보율과 평균 확대 횟수가 더 낮은 정책을 차례로 우선했습니다. [실험 설정](config/experiments.json) · [검증 결과와 체크포인트](results/full/validation_comparison_seed27.json)

**강화학습 실행 환경**은 Windows의 WSL2 Ubuntu 22.04에서 실행한 `advanced-rl` Python 가상환경입니다. Python 3.10.21, PyTorch 2.14.0+cu130, Gymnasium 1.3.0, Stable-Baselines3 2.9.0, Ultralytics 8.4.118을 사용했습니다. YOLO 예측은 CUDA GPU에서 FP16으로 계산하고, 강화학습의 MLP 정책은 CPU에서 학습했습니다.

## 4. 테스트 성능과 학습 변화

### 4.1 정책별 테스트 성능

검증에서 선택한 `best.zip`으로 네 정책을 각각 테스트했습니다. **불꽃 위치 검출률**은 불꽃 이미지에서 불꽃 있음으로 판정하고 대표 박스가 정답 박스와 `IoU ≥ 0.50`을 만족한 비율입니다. **불꽃 없음 정상 판정률**은 불꽃 없는 이미지에서 불꽃 없음으로 판정한 비율(`1 − 오경보율`)입니다. **이미지 성공률**은 두 기준을 만족한 이미지의 합을 전체 이미지 수로 나눈 값이며, **균형 성공률**은 두 그룹의 성공률을 같은 비중으로 평균한 값입니다.

| 정책 및 테스트 기록 | 이미지 성공률 | 불꽃 위치 검출률 | 불꽃 없음 정상 판정률 | 균형 성공률 | 평균 확대 횟수 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DQN Dense](results/full/dqn_dense/seed-27_20261207T025156_415023Z/best_20261207T034059_978436Z/metrics.json) | 95.13% | 95.82% | 94.77% | 95.2917% | 0.102 |
| [DQN Sparse](results/full/dqn_sparse/seed-27_20261207T025557_864504Z/best_20261207T034123_740524Z/metrics.json) | 95.11% | 95.89% | 94.70% | 95.2948% | 0.706 |
| [PPO Dense](results/full/ppo_dense/seed-27_20261207T025355_148277Z/best_20261207T034139_667747Z/metrics.json) | 93.34% | 96.11% | 91.89% | 94.0010% | 0.000 |
| [A2C Dense](results/full/a2c_dense/seed-27_20261207T025800_643794Z/best_20261207T034155_873003Z/metrics.json) | 93.37% | 96.11% | 91.94% | 94.0250% | 0.018 |

### 4.2 학습 중 변화

DQN Dense의 학습 초반 8,192스텝과 후반 8,192스텝을 비교하면 평균 에피소드 보상은 **0.254 → 1.130**, 평균 에피소드 길이는 **1.959 → 1.127스텝**, 학습 중 이미지 성공률은 **73.31% → 95.39%**로 바뀌었습니다. [학습 및 검증 로그](outputs/full/)

![DQN Dense의 에피소드 보상, 길이, 성공률 및 검증 지표](outputs/full/dqn_dense/seed-27_20261207T025156_415023Z/learning_curves.png)

## 5. 재현 방법과 제출 자료

공식 아카이브를 풀어 저장소 루트의 `data/FASDD_CV`에 배치합니다. `images`, `annotations/YOLO_CV/labels`, `annotations/YOLO_CV/{train,val,test}.txt`가 필요합니다. [데이터 배치 안내](data/README.md)

```bash
python -m pip install -r requirements-ubuntu.txt
python scripts/train.py --experiment dqn_dense --profile smoke
```

전체 정책을 다시 학습하려면 아래 명령을 실행합니다. 첫 실험에서 생성한 YOLO 캐시는 이후 실험에서 공유합니다.

```bash
for experiment in dqn_dense dqn_sparse ppo_dense a2c_dense; do
  python scripts/train.py --experiment "$experiment" --profile full || break
done
```

제공된 시드 27의 `best.zip`을 전체 테스트 세트로 평가하면 정책별 `metrics.json`과 `predictions.csv`가 `results/full/` 아래에 저장됩니다.

```bash
for checkpoint in outputs/full/*/seed-27_*/best.zip; do
  python scripts/test.py --checkpoint "$checkpoint" || break
done
```

[한 페이지 보고서](docs/고급강화학습_기말과제_보고서.docx) · [AI 활용 대화 기록](docs/AI_활용_대화기록.json) · [과제 안내 및 설계 문서](docs/) · [모델 출처와 라이선스](weights/README.md)

## 결론

네 정책 중 PPO Dense와 A2C Dense의 불꽃 위치 검출률이 **96.11%**로 가장 높았습니다. DQN 두 조건은 균형 성공률 **95.29%** 수준을 기록했고, Dense 조건은 이미지당 평균 확대 횟수를 **0.706회에서 0.102회**로 줄였습니다. 같은 DQN의 두 보상 조건을 비교했을 때, 가장 뚜렷한 차이는 정책이 추가 검사를 얼마나 자주 선택했는지에 있었습니다.
