# FASDD_CV로 학습한 YOLO11m 베이스라인

[`yolo11m_fasdd_best.pt`](yolo11m_fasdd_best.pt)는 Ultralytics의 사전 학습 가중치 `yolo11m.pt`를 FASDD_CV로 미세조정하여 얻은 `best.pt`입니다. 총 200 epoch 동안 학습했고, 검증 점수가 가장 높았던 **104번째 epoch**의 가중치를 강화학습 실험의 공통 탐지기로 사용했습니다. [YOLO11 모델](https://docs.ultralytics.com/models/yolo11)

## 데이터와 학습 절차

Science Data Bank에서 `FASDD_CV.zip`을 다운로드하고 `annotations/YOLO_CV/`의 공식 분할 목록을 사용했습니다. `train` 이미지 **47,660장**으로 YOLO 파라미터를 업데이트하고, 매 epoch가 끝날 때 `val` 이미지 **31,770장**으로 검증했습니다. `test` 이미지 **15,884장**은 별도로 보관하여 학습이 끝난 뒤 최종 평가에 사용했습니다. 체크포인트의 클래스 정의는 `0: fire`, `1: smoke`이며, 강화학습과 그 성능 비교에서는 `fire` 클래스만 사용했습니다. [FASDD 공식 배포](https://doi.org/10.57760/sciencedb.j00104.00103) · [FASDD 논문](https://doi.org/10.1080/10095020.2024.2347922)

학습에는 **Ultralytics 8.4.118**의 객체 탐지 학습 루틴을 사용했습니다. 원본 실행의 `args.yaml`에는 `model`과 `resume`에 `last.pt`가 기록되어 있으며, 이는 기존 학습을 체크포인트에서 이어서 실행한 설정입니다. `results.csv`에는 1~200 epoch의 연속 기록이 있습니다. [Ultralytics 학습 및 재개 방식](https://docs.ultralytics.com/modes/train/)

## 주요 학습 설정

| 항목 | 기록된 설정 |
| --- | --- |
| 작업 방식 | `task: detect`, `mode: train`, `pretrained: true`, `cls_remap: true`, `single_cls: false`, `classes: null` |
| 학습 길이 | `epochs: 200`, `patience: 0`으로 조기 종료 비활성화 |
| 입력 및 배치 | `imgsz: 640`, `batch: 8`, `rect: false`, `multi_scale: 0.0`, `fraction: 1.0` |
| GPU 및 실행 | RTX 3070, `device: '0'`, `workers: 4`, `amp: true`, `cache: false` |
| 옵티마이저 및 스케줄 | `optimizer: auto`, `cos_lr: false`, `lrf: 0.01`, `nbs: 64`, `weight_decay: 0.0005` |
| 워밍업 | `warmup_epochs: 3.0`, `warmup_momentum: 0.8`, `warmup_bias_lr: 0.0` |
| 탐지 손실 가중치 | `box: 7.5`, `cls: 0.5`, `dfl: 1.5` |
| 색상 증강 | `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4` |
| 기하·혼합 증강 | `translate: 0.1`, `scale: 0.5`, `fliplr: 0.5`, `mosaic: 1.0`, `close_mosaic: 10`, `mixup: 0.0`, `cutmix: 0.0` |
| 검증 및 저장 | `val: true`, `split: val`, NMS `iou: 0.7`, `max_det: 300`, `save: true`, `save_period: -1` |
| 난수 및 결정성 | `seed: 0`, `deterministic: true` |

`args.yaml`에 기록된 `lr0: 0.01`과 `momentum: 0.937`은 설정 파일의 값입니다. `optimizer: auto`에서는 Ultralytics가 옵티마이저와 초기 학습률 등 관련 설정을 선택합니다. 원본 중간 체크포인트의 옵티마이저 기록에서 MuSGD와 주요 파라미터 그룹의 초기 학습률 `0.03`을 확인했습니다. 그룹별·에폭별 실제 학습률은 `results.csv`의 `lr/pg*` 열에 있습니다. 배포용 `args.yaml`은 원본 PC의 절대 경로 항목을 상대 경로로 바꾼 실행 기록입니다. [Ultralytics 학습 설정](https://docs.ultralytics.com/usage/cfg/) · [Ultralytics 8.4.118 트레이너](https://github.com/ultralytics/ultralytics/blob/v8.4.118/ultralytics/engine/trainer.py)

## 104번째 epoch의 가중치 선택

Ultralytics는 각 epoch의 검증 점수인 `fitness`를 기준으로 `best.pt`를 갱신합니다. 이 실행에서는 체크포인트 메타데이터의 `fitness`와 104번째 epoch의 검증 mAP50–95가 `0.53241`로 일치했습니다. 학습 로그의 200개 행에서 가장 높은 값입니다. 아래 수치는 YOLO의 검증 로그에서 확인한 값입니다. [Ultralytics 체크포인트 선택 기준](https://docs.ultralytics.com/guides/custom-trainer/)

| 검증 시점 | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| 104 epoch · `best.pt` | 79.106% | 68.941% | 78.514% | **53.241%** |
| 200 epoch · 마지막 학습 시점 | 77.016% | 68.477% | 73.472% | 48.398% |

![YOLO11m의 1~200 epoch 학습·검증 손실 및 검증 탐지 지표](../baseline/yolo11m_fasdd_baseline_200epoch/results.png)

## 강화학습에서 사용한 방식

원본 `best.pt`를 `weights/yolo11m_fasdd_best.pt`로 복사했습니다. DQN Dense, DQN Sparse, PPO Dense, A2C Dense는 모두 이 가중치를 고정한 채 전체 이미지와 확대 영역의 불꽃 탐지 결과를 입력받았습니다. 각 정책은 어떤 영역을 확대할지와 최종 불꽃 판정을 학습했습니다. 비교 기준은 같은 YOLO11m이 전체 이미지를 한 번 추론하고 불꽃 신뢰도 `0.25`로 판정하는 방식입니다. [강화학습 설정](../config/experiments.json) · [독립 테스트 결과](../results/full/test_comparison_seed27.json)

SHA-256 `01d1d2e53b8844a9f6484c875090f613c349a12169d50c456764868147d5eef3`

## 실험 기록과 출처

- [학습 기록 폴더](../baseline/yolo11m_fasdd_baseline_200epoch/)에 [전체 설정](../baseline/yolo11m_fasdd_baseline_200epoch/args.yaml), [200 epoch 로그](../baseline/yolo11m_fasdd_baseline_200epoch/results.csv), [PR 곡선](../baseline/yolo11m_fasdd_baseline_200epoch/BoxPR_curve.png), [혼동 행렬](../baseline/yolo11m_fasdd_baseline_200epoch/confusion_matrix.png)과 학습·검증 배치 예시를 보관했습니다. 원본 실행 폴더의 `weights/`는 제외했으며, 실험에 사용한 `best.pt`는 이 문서 위의 체크포인트에서 받을 수 있습니다.
- `train_batch*.jpg`와 `val_batch*.jpg`는 Ming Wang, Peng Yue, Liangcun Jiang, Dayu Yu, Tianyu Tuo, Jian Li의 FASDD_CV 이미지를 활용한 시각화입니다. Ultralytics가 이미지를 재배치하고 증강하거나 정답·예측 박스를 덧붙여 생성한 배치 예시이며, 이 시각화는 원 데이터와 같은 **CC BY-SA 4.0**으로 제공합니다. [Science Data Bank 원본](https://doi.org/10.57760/sciencedb.j00104.00103) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- YOLO 체크포인트 메타데이터의 라이선스 표기는 `AGPL-3.0`입니다. [Ultralytics 라이선스](https://www.ultralytics.com/license)
