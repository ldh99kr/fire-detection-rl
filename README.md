# YOLO11m 기반 불꽃 탐지 강화학습

고정된 YOLO11m의 불꽃 검출 결과를 바탕으로 정지 이미지의 확대 검사와 최종 판정을 학습합니다. DQN Dense, DQN Sparse, PPO Dense, A2C Dense를 동일한 데이터, 탐지기, 시드 27, 32,768 환경 스텝으로 비교했습니다.

## 제출 자료

- [한 페이지 보고서](docs/고급강화학습_기말과제_보고서.docx)와 [AI 활용 대화 기록](docs/AI_활용_대화기록.json)
- [검증 결과 및 네 정책 체크포인트 경로](results/full/validation_comparison_seed27.json)
- [독립 테스트 성능과 해석](results/full/test_comparison_seed27.json) 및 [성능 비교 그래프](results/full/test_comparison_seed27.png)
- `outputs/full/`의 정책별 `best.zip`, `last.zip`, 학습 곡선, 검증 지표 및 설정
- `results/full/`의 실험별 전체 테스트 집계와 이미지별 `predictions.csv`

## 데이터와 실행 환경

공식 FASDD_CV 아카이브를 풀어 `data/FASDD_CV`에 배치합니다. `images`, `annotations/YOLO_CV/labels`, 해당 폴더의 `train.txt`, `val.txt`, `test.txt`가 필요합니다. 테스트 분할 15,884장의 이미지 순서는 원본 목록을 사용합니다. [Science Data Bank 공식 배포](https://doi.org/10.57760/sciencedb.j00104.00103) · [FASDD 원 논문](https://doi.org/10.1080/10095020.2024.2347922)

탐지기는 `weights/yolo11m_fasdd_best.pt`를 사용합니다. 학습에는 두 클래스를 가진 기존 모델을 로드하며, 강화학습 입력과 평가에는 `fire` 클래스 0만 사용합니다. [체크포인트 출처와 SHA-256](weights/README.md)

검증 환경은 Ubuntu 22.04 WSL2, Python 3.10.21, PyTorch 2.14.0+cu130, Gymnasium 1.3.0, Stable-Baselines3 2.9.0, Ultralytics 8.4.118입니다. 저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements-ubuntu.txt
python scripts/train.py --experiment dqn_dense --profile smoke
```

전체 실험군을 처음부터 다시 학습하려면 같은 설정에서 `--profile full`을 사용합니다. 첫 실행이 만든 YOLO 캐시를 이후 실험이 공유합니다.

```bash
for experiment in dqn_dense dqn_sparse ppo_dense a2c_dense; do
  python scripts/train.py --experiment "$experiment" --profile full || break
done
```

제공된 네 `best.zip`을 같은 전체 테스트 세트로 다시 평가합니다. 새 비교 자료와 실행 로그는 `reproductions/`의 실행별 폴더에 저장됩니다.

```bash
python scripts/reproduce_test.py
```

새로 학습한 정책은 학습 출력에 표시된 `best.zip`을 `python scripts/test.py --checkpoint <체크포인트>`에 입력해 평가합니다. 제출본의 실행 설정은 이 저장소의 상대 경로로 연결했으며, 기록된 성능 수치와 모델 파일은 원 실험 결과를 보존합니다.

## 핵심 결과

두 DQN의 테스트 균형 성공률은 약 95.29%였습니다. Dense 조건은 Sparse 조건보다 평균 확대 횟수를 약 86% 줄였습니다. 같은 YOLO를 전체 사진에 한 번 적용한 기준은 균형 성공률 95.74%, 오경보율 4.43%를 기록했습니다.

데이터 원본은 배포처에서 받고, 원 배포처의 자료 이용 조건을 따릅니다. Ultralytics 모델의 출처와 라이선스 안내는 `weights/README.md`에 기록했습니다.
