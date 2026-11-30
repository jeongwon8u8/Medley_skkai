# PD 임상정보 인코더 비교

Python 3.12, PyTorch, NumPy, pandas, scikit-learn이 필요합니다. 팀 FT 모델은 아래 고정 커밋에서 직접 불러옵니다. 자체 인코더는 encoders.py의 encode(x)로 환자 벡터를 반환합니다.

```bash
python -m pip install torch numpy pandas scikit-learn
git clone --branch feat/clinical-moca-ridge-c0-c1 https://github.com/jeongwon8u8/Medley_skkai.git medley-ft
git -C medley-ft checkout c90cfec9d85e5c29021b2adb33cedec4daf2476e
python run.py --package /path/to/Clinical_Dataset.zip --team-repo ./medley-ft --pd-eeg /path/to/ds007526/participants.tsv --iowa /path/to/ds004584/participants.tsv --out ./results
```

C0만 실행하려면 마지막 명령에서 --pd-eeg와 --iowa 인수를 생략합니다. 패키지는 PR #4 형식의 원본 ZIP 또는 압축을 푼 폴더를 사용합니다. 원자료는 각각 ds007526 v1.0.2 및 ds004584 v1.0.0 배포본을 사용합니다. 분석 대상은 패키지 UID로 한정하며 환자별 나이·성별·MoCA의 일치도 검증합니다. C1 유병기간은 원자료의 개월 단위, LEDD는 일일 mg 단위입니다.

## 비교 조건

- C0_all은 210명에서 평균 예측, Ridge, 팀 FT, MLP, 가산 스플라인과 절점 제거 대조군을 비교합니다.
- pd_eeg_motor 및 iowa_motor는 코호트 안에서 age, sex, 해당 코호트의 운동점수를 사용합니다. 각 matched_C0는 동일 환자·fold에서 운동점수만 제외합니다.
- pd_C1은 age, sex, MDS-UPDRS III, disease_duration, ledd가 완비된 PD-EEG 환자만 사용합니다. pd_C1_matched_C0는 동일한 환자·fold를 사용합니다.
- C1에서는 운동점수 × 유병기간 상호작용, 인구학·질환 영역별 인코더, 환자별 변수 게이트도 비교합니다.
- Iowa에서는 운동검사 Part III 사용이 보고됐지만 공개 변수 설명에서 MDS 개정판 및 채점 범위를 확인하지 못했습니다. 운동점수 포함 조건은 코호트별로 학습합니다.

## 학습과 출력

5개 fold의 기존 환자 배정을 사용합니다. 연속형 입력의 표준화와 변수별 스플라인 절점(1/3, 2/3 분위수)은 train에서 계산합니다. 모든 신경망에서 MoCA를 train 평균으로 중심화하고, 1점 단위 Huber loss, 학습률 0.001, AdamW weight decay 0.01, 배치 16, 최대 200 epoch, validation MAE 기준 patience 20을 사용합니다. 이 첫 비교에서는 신경망 하이퍼파라미터를 고정했습니다. 팀 FT의 tokenizer·집계·head는 원 구현이고 학습 루프는 다른 후보와 공유합니다. Ridge의 alpha는 validation MAE로 정합니다. 각 seed는 독립 반복입니다.

oof.csv는 환자·모델·fold·seed별 예측과 절대오차입니다. mae_by_seed.csv는 환자 단위 OOF MAE, mae_summary.csv는 seed별 MAE 평균·최솟값·최댓값입니다. 같은 환자, 조건, seed의 절대오차를 대응시켜 비교하세요. C0_all과 pd_C1의 MAE 차이에는 코호트·환자 차이가 포함됩니다. C1의 추가 효과는 pd_C1_matched_C0와 비교합니다. 기본 seed는 7, 17, 27입니다.

## 근거 자료

- PD-EEG [변수 사전](https://github.com/OpenNeuroDatasets/ds007526/blob/1.0.2/participants.json)
- Iowa [변수 사전](https://github.com/OpenNeuroDatasets/ds004584/blob/1.0.0/participants.json), [코호트 논문](https://doi.org/10.1038/s41531-023-00602-0)
- [팀 패키지 파이프라인 PR #4](https://github.com/jeongwon8u8/Medley_skkai/pull/4)

## 후속 실험

소형 TabM, TabICLv2 및 Ridge 기반 잔차 보정 실행 방법은 [FOLLOWUP.md](FOLLOWUP.md)에 있습니다. 영역별·게이트 추가 실험은 [supplement/README.md](supplement/README.md)를 참고하세요. 후속 집계와 추가 실험의 원본 OOF 입력으로 1차 실행 결과인 `oof.csv`를 사용할 수 있습니다. 출력 폴더는 저장소 바깥에 지정하세요.
