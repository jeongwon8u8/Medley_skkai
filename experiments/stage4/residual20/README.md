# MEDLEY 20채널 Residual Fusion

기준 커밋 1353bb1. [사전 규칙](protocol.md) · [선형 실험](L20.md) · [신경망 선별과 정련 근거](N20.md)

## 재현과 복구

기존 stage3 guard 환경에 PyTorch CPU, NumPy, SciPy, scikit-learn, pandas가 필요하다. 원본 v3와 비공개 캐시가 있는 승인된 로컬 경로를 첫 인자로 지정한다. inner01, refine01, neural01, analysis01 복원본이 필요하다. 민감한 입력과 res20 디렉터리를 저장소에 두지 않는다. 작업 디렉터리는 이 문서가 있는 폴더다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python study.py $d
python summary.py $d L20
python network.py $d
python summary.py $d N20
python optimize.py $d H20
python summary.py $d H20
python optimize.py $d V20
python summary.py $d V20
python evaluate.py $d
```

실제 실행 시 단계마다 백업과 검증, 공개 집계 커밋과 원격 확인을 마치고 다음 단계로 넘어간다. L20은 npz, 신경망은 각 개발군 완료 후 python bundle.py $d N20 같은 명령으로 압축하고 승인된 비공개 Drive dataset에 MEDLEY_res20_ 접두사로 저장한다. 재다운로드 시 접두사를 제거해 res20/restored01에 두고 python audit.py $d N20 등으로 비교한다. 다른 호스트에서 복구 시 해시 목록과 내용이 일치하는 npz와 pt를 res20에 복원한다. 소스 바이트와 줄바꿈도 유지한다. 완료된 npz는 서명 확인 후 건너뛰고 미완료 계산은 일치하는 로컬 pt에서 재개한다. 중간 epoch 체크포인트는 로컬에 있고 외부 복구 단위는 완료된 개발군이다. 업로드와 Git 작업은 별도 세션에서 처리하며 학습 스크립트에 인증정보를 넣지 않는다.

## 결과 파일

- metrics는 5개 개발군 평균이며 passed는 통과 수다. folds의 trial은 0부터 시작한다.
- configs와 trials는 신경망 설정과 개별 검증 오차다. H20의 네 종료 시점은 같은 학습 경로를 공유한다. V20의 첫 다섯 시드는 H20을 재사용한다.
- seed는 해당 개발군의 선택 설정에서 개별 초기화 결과다. diagnostic은 로그 θ/α와 보정량 및 이득 사이의 순위상관과 환자당 손해다.
- V20_paired의 paired_gain은 R56 절대오차에서 후보 절대오차를 뺀 값이다. dz는 대응 차이 평균을 차이의 표본 표준편차로 나눈 값이다. lo와 hi는 코호트별 표본 수를 유지한 환자 재추출 10,000회의 백분위 구간이다. 재학습과 모델 선택의 불확실성을 포함하지 않는다. 외부 일반화 추론에 사용하지 않는다.
