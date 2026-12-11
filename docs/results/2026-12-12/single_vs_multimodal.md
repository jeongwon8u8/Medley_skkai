# 모달리티별 추가 예측 가치

## 1. EEG 추가 가치

보정 후 우월성이 확인된 조합 없음

## 2. 임상정보 추가 가치

7ch channel_attention

## 3. 두 단일 기준선 대비

보정 후 우월성이 확인된 조합 없음

주 비교 결과

- 7ch concat_residual vs clinical_only: Δ -0.0661, CI [-0.1849, 0.0518], Holm p 0.9824
- 7ch eeg_mlp vs clinical_only: Δ 0.1740, CI [-0.0137, 0.3592], Holm p 0.1387
- 20ch concat_residual vs clinical_only: Δ -0.0158, CI [-0.1055, 0.0739], Holm p 0.9824
- 20ch eeg_mlp vs clinical_only: Δ 0.2230, CI [0.0231, 0.4217], Holm p 0.03717

## 4. 채널 구성

- 7ch concat_residual vs concat_residual: Δ -0.0503, CI [-0.1577, 0.0546], Holm p 1
- 7ch eeg_mlp vs eeg_mlp: Δ -0.0490, CI [-0.1538, 0.0550], Holm p 1

## 5. 코호트 편중

- pd_eeg 7ch concat_residual vs clinical_only: Δ -0.0600, CI [-0.2020, 0.0771], Holm p 1
- pd_eeg 7ch eeg_mlp vs clinical_only: Δ 0.2793, CI [0.0334, 0.5145], Holm p 0.03419
- pd_eeg 20ch concat_residual vs clinical_only: Δ -0.0131, CI [-0.1209, 0.0973], Holm p 1
- pd_eeg 20ch eeg_mlp vs clinical_only: Δ 0.2800, CI [0.0135, 0.5445], Holm p 0.04667
- iowa 7ch concat_residual vs clinical_only: Δ -0.0728, CI [-0.2641, 0.1220], Holm p 1
- iowa 7ch eeg_mlp vs clinical_only: Δ 0.0580, CI [-0.2355, 0.3479], Holm p 1
- iowa 20ch concat_residual vs clinical_only: Δ -0.0188, CI [-0.1651, 0.1318], Holm p 1
- iowa 20ch eeg_mlp vs clinical_only: Δ 0.1602, CI [-0.1506, 0.4617], Holm p 0.875

## 6. 구조 복잡도의 추가 가치

보정 후 우월성이 확인된 조합 없음

근거 파일은 `../../audit/`, `../statistics/`, `../predictions/`이다.
