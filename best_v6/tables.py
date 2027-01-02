"""Build human-readable contrasts from the checked aggregate export."""

from pathlib import Path
import pandas as pd


def render():
    rows = pd.read_csv("results/summary.csv").set_index("arm")
    seen = set()
    text = [
        "# 20채널 MAE10 통제 비교",
        "",
        "ΔMAE는 변경 모델에서 기준 모델을 뺀 값이다. 양수이면 해당 변경 후 오차가 커졌다. 방향 및 균형 정확도는 %로 표시한다. 악화 수는 MAE가 1e−8보다 많이 증가한 개발 세트 수다. 동일한 기준 모델은 각 표의 첫 행에 반복했다.",
        "",
        "95% 구간은 각 환자의 네 번의 절대오차 차이를 평균한 뒤 코호트별 환자 수를 유지하여 5,000회 복원추출한 백분위 구간이다. 이미 학습된 모델의 예측에 조건부인 기술 통계다. 재학습의 불확실성이나 다중 비교를 반영하지 않는다. 0을 포함하는 작은 차이로 우열을 단정하지 않는다.",
        "",
        "설정과 해석은 [README](README.md), 정확한 수치와 코호트별 MAE는 [집계표](results/summary.csv), 개발 세트별 효과는 [대응 비교](results/paired.csv), 신경망의 기준값과 변경값은 [프로필별 변경표](results/parameters.csv)에서 확인할 수 있다.",
    ]

    def section(title, names):
        text.extend(
            [
                "",
                "## " + title,
                "",
                "| 조건 | MAE | ΔMAE | 95% 구간 | 방향 | 균형 | 악화 수 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key in ["best", *names]:
            seen.add(key)
            r = rows.loc[key]
            text.append(
                f"| {key} | {r.mae:.4f} | {r.delta_mae:+.4f} | {r.low95:+.4f} ~ {r.high95:+.4f} | {100 * r.direction:.2f} | {100 * r.balanced:.2f} | {int(r.worse_devs)}/5 |"
            )

    section(
        "전체 경로 모달리티와 용량 대조군",
        [
            "anchor",
            "clinical_network",
            "clinical",
            "eeg",
            "lead",
            "spectral",
            "connect",
            "noLead",
            "noSpectral",
            "noConnectivity",
        ],
    )
    for label, prefix in [
        ("기존 동일 조건 결과", "prior_"),
        ("Expert와 Joint의 결합", "blend_"),
        ("게이트와 방향별 배율", "gate_"),
        ("게이트 단일 입력 제거", "omit_"),
        ("그룹 커널과 재학습한 게이트", "kernel_"),
        ("게이트 보조 예측기", ("aux_", "eeg_")),
        ("방향 전문가", "expert_"),
        ("Joint 잔차망", "joint_"),
    ]:
        section(label, [k for k in rows.index if k.startswith(prefix)])
    assert set(rows.index) == seen, set(rows.index) - seen
    Path("ABLATION.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
