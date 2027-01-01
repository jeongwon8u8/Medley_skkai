"""Tables of internal metrics. No subject output."""
import pandas as pd
from pathlib import Path
def fmt(x):
    return f'{x:.4f}' if isinstance(x,float) else str(x)
def table(df,cols):
    return '|모델|'+'|'.join(cols)+'|\n|---|'+'---:|'*len(cols)+'\n'+'\n'.join('|'+str(k)+'|'+'|'.join(fmt(v) for v in row)+'|' for k,row in df[cols].iterrows())
def selected(tag):
    return pd.read_csv(tag+'_summary.csv').set_index('model')
def cohort(tag):
    a=pd.read_csv(tag+'_trials.csv')
    b=pd.read_csv(tag+'_selected.csv')
    return a.merge(b[['dev','trial']],on=['dev','trial']).groupby(['model','cohort']).mean(numeric_only=True)
d=selected('D07')
rows=['majority','down','fixed','R56','tuned_joint']+['D'+str(i) for i in range(1,9)]
s=d.loc[rows].copy()
s.loc['T07']=selected('T07').loc['D3linear']
s.loc['E07']=selected('E07').loc['expert']
s.loc['G07']=selected('G07').loc['locked']
parts=['# 방향 제어 비교표','내부 검증 168명씩 5개 개발군 평균이다. 중복 환자가 있어 독립 표본 840명으로 해석할 수 없다. D07은 계열 내 선택, E07은 5시드 정련, G07은 고정된 10시드 결과다. 각 행의 실제 탐색 수가 다르다. 방향은 전체 환자 대비 적중률, active는 보정 적용자 내 적중률이다. 무보정은 전체·방향별 적중으로 세지 않는다.',
       table(s,['mae','rmse','direction','balanced','up','down','coverage','active','improved']),
       '## 환자당 보정 효과와 방향 점수',
       'size는 평균 절대 보정이다. benefit, wrong, over는 각각 오차 감소분, 반대 방향 손해, 올바른 방향의 과보정 손해를 전체 인원으로 나눈 값이다. Brier와 10구간 ECE는 D07.md의 출력 정의에 따라 해석해야 한다. 특히 회귀 점수의 sigmoid는 확률 보정 모델이 아니다.',
       table(s,['size','benefit','wrong','over','brier','ece'])]
cs=[]
for tag,models in [('D07',rows),('T07',['D3linear']),('E07',['expert']),('G07',['locked'])]:
    a=cohort(tag)
    for m in models:
        for group in ['pd_eeg','iowa']:
            v=a.loc[(m,group)].copy();v.name=m+' '+group;cs.append(v)
parts+=['## 코호트별 선택 모델',table(pd.DataFrame(cs),['mae','rmse','direction','balanced','up','down','coverage','improved'])]
d0=pd.read_csv('D07_trials.csv')
common=d0[d0.cohort=='all'].groupby('model').mean(numeric_only=True)
parts+=['## 동일 7개 프로필 평균','각 손실별 최고 설정을 뽑기 전의 비교다. 초기 가중치는 같고 학습 중 dropout 난수는 경로마다 다르다.',
        table(common.loc[['huber','mse','mae','D1','wrong','over','harm','D2','focal','cal','D5','D6']],['mae','direction','balanced','wrong','over','brier'])]
e=pd.read_csv('E07_trials.csv')
ab=e[e.cohort=='all'].groupby('trial').mean(numeric_only=True)
ab=ab.loc[['expert@'+str(i) for i in range(42)]]
parts+=['## E07 프로필별 5시드 비교','E07_config.csv의 전체 설정을 사용했다. 0 기본, 1–6 구조와 최적화, 7–11 방향 및 크기 손실, 12–17 조합, 18–19 신뢰도, 20–25 부호 강도, 26–29 직접 부호, 30–33 손해, 34–37 과보정, 38–41 부호 학습의 중립 범위다.',table(ab,['mae','direction','balanced','up','down','wrong','over'])]
g=selected('G07')
parts+=['## 고정 설정 대조','locked와 같은 초기화로 해당 요소만 변경했다. 비활성 항은 그대로 둬 차이가 0이다. linear는 은닉층을 없애므로 입력 차원에 따른 초기화가 달라진다.',
        table(g,['mae','direction','balanced','up','down','coverage','wrong','over'])]
Path('direction_tables.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
