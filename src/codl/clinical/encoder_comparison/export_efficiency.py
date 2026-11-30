import sys
import pandas as pd,numpy as np
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
d=pd.read_csv(sys.argv[1])
for _,g in d.groupby(['experiment','model']):
 assert g.parameters.nunique()==1
d=d.query('fold==1').copy()
ft=d.query("model=='team_ft'").set_index('experiment')
for col,new in [('parameters','파라미터 배수'),('b1_ms','1명 시간 배수')]:
 d[new]=d[col]/d.experiment.map(ft[col])
d['MAE 차이']=d.OOF_MAE-d.experiment.map(ft.OOF_MAE)
print(d[d.experiment.isin(['pd_C1','C0_all','pd_eeg_motor'])].pivot_table(index='model',columns='experiment',values=['parameters','OOF_MAE','b1_ms']).round(4).to_string())
print(d[d.experiment=='pd_C1'][['model','b16_ms']].to_string(index=False))
d['가중치 KiB (FP32 환산)']=d.parameters*4/1024
d=d.rename(columns={'experiment':'조건','model':'모델','parameters':'예측 파라미터','local_fitted':'로컬 추정 파라미터¹','OOF_MAE':'OOF MAE','b1_ms':'1명 ms','b16_ms':'16명 ms'}).drop(columns='fold')
notes=['MAE는 기존 실험 OOF, 지연은 별도 CPU 벤치마크. delta=모델 MAE−같은 조건 FT MAE. 낮을수록 좋음.',
'파라미터는 회귀 헤드를 포함해 예측에 보유한 계수/가중치 수. Ridge 절편 포함. 평균 기준선은 평균값 1개.',
'¹ 신경망은 optimizer에 등록되는 파라미터. FT의 미사용 범주·결측 분기 등도 포함. 고정 사전학습 TabICLv2의 로컬 추정은 0.',
'FP32 환산 KiB는 가중치 개수×4/1024. 실제 peak RAM, 모델 파일 크기, activation, sklearn 객체, TabICL train context와 별개.',
'시간: AMD EPYC 9V74, CPU 1스레드. Fold 1의 test 앞 1명/16명. 16명 수치는 배치 전체. 각 경로 warmup 2회.',
'신경망 등은 100회씩 7구간 중앙값, TabICLv2는 5회 중앙값. 순전파: torch.inference_mode, FP32. 앙상블은 3개 순차 실행.',
'로컬 신경망은 동일 구조를 재생성한 가중치로 측정. sklearn 계수는 추론 API 측정용 fit. 점수는 이전 실험 가중치로 얻은 OOF.',
'로컬 모델은 표준화된 입력을 만들고 나서 시간 측정. TabICLv2는 CPU fit 후 predict API 전체(내부 변환, 8개 추정기, context 포함).',
'데이터 로딩, 외부 전처리, 모델 초기화 및 학습 시간 제외. 하드웨어·백엔드·배치에 따라 지연이 달라짐.',
'통합 C0 210명, Iowa 100명, PD-EEG 108명. fold1 train 수는 각각 134,63,69. OOF는 기존 5-fold/3 seed 규칙.',
'1차, 후속, 임상영역·게이트 추가 실험 결과 반영. 영역별 모델은 질환 분기 입력이 필요한 구조.',
'잔차 인코더 21=기본 Ridge 4+보정 MLP 17. 선형 보정 7=4+3. 두 모델의 훈련에는 inner cross-fitting 비용이 추가됨.',
'FT 전체=312p+65, tokenizer만=40p. p=2/3/5에서 임베딩 부분은 80/120/200개. p는 입력 열 수.',
'학습 총시간과 peak RAM은 이번 비교에서 미측정. 기존 OOF에서 같은 모델/seed 예측을 다시 평균해 새 점수를 만들지 않음.']
with pd.ExcelWriter(sys.argv[2],engine='openpyxl') as w:
 for name,df in [('비교',d),('측정 기준',pd.DataFrame({'설명':notes}))]:
  df.to_excel(w,sheet_name=name,index=False)
  ws=w.sheets[name];ws.freeze_panes='C2' if name=='비교' else 'A2';ws.auto_filter.ref=ws.dimensions
  for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='274C60')
  for i,col in enumerate(df.columns,1):
   ws.column_dimensions[get_column_letter(i)].width=134 if name=='측정 기준' else max(19,len(col)*2+4,24 if i<3 else 0)
   if pd.api.types.is_float_dtype(df[col]):
    for cell in list(ws.columns)[i-1][1:]:cell.number_format='0.0000'
