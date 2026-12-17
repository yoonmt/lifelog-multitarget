# 데이터 확보 및 이용 범위

[제5회 ETRI 휴먼이해 인공지능 논문경진대회](https://www.dacon.io/competitions/official/236690/overview/description)는 한국전자통신연구원(ETRI)의 데이터를 활용한 DACON 대회다. 이 저장소는 센서 자료, 가공 테이블, 사용자별 기록, 모델 파일, 예측 CSV 및 제출본을 배포하지 않는다.

## 입력 준비

1. [DACON 데이터 안내](https://dacon.io/competitions/official/236690/data)에서 참가 및 이용 요건을 확인한다. 타깃 정의는 제공 문서 ch2026_metrics_description.pdf를 참고한다.
2. [ETRI e-PreTX](https://epretx.etri.re.kr/dataDetail?lang=ko&id=459)의 회원가입·로그인과 자료별 승인 절차를 따르고, 이용이 허용된 파일만 사용한다. 이 저장소에 데이터를 넣지 않는다.
3. --data-dir로 지정할 외부 폴더에 아래 파일을 둔다.

| 입력 | 형식 |
|---|---|
| ch2026_metrics_train.csv | subject_id, sleep_date, lifelog_date와 Q1~Q3, S1~S4 이진 정답 |
| ch2026_submission_sample.csv | 동일한 세 키와 일곱 확률 열을 갖는 양식 |
| ch2025_data_items/ch2025_종류.parquet | timestamp, 개인 키, 센서 고유 열과 중첩 자료형 유지 |

스마트폰은 mACStatus, mActivity, mAmbience, mBle, mGps, mLight, mScreenStatus, mUsageStats, mWifi를, 웨어러블은 wHr, wLight, wPedo를 사용한다. 센서 파일명과 대회 CSV 파일명의 연도가 다르다.

## 개인 실험 파일이 필요한 검증

공식 배포본으로 7차 실험을 실행할 수 있다. 57차와 93차는 비공개 중간 예측이 필요하므로 공개 파일만으로 실행할 수 없다.

- 57차는 학습 표와 같은 순서의 세 키와 pred_57_Q3, pred_57_S2, pred_57_S3, pred_57_S4 열을 읽는다.
- 93차는 83_05, 84_05, 85_01, 86_05, 88_05, 89_05, 90_05, 91_06, 92_05를 [REFS](../src/postprocess_93.py)에 명시한 상대 경로로 읽는다. 88차는 공통 입력 검사용이며 05번 계산에는 사용되지 않는다. 키나 정렬 순서가 기준 파일과 다르면 중단한다. 반환값은 메모리에서만 유지하고 콘솔에는 행 수만 표시한다.

## 출처 및 이용 조건

2026년 12월 16일 DACON 운영진이 참가자의 개별 문의에 출처 표기를 조건으로 답변했다. 문의 범위는 대회 종료 후 직접 작성한 코드의 GitHub 공개, 비공개 로컬 환경의 개인 학습·교육 목적 재분석, 공식 점수·순위 및 방법론의 포트폴리오 기재다. 이 답변이 타인에게 데이터 사용권을 부여하지 않는다. 데이터·예측·모델 재배포와 상업적 이용은 포함되지 않는다.

[DACON 동의사항 제7·8조](https://dacon.io/competitions/official/236690/overview/agreement), [대회 규칙](https://www.dacon.io/competitions/official/236690/overview/rules), [e-PreTX 이용약관 제11조](https://epretx.etri.re.kr/epretx/terms)를 함께 확인한다. ETRI의 공개 약관은 게시물의 권리와 제3자 권리 보호를 다룬다. 로그인 후 자료별 추가 약정은 별도로 확인해야 한다.

참고한 [LightGBM v9 공개 글](https://dacon.io/competitions/official/236690/codeshare/13972)의 권리는 원저자에게 있다. 사용한 라이브러리는 [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [PyArrow](https://arrow.apache.org/docs/python/), [scikit-learn](https://scikit-learn.org/), [LightGBM](https://lightgbm.readthedocs.io/)이다. 버전은 [requirements.txt](../requirements.txt)를 따른다.
