# ⚾ 타구 데이터로 홈런타자 분류하기

MLB 타자들의 **스윙 속도·타구 속도·발사각** 세 가지 지표만으로 시즌 홈런 20개 이상의 타자(홈런타자)를 구분할 수 있는지 Keras 딥러닝 모델로 확인한 실습 프로젝트입니다.

## 📁 파일 구성

| 파일 | 설명 |
| --- | --- |
| `00.ipynb` | 데이터 전처리 → 모델 학습 → 평가 → 비교까지 담은 Google Colab 노트북 |
| `stats.csv` | 2026 시즌 타자 318명의 기록 데이터 |
| `README.md` | 프로젝트 설명 문서 |

## 📊 데이터 (`stats.csv`)

- **규모**: 318행 × 11열 (2026 시즌, 선수 중복 없음, 결측치 없음)
- **컬럼**

| 컬럼 | 설명 |
| --- | --- |
| `last_name, first_name` | 선수 이름 |
| `player_id` | 선수 고유 ID |
| `year` | 시즌 (2026) |
| `player_age` | 나이 |
| `ab` / `pa` | 타수 / 타석 수 |
| `home_run` | 홈런 수 |
| `avg_swing_speed` | 평균 스윙 속도 |
| `exit_velocity_avg` | 평균 타구 속도 |
| `launch_angle_avg` | 평균 발사각 |
| `sweet_spot_percent` | 스위트 스팟 비율 |

## 🎯 문제 정의

- **목표**: 입력 특성 3개로 홈런타자 여부 예측 (이진 분류)
- **입력(X)**: `swing`(평균 스윙 속도), `velocity`(평균 타구 속도), `angle`(평균 발사각)
- **정답(y)**: `hitter` = 홈런 20개 이상이면 `1`, 아니면 `0`
  - 홈런타자 90명 / 그 외 228명
  - 정답을 만드는 재료인 `HR` 열은 입력에서 제외해 정답 누수를 방지했습니다.

## 🔧 분석 과정

1. **파일 불러오기** – `stats.csv` 업로드 후 `pandas`로 읽기
2. **중복 확인** – `player_id` 중복 0건
3. **열 선택·이름 단축** – `home_run`, `avg_swing_speed`, `exit_velocity_avg`, `launch_angle_avg` → `HR`, `swing`, `velocity`, `angle`
4. **결측치 처리** – 결측치 없음
5. **정답 만들기** – `HR >= 20` 이면 홈런타자
6. **열 삭제** – `HR` 제거
7. **데이터 분리** – 학습 254개 / 평가 64개 (8:2, `random_state=42`)
8. **스케일링** – `StandardScaler` (학습 데이터로만 `fit`, 평가 데이터는 `transform`)
9. **모델 학습** – Keras `Sequential` 모델
10. **평가 및 시각화** – 정확도 측정, 손실/정확도 곡선, 기준선과 비교

## 🧠 모델 구조

```
Input (3)
 └─ Dense(16, relu)
     └─ Dense(8, relu)
         └─ Dense(1, sigmoid)
```

- Optimizer: `adam`
- Loss: `binary_crossentropy`
- Metrics: `accuracy`
- Epochs: 50 / Batch size: 32 / Seed: 42

## 📈 결과

| 방식 | 평가 데이터 정확도 |
| --- | --- |
| 모두 '홈런타자 아님'으로 찍기 (기준선) | **0.73** |
| 딥러닝 모델 | **0.80** |

딥러닝 모델이 아무것도 학습하지 않고 전부 "아님"으로 찍는 방식보다 약 7%p 높은 정확도를 보였습니다. 다만 평가 데이터가 64개로 적고 클래스 비율이 불균형(약 72% : 28%)하므로, 정확도 외에 정밀도·재현율 등을 함께 보면 더 믿을 만한 평가가 됩니다.

## 🚀 실행 방법

1. [Google Colab](https://colab.research.google.com/)에서 `00.ipynb`를 엽니다.
2. 첫 번째 셀을 실행하고, 파일 선택 창에서 `stats.csv`를 업로드합니다.
3. 나머지 셀을 위에서부터 순서대로 실행합니다.

### 사용 라이브러리

- `pandas`
- `scikit-learn`
- `tensorflow` (Keras)
- `matplotlib`

## 🔍 개선 아이디어

- `sweet_spot_percent`, `player_age` 등 다른 특성 추가
- 정밀도·재현율·F1, 혼동 행렬 등 추가 평가 지표 사용
- 교차 검증으로 평가 결과 안정성 확인
- 로지스틱 회귀 등 단순 모델과 성능 비교
