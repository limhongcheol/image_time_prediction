# 이미지 시간 분석 파이프라인 (Image Temporal Analysis Pipeline)


이미지의 시간 정보를 자동으로 예측하고 분석하는 통합 파이프라인입니다. 비전-언어 모델(Qwen v3.5)의 hidden state를 활용하여 시간 예측을 학습하고, 이미지로부터 시간 정보(월, 일, 시, 분)를 추출합니다.


## 파이프라인 개요


이 프로젝트는 완전 자동화된 6단계 파이프라인으로 구성됩니다:


### 1 **make_dataset** - 데이터셋 생성
- 이미지 폴더에서 이미지 수집
- Gemini 2.5 Flash를 사용하여 이미지 설명 생성 (ShareGPT4V 형식)
- EXIF 메타데이터에서 이미지 촬영 시간 추출
- GPS 정보(위도/경도) 추출
- **출력**: `dataset.csv`


**생성되는 컬럼:**
```
File Name, Description, DateTime, Full Path, Status, latitude, longitude, Is_Temporal
```


### 2 **embedding** - 이미지 임베딩 추출
- Qwen 3.5 9B 비전 모델 사용
- 9/19/24 레이어에서 hidden state 추출
- 4096차원 float16 텐서로 저장
- **입력**: `dataset.csv` + 이미지 폴더
- **출력**: `{image_name}.jpg.pt` 파일 (각각 `hidden_states9/19/24` 포함)


### 3 **train** - 시간 예측 모델 학습
- 이미지 임베딩 + 시간 정보 로드
- 3개 레이어에 대해 독립적으로 시간 예측 probe 학습
- 앙상블 가중치 적용
- **입력**: `.pt` 임베딩 + `dataset.csv`
- **출력**: `best_layer_{9/19/24}.pth` 모델 가중치 + 분석 CSV


### 4 **inference** - 새로운 데이터에 대한 추론
- 학습된 가중치를 사용하여 새 이미지의 시간 정보 예측
- 각도를 시간으로 변환 (2026 기준)
- **입력**: 새 CSV + `.pt` 임베딩 + 학습된 모델
- **출력**: `inference_results.csv` (예측 시간 + 오차)


### 5 **train_eda** - 학습 결과 시각화
- 레이어별 MAE, RMSE 분석
- 시간대별 오차 분포 시각화
- 산점도 / 히트맵 생성
- **입력**: `individual_layer_{9}.csv`


### 6 **inference_eda** - 추론 결과 시각화
- 예측값과 실제값 비교
- 오차 통계 분석 및 시각화
- **입력**: `inference_results.csv`


---


## 빠른 시작 (Quick Start)


### 시스템 요구 사항


- **OS**: Windows / Linux / macOS
- **Python**: 3.8+
- **CUDA**: 11.8+ (GPU 권장)
- **conda 환경**: `share2`


### 환경 설정


#### 1. conda 환경에 패키지 설치


```bash
conda activate share2
pip install -r requirements.txt
```


#### 2. GCP 서비스 계정 설정 (make_dataset 단계에 필요)


`gcp-key.json` 파일을 `forgithub/` 폴더에 배치하세요.
- Google Cloud 프로젝트 ID와 일치해야 합니다
- Vertex AI / Gemini API 권한이 필요합니다
- **GCP 프로젝트 생성, Vertex AI 활성화, 서비스 계정 키 생성에 대한 자세한 안내**는 다음을 참조하세요:
  - [GCP 서비스 계정 생성 가이드 (Google 공식 문서)](https://docs.cloud.google.com/iam/docs/service-accounts-create?hl=en)


---


## 사용법 (Usage)


### 기본 실행


```bash
cd data_refines_time/forgithub
conda activate share2
python pipeline.py
```


### 단계별 실행 제어


`pipeline.py`의 `STEPS` 딕셔너리를 수정하여 원하는 단계만 실행할 수 있습니다:


```python
STEPS = {
    "make_dataset":  True,      # 이미지 → CSV + 설명
    "embedding":     True,      # 이미지 → .pt 임베딩
    "train":         True,      # 모델 학습
    "inference":     False,     # 추론 (선택)
    "train_eda":     False,     # 학습 결과 시각화 (선택)
    "inference_eda": False,     # 추론 결과 시각화 (선택)
}
```


### 경로 커스터마이징


`pipeline.py`의 "Common Paths" 섹션을 수정하세요:


```python
# 1. Common Paths
IMAGE_DIR       = r"C:\Users\...\images"        # ★ 원본 이미지 폴더
DATASET_CSV     = os.path.join(BASE_DIR, "dataset.csv")
PT_DIR          = r"D:\...\embedding_results"   # ★ .pt 저장 위치
MODEL_SAVE_DIR  = os.path.join(BASE_DIR, "saved_models")
RESULT_DIR      = os.path.join(BASE_DIR, "analysis_result")
GCP_KEY_PATH    = os.path.join(BASE_DIR, "gcp-key.json")


# 2. GCP Configuration
PROJECT_ID      = "your-project-id"
```


---


## 디렉터리 구조


```
forgithub/
├── pipeline.py                      # ← 메인 파이프라인 (이것만 실행하세요!)
├── make_dataset.py                  # 데이터셋 생성
├── make_dataset_embedding.py        # 이미지 임베딩 추출
├── train_code.py                    # 모델 학습
├── inference_code.py                # 추론
├── train_eda.py                     # 학습 결과 시각화
├── inference_eda.py                 # 추론 결과 시각화
├── requirements.txt                 # 패키지 의존성
├── gcp-key.json                     # GCP 서비스 계정 키
├── dataset.csv                      # 생성됨 (1단계)
├── saved_models/                    # 생성됨 (3단계)
│   ├── best_layer_9.pth
│   ├── best_layer_19.pth
│   └── best_layer_24.pth
└── analysis_result/                 # 생성됨 (3, 5, 6단계)
    ├── individual_layer_9.csv
    ├── individual_layer_19.csv
    ├── individual_layer_24.csv
    └── inference_results.csv
```


---


## 핵심 설정 값


### 이미지 처리


| 설정 | 기본값 | 설명 |
|---------------|---------|-------------|
| `DESC_MAX_SIDE` | 1024 px | 설명 생성 전 이미지 최대 변 길이 |
| `EMBED_IMAGE_SIDE` | 448 px | 임베딩 추출 전 이미지 최대 변 길이 |
| `EMPTY_CACHE_EVERY` | 50 | N개 이미지마다 CUDA 캐시 정리 |


### 모델 & 학습


| 설정 | 기본값 | 설명 |
|---------------|---------|-------------|
| `LAYERS` | [9, 19, 24] | 추출할 Qwen hidden state 레이어 |
| `WEIGHTS` | {9: 0.34, 19: 0.33, 24: 0.33} | 앙상블 가중치 |
| `EPOCHS` | 10 | 학습 에폭 수 |
| `BATCH_SIZE` | 8 | 배치 크기 |
| `LR` | 1e-4 | 학습률 |
| `YEAR` | 2026 | 시간 변환 기준 연도 |


### Gemini API


| 설정 | 기본값 | 설명 |
|---------------|---------|-------------|
| `GEMINI_MODEL` | "gemini-2.5-flash" | 설명 생성 모델 |
| `DESC_TEMP` | 0.2 | 생성 temperature (낮을수록 일관성 높음) |
| `DESC_MAX_TOKENS` | 2048 | 생성할 최대 토큰 수 |


---


## 출력 형식


### dataset.csv 예시
```
File Name,Description,DateTime,Full Path,Status,latitude,longitude,Is_Temporal
IMG001.jpg,"A photo of...",2025-06-15 14:30:00,C:\images\IMG001.jpg,1,37.5665,-122.4194,True
IMG002.jpg,"A photo of...",2025-06-15 15:45:00,C:\images\IMG002.jpg,1,37.5665,-122.4194,True
```


### inference_results.csv 예시
```
File Name,Actual DateTime,Predicted DateTime,Error,Error_Format
IMG001.jpg,2025-06-15 14:30:00,2025-06-15 14:28:15,105,0:01:45
IMG002.jpg,2025-06-15 15:45:00,2025-06-15 15:44:50,10,0:00:10
```


---


## 문제 해결 (Troubleshooting)


### CUDA Out of Memory
```python
EMPTY_CACHE_EVERY = 10  # 캐시를 더 자주 정리
BATCH_SIZE = 4          # 배치 크기 축소
```


### GCP 인증 & Vertex AI 오류


```bash
# GCP 설정 확인
gcloud auth application-default login
# 또는 gcp-key.json 경로 확인
```
- API 활성화 또는 IAM 권한 문제로 인증 오류가 발생하면, **[GCP 서비스 계정 가이드 (Google 공식 문서)](https://docs.cloud.google.com/iam/docs/service-accounts-create?hl=en)**의 "Troubleshooting & Permission Recommendations" 섹션을 참조하여 권한을 다시 확인하세요.


---


## 라이선스 (License)


### 코드 라이선스


**이 프로젝트 코드는 [Apache License 2.0]에 따라 라이선스가 부여됩니다.**


### 중요: 두 가지 사용 시나리오


#### 시나리오 1: 사전 학습된 Temporal Probe 모델을 사용하지 않는 경우 (Apache 2.0 License)


다음을 사용하여 **시간 예측 모델을 처음부터 직접 학습**하는 경우:
- 직접 준비한 이미지
- Qwen 3.5 9B 임베딩
- 직접 작성한 학습 코드


이 경우 **Apache License 2.0**에 따라 제한 없이 코드를 사용하고 배포할 수 있습니다.


**방법:**
- `make_dataset: True` → `embedding: True` → `train: True`로만 파이프라인 실행
- 사전 학습된 모델 파일은 사용하지 않음
- 파이프라인을 사용해 직접 모델 학습


#### 시나리오 2: 사전 학습된 Temporal Probe 모델을 사용하는 경우 (CC-BY-NC-4.0 제한)


**사전 학습된 temporal probe 모델**(ShareGPT4V 데이터셋으로 학습됨)을 사용하는 경우:


**라이선스 제한: CC-BY-NC-4.0** (비상업적 용도만 허용)
- 상업적 사용 **불가**
- 비상업적 연구/교육 목적 사용 허용
- 저작권 표시 필수


**사전 학습 모델 다운로드:**


사전 학습된 temporal probe 모델은 다음에서 제공됩니다:
```
https://drive.google.com/file/d/1ujluIUUaw_n3hsLLzCBuVEJZ9ATCIKRc/view?usp=sharing
```


`.pth` 파일을 추출하여 `saved_models/` 폴더에 배치하세요:
```
forgithub/saved_models/
├── best_layer_9.pth       ← 다운로드 후 여기에 배치
├── best_layer_19.pth      ← 다운로드 후 여기에 배치
└── best_layer_24.pth      ← 다운로드 후 여기에 배치
```


그런 다음 아래와 같이 파이프라인을 사용하세요:
```python
STEPS = {
    "make_dataset":  False,
    "embedding":     True,   # 임베딩만 추출
    "train":         False,  # 학습 건너뛰기
    "inference":     True,   # 사전 학습 모델로 추론
    ...
}
```


### 의존성 라이선스


| 구성 요소 | 라이선스 | 설명 |
|-----------|---------|-------------|
| **Qwen 3.5 9B** | [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) | 이미지 임베딩 추출용 비전-언어 모델 |
| **ShareGPT4V Dataset** | [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 이미지 설명 생성 참조 데이터셋 (사전 학습 모델 사용 시에만 해당) |


### 저작권 표시


사전 학습 모델 또는 ShareGPT4V 데이터셋을 사용하는 경우:
```
This project references the data format and caption generation methodology of ShareGPT4V (Lin-Chen et al., 2023).
ShareGPT4V Dataset: https://huggingface.co/datasets/Lin-Chen/ShareGPT4V
```


---


## 연락처 (Contact)


이 프로젝트에 관한 질문이나 문제는 [good117454@gmail.com](mailto:good117454@gmail.com)로 연락 주세요.
