# 🧠 LG Aimers Season 8 LLM Compression Hackathon

<p align="center">
  <img src="./aimers.png" alt="Aimers Overview" width="800"/>
</p>

LG Aimers **LLM Compression 해커톤**에서
**EXAONE-4.0-1.2B** 모델을 경량화하기 위해 진행한 실험 레포지토리입니다.

기본 베이스라인 코드를 바탕으로 **GPTQ 기반 양자화 실험**을 수행했으며,
단순한 모델 크기 축소보다 **기본 모델 대비 성능 저하를 최소화하면서 토큰당 추론 시간을 줄이는 것**을 목표로 했습니다.

본 저장소는 단순히 양자화 스크립트만 정리한 것이 아니라,
**베이스라인 설정 → 캘리브레이션 데이터 구성 → GPTQ 양자화 → 모델 저장 → 제출 파일 생성**까지
하나의 흐름으로 재현할 수 있도록 정리한 레포지토리입니다.

---

## 📌 대회 목표

이 대회는 기본 모델인 **EXAONE-4.0-1.2B**를 대상으로,
성능은 최대한 유지하면서 **토큰당 추론 시간(time/token)** 을 줄여 최종 점수를 높이는 것을 목표로 했습니다.

즉, 단순히 더 작은 모델을 만드는 것이 아니라,

* 기본 모델 대비 **성능 저하를 최소화**하고
* **추론 효율을 개선**하며
* 실제 제출 환경에서도 **안정적으로 실행 가능한 모델**을 만드는 것

이 핵심이었습니다.

또한 공개 테스트셋과 정답이 제공되지 않았기 때문에,
제출 전에는 프록시 실험을 통해 설정별 상대 비교를 수행해야 했습니다.

---

## 🧩 베이스라인 개요

현재 레포지토리에 포함된 베이스라인은 `llmcompressor`를 사용한
**GPTQ 기반 Post-Training Quantization (PTQ)** 방식입니다.

전체 흐름은 다음과 같습니다.

1. EXAONE 기본 모델과 토크나이저 로드
2. `MANTA-1M` 데이터셋에서 캘리브레이션 샘플 로드
3. `apply_chat_template`를 사용한 입력 텍스트 전처리
4. `GPTQModifier`를 이용한 one-shot GPTQ 양자화
5. 압축 모델 저장
6. 제출용 zip 파일 생성

---

## ⚙️ 베이스라인 설정

베이스라인에서 사용한 주요 설정은 다음과 같습니다.

* **Base model**: `./base_model`
* **Output directory**: `./model`
* **Calibration dataset**: `LGAI-EXAONE/MANTA-1M`
* **Split**: `train`
* **Calibration samples**: `256`
* **Max sequence length**: `512`
* **Quantization scheme**: `W4A16`
* **Target modules**: `Linear`
* **Ignored modules**: `embed_tokens`, `lm_head`

---

## 🗂️ 레포지토리 구조

```bash
.
├── base_model/              # 기본 EXAONE-4.0-1.2B 모델
├── model/                   # 양자화 후 저장된 모델
├── baseline_submit.zip      # 제출용 압축 파일
├── quantize.py              # 베이스라인 양자화 스크립트
└── README.md
```

---

## 📦 환경 설정

예시 실행 환경은 아래와 같습니다.

```bash
pip install torch transformers datasets llmcompressor
```

환경에 따라 추가 패키지 설치나 버전 조정이 필요할 수 있습니다.

---

## 🚀 베이스라인 실행

기본 양자화는 아래 명령으로 실행합니다.

```bash
python quantize.py
```

실행 시 다음 과정이 순서대로 수행됩니다.

* 기본 모델 로드
* 캘리브레이션 데이터 로드 및 전처리
* GPTQ 양자화 수행
* 압축 모델 저장
* 제출용 zip 파일 생성

---

## 🧪 베이스라인 코드

현재 레포지토리에 포함된 기본 베이스라인 코드는 아래와 같습니다.

```python
import os
import torch
import shutil
from pathlib import Path

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

# Setting
MODEL_ID = "./base_model"
OUT_DIR  = "./model"

DATASET_ID = "LGAI-EXAONE/MANTA-1M"
DATASET_SPLIT = "train"

NUM_CALIBRATION_SAMPLES = 256
MAX_SEQUENCE_LENGTH = 512

# Quantization
SCHEME = "W4A16"
TARGETS = ["Linear"]
IGNORE  = ["embed_tokens", "lm_head"]

# Model Loads
print("[INFO] 모델 로드 중...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)

print("[INFO] 모델/토크나이저 로드 완료")

# Dataset Loads & Preprocess
print("[INFO] 캘리브레이션 데이터 로드 중...")

ds = load_dataset(
    DATASET_ID,
    split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]",
)

def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["conversations"],
            add_generation_prompt=True,
            tokenize=False)
    }

ds = ds.map(preprocess)

print("[INFO] 데이터 전처리 완료")

# GPTQ Quantization
print(f"[INFO] GPTQ 시작 (scheme={SCHEME}, samples={NUM_CALIBRATION_SAMPLES}, max_len={MAX_SEQUENCE_LENGTH})...")

recipe = [
    GPTQModifier(
        scheme=SCHEME,
        targets=TARGETS,
        ignore=IGNORE,
    )
]

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

print("[INFO] GPTQ 완료")

# Model Save
os.makedirs(OUT_DIR, exist_ok=True)

model.save_pretrained(OUT_DIR, save_compressed=True)
tokenizer.save_pretrained(OUT_DIR)

print(f"[INFO] 모델 저장 완료: {OUT_DIR}")

# Submission
zip_name = "baseline_submit"
print(f"[INFO] {zip_name}.zip 생성 중...")

shutil.make_archive(
    base_name=zip_name,
    format="zip",
    root_dir=".",
    base_dir=OUT_DIR,
)

print(f"[INFO] 생성 완료: {zip_name}.zip")
```

---

## 🧠 실험 방향

이 베이스라인 이후에는 다음과 같은 방향으로 실험을 확장할 수 있습니다.

### 1) calibration sample 수 조정

캘리브레이션 샘플 수를 변경해 양자화 시 수집되는 activation 통계의 안정성과
최종 성능 저하 사이의 관계를 비교할 수 있습니다.

예를 들어 다음과 같은 설정 비교가 가능합니다.

* `256`
* `512`
* `1024`

### 2) max sequence length 조정

캘리브레이션 시 사용하는 최대 시퀀스 길이를 바꿔
긴 문맥 반영 정도와 양자화 품질 차이를 비교할 수 있습니다.

예를 들어 다음과 같은 실험이 가능합니다.

* `256`
* `512`
* `1024`

### 3) target layer / ignore module 조정

모든 `Linear` 레이어를 동일하게 양자화하는 대신,
민감한 모듈을 추가로 제외하거나 특정 모듈만 대상으로 설정해
성능-속도 trade-off를 비교할 수 있습니다.

예를 들어 다음과 같은 방향을 고려할 수 있습니다.

* `embed_tokens`, `lm_head`만 제외
* 일부 attention / MLP 관련 레이어 추가 제외
* 더 보수적인 ignore 전략과 공격적인 양자화 전략 비교

### 4) 양자화 설정 비교

기본 베이스라인은 `W4A16` 설정을 사용하지만,
실험에서는 다양한 양자화 강도를 비교해볼 수 있습니다.

핵심은 단순히 더 낮은 비트 수를 쓰는 것이 아니라,
**속도 개선 대비 성능 저하가 얼마나 작은지**를 함께 보는 것입니다.

### 5) 제출용 모델 생성

양자화가 완료되면 출력 디렉토리를 기반으로 제출용 zip 파일을 생성합니다.

베이스라인 코드에서는 아래와 같이 제출 파일을 만듭니다.

```python
zip_name = "baseline_submit"

shutil.make_archive(
    base_name=zip_name,
    format="zip",
    root_dir=".",
    base_dir=OUT_DIR,
)
```

생성된 `baseline_submit.zip` 파일을 제출에 사용할 수 있습니다.

---

## 📈 평가 관점에서 중요했던 점

이 대회에서는 단순히 모델 파일 크기만 줄이는 것이 아니라,
**기본 모델 대비 성능 유지**와 **토큰당 추론 시간 단축**을 함께 고려해야 했습니다.

따라서 실험은 다음과 같은 관점에서 비교하는 것이 중요했습니다.

* 성능이 얼마나 유지되는가
* time/token이 얼마나 개선되는가
* 전체 제출 파이프라인이 제한 시간 안에 안정적으로 끝나는가

즉, 좋은 설정은 단순 압축률이 높은 설정이 아니라,
**실제 제출 점수 관점에서 가장 유리한 균형점**을 만드는 설정이었습니다.

---

