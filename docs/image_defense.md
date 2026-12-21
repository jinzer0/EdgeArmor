# 이미지 방어 기능

EdgeArmor는 브라우저 내부 딥페이크 **탐지**와 Python 서버를 이용한 이미지 **보호 처리**를 함께 제공한다. 방어 모듈은 `implement-k/defenceDeepfake`의 FaceShield 코드를 이 저장소의 `defense/faceshield/`로 옮겨 연결했다. 소스 출처와 변경 사항은 [UPSTREAM.md](../defense/faceshield/UPSTREAM.md)에 기록했다.

## 처리 흐름

```text
확장 프로그램에서 이미지 선택
  ├─ 분석 실행 → 브라우저 ONNX 추론 → 딥페이크 점수
  └─ 보호 이미지 생성 → 로컬 Python API → FaceShield → PNG 미리보기·저장
```

방어 버튼을 누르면 이미지가 `http://127.0.0.1:8766/generate-defense`로 전송된다. 기본 탐지는 외부 전송 없이 브라우저 안에서 실행된다. 방어 서버는 기본적으로 이 컴퓨터의 loopback 주소에만 바인딩하며, 클라우드 전송 기능은 추가하지 않았다.

## 1. 방어 환경 설치

모델 의존성은 탐지용 환경과 분리한 **Python 3.10 환경**을 권장한다. 실제 모델 실행은 NVIDIA CUDA 환경을 우선 대상으로 하며, CPU 대체 경로는 매우 느릴 수 있다. MPS를 이용한 모델 가속 경로는 제공하지 않는다.

```bash
# 저장소 루트에서 실행 (macOS/Linux 셸)
python3.10 -m venv .venv-defense
source .venv-defense/bin/activate
python -m pip install --upgrade pip
python -m pip install -r defense/requirements-models.txt
```

Windows에서는 `py -3.10 -m venv .venv-defense`, `.\.venv-defense\Scripts\Activate.ps1`로 환경을 만들고 활성화한 뒤 동일한 pip 명령을 실행한다. CUDA용 PyTorch가 필요한 경우 해당 환경에 맞는 PyTorch 설치 방식을 사용한다.

모델 없이 API 입출력만 개발하려면 `defense/requirements-api.txt`만 설치할 수 있다. 이 경우 `/health`는 조회되지만 실제 보호 요청은 가중치와 모델 의존성을 준비하기 전까지 `503`을 반환한다.

## 2. 모델 준비

대형 가중치는 Git에 넣지 않고 아래 폴더에 배치한다.

```text
artifacts/defense/
├── stable-diffusion-v1-5/
│   ├── model_index.json
│   ├── tokenizer/                 # tokenizer 설정 및 vocabulary
│   ├── text_encoder/              # config 및 가중치
│   ├── vae/                       # config 및 가중치
│   └── unet/                      # config 및 가중치
├── IP-Adapter/models/image_encoder/  # config 및 가중치
├── arcface50_checkpoint.tar
├── arcface100_checkpoint.tar
└── ip-adapter_sd15.bin
```

공개 Stable Diffusion/IP-Adapter 파일은 다음 명령으로 준비할 수 있다. **여러 GB의 디스크 공간과 다운로드**가 필요하며 자동으로 실행되지 않는다.

```bash
python scripts/prepare_defense_models.py --download
```

- Stable Diffusion: [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
- IP-Adapter: [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter)
- ArcFace 50/100: 원본 저장소 README가 안내하는 [모델 폴더](https://drive.google.com/drive/folders/1lmKkNUsoebszm3W5xhnw1ybKVwozMYwO)에서 별도로 준비한다. 기존 이름의 `ArcFace50 Checkpoint.tar` 또는 `ArcFace 50 Checkpoint.tar`는 `arcface50_checkpoint.tar`로, `ArcFace 100 Checkpoint.tar`는 `arcface100_checkpoint.tar`로 배치한다. 공유 권한이 필요할 수 있다.
- MTCNN PNet 가중치는 최초 보호 실행 시 원본 코드의 공식 배포 링크에서 Torch 캐시에 다운로드된다.

ArcFace 체크포인트는 Python 객체를 포함하는 기존 형식이므로 **신뢰할 수 있는 원본 가중치만 사용한다**. 모듈명 변환은 이전 파일의 호환성을 위한 것이며 안전한 역직렬화를 보장하는 기능이 아니다. 각 모델의 이용 조건을 따른다.

경로를 확인한다.

```bash
python scripts/prepare_defense_models.py
```

다른 디스크를 사용할 때는 `EDGEARMOR_DEFENSE_MODELS`에 모델 폴더 절대경로를 지정한다. 경로 확인은 파일 존재 여부만 검사하며 모델 내용과 방어 성능을 검증하지 않는다.

## 3. 서버와 확장 프로그램 실행

```bash
python scripts/run_defense_server.py
# http://127.0.0.1:8766/health
```

선택적으로 서버 실행 전에 `EDGEARMOR_DEFENSE_API_KEY`를 설정할 수 있다. 설정했다면 확장 화면의 **서버 API 키 설정**에 같은 키를 입력한다. 기본 공유 키는 없으며 키는 확장 저장소에 저장하지 않는다. 서버는 한 번에 이미지 하나만 처리한다.

확장 준비 및 로드는 [브라우저 실행 안내](browser_extension.md)를 따른다. 탐지 모델을 준비하지 않아도 방어 UI의 서버 요청은 독립적으로 실행할 수 있다. 긴 작업은 확장의 **새 탭에서 열기** 링크로 연다. 팝업은 다른 곳을 클릭하면 닫힐 수 있다.

1. 이미지를 선택한다.
2. **보호 이미지 생성**을 누른다. 서버 연결/모델 누락 오류는 화면에 표시된다.
3. 결과 미리보기를 확인하고 **보호 이미지 저장 (PNG)**를 누른다.

키는 현재 화면 메모리에만 유지한다. 이미지 변경·초기화 시 이전 미리보기와 다운로드 링크는 제거된다. 요청 취소나 화면 닫힘 이후에도 서버의 계산은 완료될 때까지 계속될 수 있으며, 다음 요청에 `409`가 나오면 기다린 뒤 재시도한다.

## API 계약

`POST /generate-defense`, `Content-Type: application/json`, 선택 헤더 `X-API-Key`:

```json
{"image_base64": "이미지 파일 바이트의 Base64 (data: 접두어 제외)"}
```

성공 응답:

```json
{
  "status": "success",
  "media_type": "image/png",
  "image_base64": "보호된 PNG 파일 바이트의 Base64",
  "width": 512,
  "height": 512,
  "server_elapsed_ms": 1234.56
}
```

`400`: 손상된 JSON/Base64/이미지, `403`: API 키 오류, `409`: 처리 중, `413`: 크기 제한 초과, `503`: 모델/의존성 미준비, `500`: 모델 실행 실패다. `/health`는 `assets_present`, `models_loaded`, `missing_assets`, `busy`를 구분해 반환한다.

## 제약과 검증 범위

- JPEG/PNG/WEBP 파일 10MB, 2천만 픽셀까지 받는다. 모델 입력은 긴 변 최대 512픽셀로 축소하고 필요한 여백을 추가한다. 결과에서 여백을 제거하므로 비율은 유지되지만 원본 해상도보다 작을 수 있다.
- 원본 알고리즘은 입력 전체에 얼굴 모델 기반 손실을 적용한다. 다중 얼굴별 보호나 얼굴 없는 이미지의 품질은 보장하지 않는다. 얼굴이 선명한 단일 인물 사진을 대상으로 별도 평가가 필요하다.
- 원본 손실식은 MTCNN/ArcFace 기반이며 UNet/IP-Adapter 보조 경로도 포함한다. 모든 딥페이크 생성기를 막는다고 보장할 수 없다.
- PNG 반환은 추가 JPEG 손실 압축을 피하기 위한 것이다. SNS 업로드, 크기 변경 및 재압축 후 방어 효과는 별도 평가해야 한다.
- 자동 검증은 API 이미지 왕복, 오류/인증/동시 요청, 브라우저 클라이언트 및 CPU 수치 경계를 대상으로 한다. 실제 전체 가중치의 로딩, CUDA 추론 및 방어 효과 평가는 아직 완료하지 않았다.

```bash
python -m pip install pytest httpx
python -m pytest -q tests/test_defense_api.py tests/test_defense_math.py tests/test_defense_execution.py
node --test tests/defense_client.test.mjs tests/defense_panel.test.mjs
```
