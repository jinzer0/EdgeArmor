# Browser Extension

EdgeArmor는 Manifest V3 기반 브라우저 확장 프로그램이다. 기본 `browser` 모드에서는 선택한 이미지를 브라우저 내부의 얼굴 검출 ONNX 모델과 분류 ONNX 모델로 분석한다. 이미지 보호는 별도의 로컬 FaceShield 서버와 연결하며, [방어 설치 안내](image_defense.md)를 따른다. 웹페이지 이미지 자동 수집은 아직 구현하지 않았다.

## 기본 실행 경로

저장소에 포함된 `artifacts/onnx/model_q4.onnx`를 분류 모델로 사용한다. 이 경로에는 `ckpt_best.pth`, `dataset/weight/ViT-L-14.pt`, ForensicsAdapter export가 필요하지 않다. 얼굴 검출 모델은 별도로 생성해야 한다.

### 1. 저장소와 의존성 준비

Git, Python 3, Node.js/npm, Chrome 또는 Edge가 필요하다. 아래는 macOS/Linux 셸 기준이다.

```bash
git clone https://github.com/jinzer0/EdgeArmor.git
cd EdgeArmor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision pillow ultralytics huggingface-hub onnx onnxslim onnxruntime
npm ci
```

Python 패키지는 얼굴 검출 모델 export에 필요하다. 프로젝트는 Python 의존성 버전을 고정한 환경 파일을 제공하지 않으므로, 실제 실행에 성공한 버전 조합은 별도로 기록해야 한다.

Windows PowerShell에서는 가상환경 생성과 활성화를 아래처럼 실행하고, 이후 동일한 `python -m pip ...` 및 `npm ci` 명령을 사용한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. 얼굴 검출 ONNX 생성

저장소 루트에서 실행한다.

```bash
python scripts/export_detector_onnx.py --out_dir artifacts/onnx
```

이 스크립트는 Hugging Face의 [arnabdhar/YOLOv8-Face-Detection](https://huggingface.co/arnabdhar/YOLOv8-Face-Detection)에서 `model.pt`를 내려받아 Ultralytics로 변환한다. 생성 파일은 `artifacts/onnx/face_detector.onnx`다. 최초 다운로드에는 인터넷 연결이 필요하다.

### 3. 분류 모델 선택 및 실행 자산 준비

기본 안내에서는 저장소에 포함된 `model_q4.onnx`를 명시적으로 선택한다.

```bash
EDGEARMOR_CLASSIFIER_ONNX=model_q4.onnx python scripts/prepare_chrome_extension.py
```

Windows PowerShell에서는 다음 명령을 사용한다.

```powershell
$env:EDGEARMOR_CLASSIFIER_ONNX = "model_q4.onnx"
python scripts/prepare_chrome_extension.py
Remove-Item Env:EDGEARMOR_CLASSIFIER_ONNX
```

명령 실행 전에는 아래 입력 파일이 필요하다.

| 입력 | 준비 방법 |
| :--- | :--- |
| `artifacts/onnx/face_detector.onnx` | 앞 단계에서 export |
| `artifacts/onnx/model_q4.onnx` | 저장소에 포함 |
| `node_modules/onnxruntime-web/dist/` | `npm ci`로 설치 |

준비 스크립트는 아래 파일을 복사 또는 하드 링크하고, 공통 설정 JSON을 생성한다.

```text
extension/
├── models/
│   ├── face_detector.onnx
│   ├── model.onnx                   # 선택한 classifier의 실행용 이름
│   └── inference_contract.json
└── vendor/
    ├── ort.all.min.mjs
    └── ort-wasm-*                   # 스크립트가 요구하는 .mjs / .wasm 파일
```

`extension/models/`와 `extension/vendor/`는 Git에서 제외되어 있으므로, 저장소를 복제한 뒤 이 준비 과정이 필요하다.

### 4. 확장 로드 및 이미지 분석

1. Chrome에서는 `chrome://extensions`, Edge에서는 `edge://extensions`를 연다.
2. **개발자 모드**를 켠다.
3. **압축해제된 확장 프로그램을 로드합니다**를 누르고 복제한 저장소 안의 `extension/` 폴더를 선택한다.
4. EdgeArmor 아이콘을 눌러 팝업을 연다.
5. 얼굴이 포함된 JPEG, PNG 또는 WEBP 이미지를 선택하고 **분석 실행**을 누른다.
6. 얼굴 bounding box, 얼굴별 딥페이크 점수, 이미지 단위 판정이 표시되는지 확인한다. 얼굴 미검출과 오류는 별도 메시지로 표시된다.

이 절차는 현재 코드의 실행 경로를 설명한다. Chrome/Edge 및 하드웨어별 실제 실행 결과와 탐지 성능은 별도 검증이 필요하다.

## 분류 모델 자동 선택 규칙

`EDGEARMOR_CLASSIFIER_ONNX`를 지정하면 `artifacts/onnx/` 아래의 해당 파일을 사용한다. 환경 변수를 지정하지 않으면 다음 순서로 선택한다.

1. `model_*.onnx`가 있으면 `model_q4f16.onnx`, `model_q4.onnx`, `model_int8.onnx`, `model_quantized.onnx`, `model_uint8.onnx`, `model_fp16.onnx`, `model_bnb4.onnx` 순서로 존재하는 파일을 찾는다. 이 목록에 해당하는 파일이 없으면 `model_*.onnx` 중 파일 크기가 가장 작은 것을 선택한다.
2. `model_*.onnx`가 없으면 `forensics_adapter.webgpu.fp16.onnx`, `forensics_adapter_fp16.onnx` 순서로 찾는다.

현재 저장소 구성에서는 환경 변수를 생략해도 `model_q4.onnx`가 우선 선택된다. 선택된 모델은 항상 `extension/models/model.onnx`라는 이름으로 배치된다. 파일 선택 순서는 실행 호환성이나 정확도를 보장하지 않는다.

## 선택 경로: ForensicsAdapter ONNX export

기존 ForensicsAdapter 가중치로 분류 모델을 만들 때만 사용한다. 다음 파일은 저장소에 포함되지 않는다.

- `ckpt_best.pth`: ForensicsAdapter 분류 가중치
- `dataset/weight/ViT-L-14.pt`: 백본 가중치

해당 가중치와 ForensicsAdapter용 Python 의존성을 먼저 준비해야 한다. `ForensicsAdapter/install.sh`에는 기존 의존성 목록이 있지만, 오래된 CUDA 전용 PyTorch 설치 명령이 포함되어 있으므로 현재 OS와 Python 환경에 맞춰 확인해야 한다. 기본 실행 경로의 패키지 설치만으로 이 경로의 준비가 끝나는 것은 아니다. ONNX export에는 `onnxconverter-common`도 필요하다.

```bash
python -m pip install onnxconverter-common
python scripts/export_forensics_adapter_onnx.py --weights_path ckpt_best.pth --config_path ForensicsAdapter/config/test.yaml --out_dir artifacts/onnx
```

기본 출력은 `forensics_adapter_fp16.onnx`와 브라우저용 `forensics_adapter.webgpu.fp16.onnx`다. 브라우저용 모델을 사용하려면 자동 선택 대신 명시적으로 지정한다.

```bash
EDGEARMOR_CLASSIFIER_ONNX=forensics_adapter.webgpu.fp16.onnx python scripts/prepare_chrome_extension.py
```

기존 문서에는 약 593MB인 브라우저용 ForensicsAdapter 모델이 Chrome 146/macOS 26 조합에서 WebGPU 세션 생성 중 크래시를 일으킬 수 있다는 제약이 기록되어 있다. 이 기록을 기본 `model_q4.onnx`의 검증 결과로 해석해서는 안 된다.

## 선택 경로: 로컬 Python 서버

이 경로도 별도 ForensicsAdapter 가중치와 의존성을 요구한다. `extension/popup.js`의 `CONFIG.runtimeMode`를 `"local_server"`로 바꾼 뒤 서버를 실행한다.

```bash
python scripts/run_extension_inference_server.py --weights_path ckpt_best.pth
```

확장 관리 화면에서 확장을 새로고침하고 팝업을 다시 연다. 이 모드에서는 선택한 이미지가 `http://127.0.0.1:8765/analyze`의 로컬 서버로 전송된다. 기본 `browser` 모드에서는 분석 이미지를 서버로 보내지 않는다. Manifest의 localhost 및 127.0.0.1 권한은 이 선택 경로를 위한 것이다.

## 오류 확인

| 증상 | 확인할 항목 |
| :--- | :--- |
| `Missing ONNX models` | `artifacts/onnx/face_detector.onnx` 생성 여부 |
| `Forced classifier ONNX not found` | 환경 변수에 지정한 파일이 `artifacts/onnx/` 아래에 있는지 |
| `onnxruntime-web dist directory not found` / `Missing ORT runtime file` | `npm ci` 완료 여부와 런타임 파일 존재 여부 |
| 모델 또는 런타임 파일 로드 실패 | 준비 스크립트 재실행 후 확장 새로고침 |
| Classifier 세션 생성 실패 또는 브라우저 종료 | 선택 모델과 WebGPU/WASM 호환성, 메모리 사용량, 팝업 개발자 도구 오류 |
| 얼굴 미검출 | 얼굴이 충분히 크고 선명한 이미지로 재확인 |

## 모델 출처

얼굴 검출 모델 출처는 위 Hugging Face 링크에 명시했다. 기본 분류에 사용하는 `model_*.onnx`의 원본 모델명, 배포처 및 라이선스는 현재 저장소 문서에서 확인되지 않는다. 파일명만으로 원본 모델을 추정하지 않으며, 외부 재배포 전 해당 정보를 확인해야 한다.
