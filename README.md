# EdgeArmor

[![Platform: Chrome & Edge](https://img.shields.io/badge/Platform-Chrome%20%7C%20Edge-blue.svg)](#quick-start)
[![Status: Prototype](https://img.shields.io/badge/Status-Prototype-yellow.svg)](#implementation-status)

> 이미지의 딥페이크 여부를 분석하고, 사진 보호 이미지를 생성하는 브라우저 확장 프로그램 프로토타입

EdgeArmor는 이미지 선택 → 얼굴 검출 → 얼굴 영역 crop → 딥페이크 분류 → 결과 표시의 2단계 탐지 파이프라인을 제공한다. 기본 모드에서는 ONNX Runtime Web으로 브라우저 내부에서 추론하며, 분석 이미지를 외부 서버로 전송하지 않는다. 선택적으로 로컬 Python 추론 서버를 사용할 수 있다.

`defenceDeepfake`의 FaceShield 방어 코드를 이 저장소에 통합했다. 확장 화면에서 **보호 이미지 생성**을 누르면 별도로 실행한 로컬 Python 서버가 사진을 처리하고, 결과를 PNG로 저장할 수 있다. 방어 기능에는 별도 모델 가중치와 실행 환경이 필요하다.

## Highlights

- 확장 프로그램 팝업에서 이미지 파일 선택 및 수동 분석
- YOLOv8 기반 얼굴 검출과 얼굴별 딥페이크 분류
- 얼굴 bounding box, 얼굴별 점수, 이미지 단위 판정 표시
- WebGPU 우선 실행 및 WASM 재시도 경로
- Chrome/Edge의 개발자 모드로 로드하는 Manifest V3 확장 구조
- 로컬 FaceShield 서버를 통한 보호 이미지 생성·미리보기·PNG 저장

웹페이지 이미지 자동 탐지는 향후 계획이다. 탐지는 브라우저 내부에서, 보호 처리는 로컬 방어 서버에서 수행한다.

## Stack

| 구분 | 기술 |
| :--- | :--- |
| 확장 프로그램 | HTML, CSS, JavaScript ES Modules, Manifest V3 |
| 브라우저 추론 | ONNX Runtime Web, WebGPU / WASM |
| 얼굴 검출 | YOLOv8 Face Detector, Ultralytics ONNX export |
| 브라우저 분류 모델 | `artifacts/onnx/model_*.onnx` 중 선택 |
| 선택적 Python 경로 | PyTorch, ForensicsAdapter |
| 이미지 방어 | FaceShield, PyTorch, MTCNN/ArcFace, Stable Diffusion/IP-Adapter, FastAPI |
| 실행 자산 준비 | npm, Python 스크립트 |

## Quick Start

아래는 macOS/Linux 셸 기준이며, 저장소 루트에서 실행한다. Git, Python 3, Node.js/npm, Chrome 또는 Edge가 필요하다. 모델 다운로드와 의존성 설치 시에는 인터넷 연결이 필요하다.

```bash
git clone https://github.com/jinzer0/EdgeArmor.git
cd EdgeArmor

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision pillow ultralytics huggingface-hub onnx onnxslim onnxruntime
npm ci

# 저장소에 포함되지 않은 얼굴 검출 ONNX 모델 생성
python scripts/export_detector_onnx.py --out_dir artifacts/onnx

# 저장소에 포함된 분류 모델을 명시적으로 선택하고 확장 실행 자산 준비
EDGEARMOR_CLASSIFIER_ONNX=model_q4.onnx python scripts/prepare_chrome_extension.py
```

1. Chrome의 `chrome://extensions` 또는 Edge의 `edge://extensions`에서 **개발자 모드**를 켠다.
2. **압축해제된 확장 프로그램을 로드합니다**를 선택하고, 복제한 저장소의 `extension/` 폴더를 연다.
3. EdgeArmor 팝업에서 이미지를 선택하고 **분석 실행**을 누른다.

기본 안내는 저장소에 포함된 `artifacts/onnx/model_q4.onnx`를 사용하므로 `ckpt_best.pth`나 ForensicsAdapter classifier export가 필요하지 않다. 다른 모델 선택, Windows 명령, 오류 해결 및 선택적 Python 경로는 [실행 문서](docs/browser_extension.md)를 참고한다.

사진 보호까지 사용하려면 [이미지 방어 설치 안내](docs/image_defense.md)에 따라 별도 환경·모델을 준비하고 `python scripts/run_defense_server.py`를 실행한다. 확장을 새로고침한 뒤 이미지를 선택하고 **보호 이미지 생성**을 누른다. 긴 작업은 확장의 **새 탭에서 열기** 링크를 이용한다.

## Project Structure

```text
EdgeArmor/
├── README.md
├── package.json / package-lock.json
├── docs/
│   ├── browser_extension.md          # 설치 및 실행 안내
│   └── onnx_runtime_web_contract.md  # 추론 입출력 계약
├── defense/                         # 방어 API, 모델 로더, FaceShield 원본 모듈
│   ├── api.py / engine.py
│   ├── requirements-api.txt / requirements-models.txt
│   └── faceshield/
├── extension/
│   ├── manifest.json
│   ├── popup.html / popup.css / popup.js
│   ├── image_utils.js / onnx_face_detector.js
│   ├── models/                      # 준비 스크립트가 생성, Git 제외
│   │   ├── face_detector.onnx
│   │   ├── model.onnx
│   │   └── inference_contract.json
│   └── vendor/                      # 준비 스크립트가 복사하는 ORT 런타임, Git 제외
├── artifacts/onnx/
│   ├── model_q4.onnx                # 저장소 포함 분류 모델
│   ├── model_bnb4.onnx / model_quantized.onnx / model_uint8.onnx
│   └── face_detector.onnx           # 별도 export, Git 제외
├── scripts/                         # 모델 export, 자산 준비, 검증 및 실행
├── src/detection/                    # Python 얼굴 검출
├── src/pipeline/                     # Python 추론 및 공통 설정
├── ForensicsAdapter/                # 선택적 Python 분류 모델 코드
└── tests/                           # Python 파이프라인 및 입출력 계약 테스트
```

`extension/models/`와 `extension/vendor/`는 준비 스크립트 실행 후 생성된다. 선택적 ForensicsAdapter 경로에 필요한 `ckpt_best.pth`와 `dataset/weight/ViT-L-14.pt`는 저장소에 포함되지 않는다.

## Implementation Status

아래 체크는 코드 구현 여부를 나타낸다. 브라우저별 실행 검증 완료나 탐지 정확도를 의미하지 않는다.

- [x] 팝업에서 이미지 선택 및 분석 요청
- [x] 얼굴 검출 → crop → 딥페이크 분류 연결
- [x] 브라우저 내부 ONNX 추론 경로
- [x] 얼굴별 점수와 이미지 단위 결과 표시
- [x] 선택적 로컬 Python 서버 연동 경로
- [x] FaceShield 이미지 방어 코드 및 로컬 API 통합
- [x] 확장 화면의 보호 이미지 요청·미리보기·PNG 저장
- [ ] Chrome/Edge 및 하드웨어별 실행 검증 정리
- [ ] 웹페이지 이미지 자동 탐지
- [ ] 실제 방어 가중치의 로딩 및 CUDA 실행 검증
- [ ] 이미지 재압축·다양한 생성 모델에 대한 방어 효과 평가
- [ ] 모델 경량화 효과 및 탐지 성능 평가
- [ ] 배포용 패키징 및 Web Store 배포

## Limitations

- 현재는 로컬 개발자 모드로 로드하는 프로토타입이다.
- 모델과 실행 환경에 따라 WebGPU/WASM 세션 생성 실패나 메모리 부족이 발생할 수 있다. 실행 경로에 재시도 코드가 있어도 모든 환경의 성공을 보장하지 않는다.
- 얼굴을 검출하지 못한 이미지는 분석 결과를 낼 수 없으며, 딥페이크 점수에는 오탐과 미탐이 있을 수 있다.
- 방어 모델은 별도로 준비해야 한다. API 및 클라이언트 자동 검증과 실제 가중치 기반 보호 효과 검증은 구분한다. 현재 전체 모델 로딩·CUDA 추론·방어 효과 평가는 완료하지 않았다.
- 보호 요청은 선택한 이미지를 로컬 방어 서버로 전송하며, 출력은 긴 변 최대 512픽셀로 축소될 수 있다. 모든 딥페이크 생성을 막는다고 보장하지 않는다.

## Model Sources and License

- 방어 코드: [implement-k/defenceDeepfake](https://github.com/implement-k/defenceDeepfake)에서 가져왔으며, [출처와 변경 사항](defense/faceshield/UPSTREAM.md)을 보존한다. 방어 모델 출처와 준비 절차는 [방어 설치 안내](docs/image_defense.md)를 참고한다.
- 얼굴 검출 가중치: [arnabdhar/YOLOv8-Face-Detection](https://huggingface.co/arnabdhar/YOLOv8-Face-Detection)의 `model.pt`를 Ultralytics로 ONNX 변환한다.
- 기본 분류 모델: 저장소에 포함된 `artifacts/onnx/model_q4.onnx`를 사용한다. 해당 분류 모델의 원본 배포처와 라이선스는 현재 저장소 문서에 명시되어 있지 않아 추가 확인이 필요하다.
- 프로젝트 전체 라이선스는 아직 지정하지 않았다. 외부 코드와 모델은 각각의 라이선스 및 이용 조건을 따른다.
