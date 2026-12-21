# EdgeArmor

[![Platform: Chrome & Edge](https://img.shields.io/badge/Platform-Chrome%20%7C%20Edge-blue.svg)](#quick-start)
[![Status: Prototype](https://img.shields.io/badge/Status-Prototype-yellow.svg)](#implementation-status)

> 사용자가 선택한 이미지에서 얼굴을 검출하고, 얼굴별 딥페이크 점수를 분석하는 브라우저 확장 프로그램 프로토타입

EdgeArmor는 이미지 선택 → 얼굴 검출 → 얼굴 영역 crop → 딥페이크 분류 → 결과 표시의 2단계 탐지 파이프라인을 제공한다. 기본 모드에서는 ONNX Runtime Web으로 브라우저 내부에서 추론하며, 분석 이미지를 외부 서버로 전송하지 않는다. 선택적으로 로컬 Python 추론 서버를 사용할 수 있다.

## Highlights

- 확장 프로그램 팝업에서 이미지 파일 선택 및 수동 분석
- YOLOv8 기반 얼굴 검출과 얼굴별 딥페이크 분류
- 얼굴 bounding box, 얼굴별 점수, 이미지 단위 판정 표시
- WebGPU 우선 실행 및 WASM 재시도 경로
- Chrome/Edge의 개발자 모드로 로드하는 Manifest V3 확장 구조

웹페이지 이미지 자동 탐지와 이미지 방어 노이즈 주입은 향후 계획이다.

## Stack

| 구분 | 기술 |
| :--- | :--- |
| 확장 프로그램 | HTML, CSS, JavaScript ES Modules, Manifest V3 |
| 브라우저 추론 | ONNX Runtime Web, WebGPU / WASM |
| 얼굴 검출 | YOLOv8 Face Detector, Ultralytics ONNX export |
| 브라우저 분류 모델 | `artifacts/onnx/model_*.onnx` 중 선택 |
| 선택적 Python 경로 | PyTorch, ForensicsAdapter |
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

## Project Structure

```text
EdgeArmor/
├── README.md
├── package.json / package-lock.json
├── docs/
│   ├── browser_extension.md          # 설치 및 실행 안내
│   └── onnx_runtime_web_contract.md  # 추론 입출력 계약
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
- [ ] Chrome/Edge 및 하드웨어별 실행 검증 정리
- [ ] 웹페이지 이미지 자동 탐지
- [ ] 이미지 방어 노이즈 주입
- [ ] 모델 경량화 효과 및 탐지 성능 평가
- [ ] 배포용 패키징 및 Web Store 배포

## Limitations

- 현재는 로컬 개발자 모드로 로드하는 프로토타입이다.
- 모델과 실행 환경에 따라 WebGPU/WASM 세션 생성 실패나 메모리 부족이 발생할 수 있다. 실행 경로에 재시도 코드가 있어도 모든 환경의 성공을 보장하지 않는다.
- 얼굴을 검출하지 못한 이미지는 분석 결과를 낼 수 없으며, 딥페이크 점수에는 오탐과 미탐이 있을 수 있다.

## AI HACK CAMP 2026

**Team: 다찾을건대**

## Model Sources and License

- 얼굴 검출 가중치: [arnabdhar/YOLOv8-Face-Detection](https://huggingface.co/arnabdhar/YOLOv8-Face-Detection)의 `model.pt`를 Ultralytics로 ONNX 변환한다.
- 기본 분류 모델: 저장소에 포함된 `artifacts/onnx/model_q4.onnx`를 사용한다. 해당 분류 모델의 원본 배포처와 라이선스는 현재 저장소 문서에 명시되어 있지 않아 추가 확인이 필요하다.
- 프로젝트 전체 라이선스는 아직 지정하지 않았다. 외부 코드와 모델은 각각의 라이선스 및 이용 조건을 따른다.
