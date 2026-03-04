# iPod Classic ithmb Converter

iPod Classic에 저장된 사진들을 복원하는 Python GUI 툴입니다.
`.ithmb` 포맷 변환 + Real-ESRGAN AI 업스케일링까지 지원합니다.

---

## 만든 이유

오래된 iPod Classic을 정리하다가 안에 사진이 엄청나게 들어있다는 걸 발견했습니다.

문제는 iPod이 사진을 일반 JPEG로 저장하지 않고, `Photo Database`라는 바이너리 파일과 `.ithmb`라는 독자적인 포맷으로 저장한다는 것입니다. 이 포맷은 픽셀 데이터가 **Little-endian RGB565** 방식으로 인코딩되어 있어서, 그냥 열어볼 수가 없습니다.

기존에 공개된 변환 툴들은 대부분 오래되었거나 GUI가 없고, 화질 개선 기능도 없었습니다. 그래서 직접 만들었습니다.

---

## 기능

- `Photo Database` 바이너리 파싱 → 이미지 메타데이터 추출
- `.ithmb` 파일에서 RGB565 픽셀 디코딩 → JPEG / PNG 변환
- 4가지 해상도 지원:
  - **F1024** — 320×240 (스크린용)
  - **F1019** — 720×480 (TV 출력용)
  - **F1015** — 130×88 (썸네일)
  - **F1036** — 50×41 (미니 썸네일)
- 미리보기 그리드 (최대 100장)
- **Real-ESRGAN x4 AI 업스케일링** — 320×240 → 1280×960
  - Intel Arc GPU DirectML 가속 지원
  - 단순 확대가 아닌 AI 디테일 복원

---

## 스크린샷

> GUI 실행 시 변환 탭과 AI 업스케일 탭이 표시됩니다.

---

## 설치

### 필수 패키지

```bash
pip install pillow onnxruntime-directml numpy
```

> Intel Arc / AMD GPU 없는 경우 `onnxruntime-directml` 대신 `onnxruntime` 사용

### AI 업스케일 모델 (선택사항)

Real-ESRGAN x4plus ONNX 모델을 `models/` 폴더에 넣어야 합니다.

**방법 1 — 이미 .pth 파일이 있는 경우 (PyTorch로 변환):**

```bash
pip install torch torchvision spandrel onnxscript onnx
```

```python
import torch, spandrel, os

os.environ["PYTHONUTF8"] = "1"

pth_path = "models/RealESRGAN_x4plus.pth"
onnx_path = "models/RealESRGAN_x4plus.onnx"

model = spandrel.ModelLoader().load_from_file(pth_path).model.eval()
dummy = torch.randn(1, 3, 64, 64)

torch.onnx.export(
    model, dummy, onnx_path,
    input_names=["input"], output_names=["output"],
    dynamic_axes={"input": {2: "H", 3: "W"}, "output": {2: "H", 3: "W"}},
    opset_version=17,
    dynamo=False,
)
print("ONNX 변환 완료:", onnx_path)
```

**방법 2 — 직접 다운로드:**

[Real-ESRGAN GitHub Releases](https://github.com/xinntao/Real-ESRGAN/releases) 에서
`RealESRGAN_x4plus.pth` 다운로드 후 위 스크립트로 ONNX 변환

---

## 사용 방법

```bash
python ithmb_converter.py
```

### 변환 탭

1. **Photos 폴더** 선택 — `Photo Database`와 `Thumbs` 폴더가 있는 곳
2. **출력 폴더** 선택
3. **해상도** 선택 (보통 F1024 320×240 권장)
4. **미리보기 로드** 로 사진 확인
5. **변환 시작**

### AI 업스케일 탭

1. **입력 폴더** 선택 — 변환된 JPEG가 있는 폴더
2. **출력 폴더** 자동 설정됨 (`폴더명_x4`)
3. **업스케일 시작**

> 장당 약 10~15초 소요 (Intel Arc GPU 기준)

---

## iPod Photo Database 포맷 구조

```
Photo Database (바이너리)
├── mhfd  — 파일 헤더
├── mhsd  — 데이터셋
│   └── mhli  — 이미지 목록
│       └── mhii  — 이미지 아이템
│           └── mhni  — 이미지 위치 정보
│               ├── corr_id     (+16) : F-number (1015/1019/1024/1036)
│               ├── byte_offset (+20) : ithmb 파일 내 바이트 오프셋
│               ├── image_size  (+24) : 픽셀 데이터 크기
│               └── height      (+32) : 이미지 높이
└── ...

Thumbs/F{corr_id}_{n}.ithmb
  → Raw Little-endian RGB565 픽셀 데이터 (헤더 없음)
  → width = image_size / (2 × height)
```

F1019(720×480)는 용량이 커서 `_1`, `_2`, `_3` 3개 파일로 분할 저장됩니다.

---

## 요구사항

- Python 3.10+
- Windows (DirectML 가속은 Windows 전용, macOS/Linux는 CPU로 동작)

---

## 라이선스

MIT
