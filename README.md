# 드럼 채보 웹앱

드럼 스템(예: Moises로 분리한 드럼 트랙)을 올리면 브라우저 안에서 자동으로 드럼 악보를 만들어 주는 웹앱입니다. 음원은 서버로 보내지 않습니다.

## 기능
- 드럼 전용 모델 [ADTOF](https://github.com/MZehren/ADTOF) (Frame_RNN, adtofAll)를 브라우저에서 실행 (CNN은 TensorFlow.js, BiGRU는 순수 JS)
- madmom과 같은 방식의 로그 필터 스펙트로그램 (2048/441, 옥타브당 12밴드, 84밴드)
- 템포 추정, 동적 계획법 비트 추적, 마디 나누기 (4/4 기본, 2/4·3/4 감지)
- 16분, 셋잇단, 16분 셋잇단, 32분 중 맞는 격자로 양자화
- 고스트 노트, 오픈/하프오픈 하이햇, 탐 높이, 라이드/크래시 구분
- VexFlow로 PAS 스타일 드럼 악보 표시, 한 줄에 4마디
- 음원 동시 재생, 커서, 속도 조절, 구간 반복
- 마디별 격자 편집기, 박자표·리허설 마크 수정, 되돌리기
- A4 PDF, JSON 내보내기, JSON 불러오기
- 확인이 필요한 곳을 마디 번호와 시간으로 표시

## 실행
정적 파일이라 아무 웹 서버로 열면 됩니다.

```
python3 -m http.server 8000
# http://localhost:8000 접속
```

라이브러리는 jsDelivr CDN에서 불러옵니다: TensorFlow.js 4.22.0, VexFlow 4.2.5, jsPDF 4.2.1, svg2pdf.js 2.9.0.

`index.html`을 파일로 바로 열면(file://) 모델 파일을 읽지 못하니 꼭 웹 서버로 여세요. GitHub Pages로도 열 수 있습니다. PDF/JSON 저장은 Claude 아티팩트에서는 `downloads` 기능을, 일반 웹 페이지에서는 브라우저 다운로드를 씁니다.

## 파일
- `index.html` 화면과 스타일
- `app.js` 화면 동작, 재생, 편집, 내보내기
- `score.js` VexFlow 악보 그리기
- `engine.js` 스펙트로그램, ADTOF 추론, 피크 검출, 비트 추적, 양자화
- `model/` ADTOF 가중치(base64), 필터뱅크, 밴드 중심 주파수
- `tools/export_adtof_weights.py` ADTOF 체크포인트에서 가중치와 필터뱅크를 뽑는 스크립트

## 정확도 확인
"If I could be a constellation" 드럼 스템으로 Python ADTOF와 비교했을 때 모델 출력 차이는 최대 약 0.005, 비트 위치는 madmom과 중앙값 0ms 차이였습니다.

## 한계
- 크로스 스틱, 림샷, 페달 하이햇, 라이드 벨, 차이나, 스플래시는 따로 구분하지 않습니다.
- 하이탐/미드탐은 음높이 군집으로 나누므로 음이 가까우면 섞일 수 있습니다.
- 박자 변화(브레이크, 키메)가 있는 구간은 마디 위치가 틀릴 수 있어 편집기에서 고쳐야 할 수 있습니다.

## 라이선스
ADTOF 모델 가중치는 [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/) (Mickaël Zehren 외)입니다. 이 저장소 전체도 같은 라이선스(비영리, 동일조건 변경허락)로 배포합니다.
