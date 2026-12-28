# fits0771

Fights in Tight Spaces를 AI가 플레이하게 하는 비공식 모드입니다. 게임 파일은 들어 있지 않습니다.

## 설치와 업데이트

준비물: Steam판 게임, BepInEx 6 (IL2CPP), Python 3.10 이상 (`numpy`, `torch`, `gymnasium`). `numba`는 업데이트 파일이 설치합니다.

1. `FITS_update.bat`을 바탕 화면의 `FITS` 폴더에 둡니다.
2. 게임을 끄고 이 파일을 엽니다. 새 버전이 있으면 내려받아 설치합니다.

새 버전이 나와도 같은 파일을 다시 열기만 하면 됩니다.

## 게임 안에서

- **F8**: AI 켜기/끄기 (첫 전투가 시작되면 화면 오른쪽에 버튼이 나옵니다)
- **F9**: 기록 보기/숨기기

## 폴더

- `latest.json`: 최신 버전의 주소와 확인값. `FITS_update.bat`이 이 파일을 읽습니다.
- `test.json`, `FITS_update_test.bat`: 아직 게임에서 확인하지 않은 시험 버전
- `packages/`: 배포한 버전
- `source/`: 모드(C#)와 AI(Python) 소스
