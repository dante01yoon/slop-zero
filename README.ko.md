# slop-zero

[English](README.md) | 한국어

글에서 AI가 쓴 것처럼 들리는 표현을 찾아 줍니다. 표현마다 위치와 이유, 고치는 방법을 함께 보여 줍니다. 한국어, 영어, 중국어, 스페인어를 지원하고, 검사는 인터넷 연결 없이 내 컴퓨터에서 돌아갑니다.

![예시 문단에서 표현 16개를 표시하고, 그중 3개의 이유와 수정 제안을 보여 주는 화면](assets/analyze-example.png)

## 써 보기

Apple Silicon Mac에서는 아래 두 줄이면 됩니다.

```bash
curl -L https://github.com/dante01yoon/slop-zero/releases/latest/download/slop-zero-aarch64-apple-darwin.tar.gz | tar xz
./slop-zero analyze "급변하는 디지털 시대에 인공지능은 핵심적인 역할을 하고 있습니다."
```

이 문장에서는 두 군데가 걸립니다. 그중 하나는 이렇게 나옵니다.

```json
{
  "start": 19,
  "end": 30,
  "text": "핵심적인 역할을 하고",
  "kind": "phrase",
  "severity": "high",
  "reason": "AI cliché phrase: 핵심적인 역할을 합니다",
  "suggestion": "say what it actually does"
}
```

이유와 제안은 아직 영어로만 나옵니다. Intel Mac, Linux, Windows용 파일은 [릴리스 페이지](https://github.com/dante01yoon/slop-zero/releases/latest)에 있습니다. Rust가 있다면 소스에서 설치해도 됩니다.

```bash
cargo install --locked --git https://github.com/dante01yoon/slop-zero slop-zero
```

파일은 `slop-zero analyze "$(cat draft.md)"`로 검사합니다.

## 코딩 에이전트에서 쓰기

`slop-zero`를 `PATH`에 두고 Claude Code에 MCP 서버로 등록합니다.

```bash
claude mcp add slop-zero -- slop-zero mcp
```

그다음 "이 초안을 slop-zero로 검사해 줘"라고 요청하면 됩니다. 오프라인에서는 `evaluate_ai_slop`과 `ui_highlights`를 쓸 수 있습니다.

영어 글쓰기용 스킬만 필요하면 바이너리 없이 설치할 수 있습니다.

```bash
npx skills add dante01yoon/slop-zero
```

## 점수보다 이유를 보세요

오프라인 검사기는 정해진 표현 목록과 글을 대조합니다. 점수는 단어 수에 비해 걸린 표현이 얼마나 많은지를 나타내므로, 짧은 문장은 표현 하나만 걸려도 100이 나올 수 있습니다. 반대로 AI가 쓴 글도 목록에 있는 표현이 없으면 0이 나옵니다.

이 점수로는 누가 썼는지 알 수 없습니다. 과제나 채용에서 AI 사용을 판정하는 근거로 쓰지 마세요.

한국어 표현 목록은 [`worker/core/locales.json`](worker/core/locales.json)에 있습니다. 멀쩡한 문장이 걸리면 그 문장을 [이슈](https://github.com/dante01yoon/slop-zero/issues)로 알려 주세요.

## 다시 쓰기와 모델 기반 탐지

글을 다시 쓰는 기능과 모델 기반 탐지기는 별도 서버(worker)에서 돌아가며, 문서에 적힌 구성에는 NVIDIA GPU가 필요합니다. 설정 방법과 측정 결과는 [영어 README](README.md#add-rewriting-and-model-based-detectors)에 있습니다.

- 2026-12-21 측정에서 AI가 쓴 영어 샘플 3개는 다시 쓴 뒤에도 전체 탐지기를 통과하지 못했습니다.
- **모델 기반 탐지기는 사람이 쓴 글도 자주 걸러 냅니다.** 특히 영어 기본 구성은 아직 공개하지 않은 자체 시험에서 사람 글을 대부분 불합격으로 처리했습니다. 불합격이 나와도 AI가 썼다는 뜻은 아닙니다.
- 한국어에서는 사람이 쓴 글 60편 중 13%를 잘못 걸러 냈습니다(2026-12-21 측정). 오프라인 검사기의 오탐률은 아직 재지 않았습니다.
- GCP와 AWS GPU 배포는 처음부터 끝까지 시험해 보지 않았습니다.

## 라이선스

[MIT](LICENSE)
