# venfit-agent

벤핏의 고객사 환경에서 구매요청과 구매 담당자의 업무를 연결하는 Python 서비스 저장소입니다. Spring Boot 백엔드가 인증과 업무 처리를 맡고, AI 서비스는 FastAPI로 요청을 받아 LangGraph로 에이전트를 연결합니다. LangChain 미들웨어에서 모델과 도구 호출을 검사합니다.

직접 질문하려면 [로컬 채팅 테스트](#로컬-채팅-테스트)를 실행하세요. [공통 실행 하네스](src/venfit_agent/harness/runtime.py)를 통해 모의 도구를 호출합니다. [R-01 채팅 API](src/venfit_agent/chat.py)는 로컬에서 모의 인증과 합성 데이터로 검증할 수 있습니다. 제품 서버는 Spring Boot의 [서비스 토큰](src/venfit_agent/service.py)을 확인하며, 지금은 요청자 채팅만 실행합니다. 조회 도구는 구매요청 상태(T-05)와 지난 대화 검색(T-23)을 연결했습니다. [R-02 작업 실행 API](src/venfit_agent/runs.py)는 견적 비교(`QUOTE_COMPARE`)만 실행하고 나머지 작업은 422로 거절합니다. [R-04 견적 항목 추출 API](src/venfit_agent/quotes.py)는 모델 설정이 있을 때만 응답합니다.

[공통 실행 모듈 #8](https://github.com/refactory-lgcns6th/venfit-agent/issues/8)에서 오케스트레이터 2개와 업무 에이전트 5개를 [LangGraph에 등록](src/venfit_agent/orchestration.py)했습니다. 로컬 채팅에서는 역할별 위임과 차단을 확인할 수 있습니다. 업무별 판정과 실제 데이터 연동은 후속 작업입니다.

## 로컬 환경 준비

Git과 Python 3.13을 준비하고 이 저장소 루트에서 실행합니다. CI도 Python 3.13을 사용합니다.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python scripts/check.py
```

Windows PowerShell에서는 첫 두 줄을 다음 명령으로 바꿉니다.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

[개발 의존성](requirements-dev.txt)에 [서버 실행 의존성](requirements.txt)이 포함돼 있습니다. 기본 검사에는 API 키, AWS 계정, Docker, DB, 백엔드가 필요하지 않습니다. [실행 환경 테스트](tests/test_runtime.py)만 확인하려면 `python -m pytest -q tests/test_runtime.py`를 실행합니다.

## 로컬 더미 API와 AI 실험

두 사람이 같은 합성 데이터로 개발하려면 각자 가상환경을 활성화하고 아래 명령을 실행합니다. 화면 빌드에는 Node.js 22.12 이상과 npm이 필요합니다. 기본 모델은 무료 모의 모델입니다. 처음 설치하거나 의존성이 바뀌면 `npm ci`를, 화면을 수정하면 빌드를 다시 실행하세요.

```sh
npm ci --prefix tests/chat_ui
npm run build --prefix tests/chat_ui
docker compose -f compose.phoenix.yaml up -d
python scripts/local.py serve
```

[채팅](http://127.0.0.1:8010)에서 오늘 할 일과 10번 품목 기록을 확인하세요. [더미 API](http://127.0.0.1:18081/docs)와 [Phoenix](http://127.0.0.1:6006)는 각자 로컬에서 실행됩니다. 다른 터미널에서 가상환경을 활성화하고 `python scripts/local.py eval --repeat 2`로 14개 사례를 두 번 검증하세요. Docker 없이도 `python scripts/local.py eval --offline`으로 검사할 수 있습니다.

[8단계 도구 검증과 실험 안내](docs/local-tool-experiments.md)에 데이터 복원, 모델 한도, AI 채점, 사람 검토와 두 PC에서 결과를 맞추는 방법이 있습니다.

## 로컬 채팅 테스트

[목업 기반 채팅](http://127.0.0.1:8010/)에서 **회사 계정으로 로그인**을 누르고 요청자 또는 구매 담당자를 고르세요. 오른쪽 **실험실**에서 모델·도구의 실행 상태와 Phoenix 추적 ID를 확인합니다. **상세 패널**은 업무 기록을 보여줍니다. [두 역할의 실험 절차](docs/local-tool-experiments.md#채팅과-샘플-검수)를 참고하세요.

화면 빌드 후 기존 JSON 응답만으로 모의 채팅을 확인하려면 더미 API와 함께 실행한 채팅을 종료하고 가상환경에서 아래 명령을 실행한 뒤 [에이전트 채팅](http://127.0.0.1:8010/)을 엽니다. 8000번 서버는 따로 켤 필요가 없습니다. 종료는 터미널에서 Ctrl+C를 누릅니다.

```sh
python -m uvicorn tests.local_chat:app --app-dir src --host 127.0.0.1 --port 8010
```

기본값인 **모의 모델**은 키워드에 따라 응답합니다. 예시를 누르면 역할이 자동으로 선택됩니다. 직접 입력할 때는 역할을 선택하고 Enter로 전송합니다. Shift+Enter로 줄을 바꿉니다. 답변 아래에 위임 경로가 표시됩니다. **실행 기록**을 펼치면 각 호출의 에이전트 ID와 결과, 합성 JSON을 확인할 수 있습니다.

| 역할 | 예시 질문 | 모의 모델에서 확인할 결과 |
| --- | --- | --- |
| 요청자 | 볼트 10개 구매 요청 | 요청 접수에 위임하고 희망 입고일을 질문. 등록 0건 |
| 요청자 | 모터 건 상태 알려줘 | 의도 분류 → T-05 조회. 해당하는 구매요청이 여러 건이면 고르는 버튼 표시 |
| 요청자 | 볼트 10개 구매 요청하고 설치도 해줘 | 접수하지 않는 일을 나눠 보여 주고, 남긴 품목만 요청하는 버튼 표시 |
| 구매 담당자 | 오늘 할 일 보여줘 | T-06 한 번 호출. 회신 1건과 승인 목록 조회 실패를 구분 |
| 구매 담당자 | 10번 품목 기록 보여줘 | T-26으로 품목행을 조회하고 기록이 없다고 응답 |
| 구매 담당자 | 10번 품목 업체 추천해줘 | 업체 추천 → 모의 T-10 예약 → 메타데이터 수집 → 업체 추천에서 근거 검토 |
| 구매 담당자 | 10번 품목 업체 근거 수집해줘 | T-10 예약 → 업체별 웹 검색(T-11)과 원문 읽기(T-12) → T-30 저장. 가온정밀은 규격 2개와 공급 형태·소재·적용 분야, 나래기공은 미확인. 더미 API와 함께 실행할 때만 동작 |
| 구매 담당자 | 10번 품목 견적 비교해줘 | 견적 에이전트에 위임 |
| 구매 담당자 | 10번 품목 협상 도와줘 | 협상 에이전트에 위임 |
| 구매 담당자 | 견적 메일 보내줘 | 하네스가 허용되지 않은 호출을 차단. 발송 0건 |

유료 호출에는 더미 API와 [개인 한도 설정](docs/local-tool-experiments.md#실모델과-ai-채점)이 필요합니다. **Anthropic · 유료**를 선택하고 안내를 확인한 뒤 질문을 보내면 서버가 저장소 루트의 `.env`에서 [모델 설정](.env.example)을 읽습니다. `LLM_PROVIDER=anthropic`, `LLM_MODEL_DEFAULT`, `ANTHROPIC_API_KEY`가 필요합니다. 구매 담당자는 해당 대화의 이전 발화와 질문, 모의 도구 결과가, 요청자는 이번 질문과 모의 도구 결과가 Anthropic으로 전송되며 비용이 발생할 수 있습니다. 합성 자료만 입력하세요. 설정 변경 후에는 테스트 서버를 다시 시작하세요.

위임 시 한 질문에 모델을 여러 번 호출할 수 있습니다. 두 모드 모두 업무 데이터는 모의 백엔드에서 가져옵니다. 대화는 계정별 로컬 SQLite에 저장합니다. 새 대화에는 이전 발화가 전달되지 않습니다. T-10은 품목행당 3회입니다. JSON 단독 모드에서는 프로세스 재시작으로, HTTP 모드에서는 명시적인 더미 DB 초기화로 복원합니다. [테스트 서버](tests/local_chat.py)의 `POST /chat`은 기존 단일 질문용이며 [화면](tests/chat_ui/src/app/RealApp.tsx)은 로컬 전용 `/api/sessions`를 사용합니다. 계정 선택은 합성 역할을 바꾸는 기능입니다. 외부에 공개하지 마세요.

### 로컬에서 R-01 응답 확인

테스트 서버를 켜 두고 다른 터미널에서 실행합니다. `local-mock`은 8010번 테스트 앱에서만 쓰는 고정 문자열입니다. R-01 테스트는 항상 모의 모델을 사용합니다. 실제 토큰이나 API 키를 넣지 마세요.

```sh
curl -sS --fail -N http://127.0.0.1:8010/agent/v1/chat \
  -H 'Authorization: Bearer local-mock' \
  -H 'Content-Type: application/json' \
  --data '{"taskRunId":"run-03","conversationId":"conversation-01","turnId":"turn-02","channel":"BUYER","text":"오늘 할 일 보여줘"}'
```

SSE로 `turn.started` → `intent` → `message.delta` → `turn.completed`가 도착합니다. 구매 담당자의 답변은 한 조각으로 보냅니다. `channel`을 `REQUESTER`로 바꾸고 `볼트 10개 구매 요청`을 보내면 의도를 분류한 뒤 요청 접수로 넘어갑니다. 상태 질문에는 `purchaseRequestId`를 `pr-demo`, `draftVersionNo`를 1로 함께 보냅니다. [R-01 테스트](tests/test_chat_api.py)에서 실행 ID 유지, 채널별 조회 제한, 정상·부분 실패·전체 실패를 확인합니다.

## 공통 실행 하네스 확인

```sh
python -m pytest -q tests/test_harness.py tests/test_orchestration.py tests/test_local_chat.py tests/test_chat_api.py
```

[브리핑 테스트](tests/test_harness.py)는 “오늘 할 일 보여줘”라는 입력에 모의 T-06을 한 번 호출합니다. [합성 응답](tests/fixtures/briefing.json)에서 조회에 성공한 회신과 확인하지 못한 승인 목록을 구분하고, 근거 데이터를 답변과 분리해 반환하는지 확인합니다. [호출 제한과 실행 결과](docs/agent-roles-and-boundaries.md#공통-실행-하네스)도 같은 테스트에서 확인합니다.

## 서버 실행

가상환경을 활성화한 저장소 루트에서 실행합니다.

```sh
python -m uvicorn venfit_agent.main:app --app-dir src --timeout-graceful-shutdown 5
```

[API 문서](http://127.0.0.1:8000/docs)에서 다음 경로를 확인할 수 있습니다. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

| 요청 | 확인하는 내용 |
| --- | --- |
| [GET /healthz](http://127.0.0.1:8000/healthz) | 서버가 응답하면 200과 `{"status":"ok"}`를 반환합니다. |
| [GET /readyz](http://127.0.0.1:8000/readyz) | 앱 초기화가 완료되면 200과 `{"status":"ready"}`를 반환합니다. 현재 DB·백엔드·모델 연결은 검사하지 않습니다. |
| `POST /agent/v1/chat` | R-01 요청 및 SSE 규격. 서비스 토큰이 없거나 틀리면 401, `CALLER_*` 설정이나 공개 키가 없어 확인할 수 없으면 503을 반환합니다. 지금은 요청자 채팅만 실행합니다. 구매 담당자 채팅이거나 모델 설정이 없으면 토큰이 맞아도 503입니다. |
| `POST /agent/v1/runs` | R-02 작업 접수. [지원하는 작업](docs/backend-and-chat-contracts.md)만 202로 받아 백그라운드에서 실행합니다. 입력 오류와 지원하지 않는 작업은 422, 이어 갈 수 없는 재개는 409, 도구 API 설정이 없으면 503을 반환합니다. |
| `POST /agent/v1/quotes/extract` | R-04 견적 항목 추출. 메일 본문과 변환한 견적서에서 요청 품목의 값, 원문 문구, 위치를 돌려줍니다. 입력 오류는 422, 모델 설정이 없거나 추출에 실패하면 503을 반환합니다. |

기본 실행은 `.env`를 읽지 않습니다. 로컬 모델 설정이 필요할 때만 [.env.example](.env.example)을 참고해 `.env`를 준비하고 실행 명령 끝에 `--env-file .env`를 붙입니다. 기존 파일은 덮어쓰지 마세요. 예시는 [Haiku 5.5](https://platform.claude.com/docs/en/models/overview)와 [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)를 사용하며 API 키는 비워 둡니다. `LLM_PROVIDER=anthropic`이면 업체 추천은 [가짜 임베딩](docs/backend-and-chat-contracts.md)을 쓰므로 AWS 계정이 필요 없습니다.

서버 기동과 기본 테스트는 외부 모델을 호출하지 않습니다. 로컬에서 [`local_anthropic_model()`](src/venfit_agent/harness/model.py)로 만든 모델을 하네스에 직접 전달해 실행하면 API 비용이 발생할 수 있습니다.

## 견적서 PDF 변환

[변환 코드](src/venfit_agent/tools/pdf.py)는 글자가 들어 있는 PDF와 스캔 PDF를 Markdown으로 바꿉니다. Docling과 EasyOCR은 용량이 커서 [별도 의존성](requirements-pdf.txt)으로 설치합니다. 설치하지 않으면 [변환 테스트](tests/test_pdf_conversion.py)만 건너뜁니다.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-pdf.txt
python -m pytest -q tests/test_pdf_conversion.py
```

첫 줄은 GPU가 없는 환경에서 쓰지 않는 GPU용 파일을 빼기 위한 것입니다. 생략하면 설치 용량이 약 6.3GB로 늘어납니다.

처음 변환할 때 모델 파일을 인터넷에서 받습니다. 인터넷이 막힌 환경에서는 아래 명령으로 미리 받고 `DOCLING_ARTIFACTS_PATH`에 그 폴더를 지정하세요. EasyOCR이 홈 폴더에 파일을 쓰므로 읽기 전용 환경에서는 `HOME`을 `/tmp`처럼 쓸 수 있는 폴더로 지정합니다.

```sh
docling-tools models download layout tableformer easyocr --easyocr-lang ko --easyocr-lang en -o models
```

20MB나 20쪽을 넘거나 A2보다 큰 쪽이 있는 파일은 메모리를 지키기 위해 변환하지 않습니다. A3처럼 큰 쪽이 섞이면 전체 넓이가 A4 20쪽을 넘지 않아야 합니다.

글자가 들어 있는 PDF에는 OCR을 쓰지 않으므로 그림 속 글자는 결과에 나오지 않습니다. 글자가 없는 쪽이나 그림이 절반을 넘게 덮은 쪽이 있으면 스캔 PDF로 보고 OCR로 읽습니다. OCR은 숫자를 잘못 읽거나 빠뜨릴 수 있으므로 결과의 `scanned`가 `True`이면 사람이 원본과 대조해야 합니다. 빈 쪽이 아닌데 글자를 읽지 못한 쪽이 있으면 파일 전체를 실패로 처리합니다. 쪽마다 앞에 `<!-- page 2 -->`처럼 원본 PDF의 쪽 번호를 넣습니다. 다음 쪽으로 이어진 문단은 시작한 쪽에 모두 나옵니다.

### PDF 변환 서버

[변환 서버](src/venfit_agent/converter.py)(R-05)는 에이전트와 따로 띄웁니다. 백엔드가 `POST /convert`에 PDF를 보내면 `markdown`과 `scanned`를 돌려줍니다. 토큰 확인은 에이전트와 같은 `CALLER_*` 환경 변수를 쓰고 `CALLER_TOKEN_AUDIENCE`만 `venfit-pdf-converter`로 지정합니다.

| 응답 | 뜻 |
| --- | --- |
| 401 | 서비스 토큰이 없거나 틀림 |
| 422 | 크기나 쪽수를 넘었거나 읽을 수 없는 PDF. `error.message`에 이유(암호, 손상, 쪽수 초과, 읽지 못한 쪽 번호 등)가 나옴. 다시 보내도 결과가 같음 |
| 503 | 다른 파일을 변환하는 중이거나 토큰을 확인할 수 없거나 변환 중 오류가 남. 나중에 다시 보내면 됨 |

한 번에 한 파일만 변환합니다. 변환 중에 온 요청은 기다리지 않고 바로 503을 받습니다. `/healthz`와 `/readyz`는 변환 중에도 응답합니다.

[Dockerfile.converter](Dockerfile.converter)는 모델까지 넣은 이미지를 만듭니다. 실행 중에 모델을 내려받지 않습니다.

```sh
docker build -f Dockerfile.converter -t venfit-pdf-converter .
```

배포할 이미지는 Jenkins가 [Jenkinsfile.converter](Jenkinsfile.converter)로 만듭니다. 에이전트 이미지의 [Jenkinsfile](Jenkinsfile)과 단계가 같으므로 한쪽을 고치면 다른 쪽도 봅니다.

## 어디서 시작할까

| 하려는 일 | 읽을 문서 |
| --- | --- |
| 코딩 에이전트와 작업을 시작한다 | [AGENTS.md 작업 지침](AGENTS.md) |
| 제품의 에이전트 역할과 호출 경로를 확인한다 | [에이전트 역할과 실행 경계](docs/agent-roles-and-boundaries.md) |
| 개발 하네스의 범위와 다음 작업을 확인한다 | [구축 계획](docs/plans/000-development-harness.md) |
| 백엔드와 주고받는 채팅·실행 요청과 조회 도구를 확인한다 | [백엔드·채팅 연동 규격](docs/backend-and-chat-contracts.md) |
| 첫 기능을 구현한다 | [구매 담당자 오케스트레이터 계획](docs/plans/001-buyer-orchestrator.md) |

단독으로 클론한 경우 코딩 도구의 시작 지침에 `AGENTS.md`를 지정하거나 작업 시작 시 이 파일을 먼저 읽도록 요청합니다.

제품 코드는 이 저장소에서 관리합니다. [백엔드](https://github.com/refactory-lgcns6th/venfit-backend)가 업무 API와 승인 게이트를 담당합니다. [가상 ERP](https://github.com/refactory-lgcns6th/venfit-mock-erp)는 연동 시험에, [배포 저장소](https://github.com/refactory-lgcns6th/venfit-deploy)는 배포 설정에 사용합니다.
