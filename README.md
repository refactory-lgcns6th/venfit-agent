# venfit-agent

벤핏의 고객사 환경에서 구매 요청과 구매 담당자의 업무를 연결하는 Python 서비스 저장소입니다. Spring Boot 백엔드가 인증과 업무 처리를 맡고, AI 서비스는 FastAPI로 요청을 받아 LangGraph로 에이전트를 연결합니다. LangChain 미들웨어에서 모델과 도구 호출을 검사합니다.

현재 **FastAPI 서버**의 상태를 확인하고 **LangChain·LangGraph** 실행을 고정 응답으로 테스트할 수 있습니다. 구매 담당자 채팅과 백엔드 연동, 실제 모델 호출은 아직 구현 전입니다.

첫 개발 과제는 [공통 실행 모듈 #8](https://github.com/refactory-lgcns6th/venfit-agent/issues/8)입니다. 오케스트레이터 2개와 업무 에이전트 5개가 같은 방식으로 실행되도록 만들고, 구매 담당자의 “오늘 할 일 보여줘” 요청에 모의 브리핑을 반환하는 흐름부터 검증합니다.

## 로컬 환경 준비

Git과 Python 3.12 이상을 준비하고 이 저장소 루트에서 실행합니다. CI 기준은 Python 3.12입니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python scripts/check.py
```

Windows PowerShell에서는 첫 두 줄을 다음 명령으로 바꿉니다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

[개발 의존성](requirements-dev.txt)에 [서버 실행 의존성](requirements.txt)이 포함돼 있습니다. 기본 검사에는 API 키, AWS 계정, Docker, DB, 백엔드가 필요하지 않습니다. [실행 환경 테스트](tests/test_runtime.py)만 확인하려면 `python -m pytest -q tests/test_runtime.py`를 실행합니다.

## 서버 실행

가상환경을 활성화한 저장소 루트에서 실행합니다.

```sh
python -m uvicorn venfit_agent.main:app --app-dir src --timeout-graceful-shutdown 30
```

[API 문서](http://127.0.0.1:8000/docs)에서 다음 두 경로를 확인할 수 있습니다. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

| 요청 | 확인하는 내용 |
| --- | --- |
| [GET /healthz](http://127.0.0.1:8000/healthz) | 서버가 응답하면 200과 `{"status":"ok"}`를 반환합니다. |
| [GET /readyz](http://127.0.0.1:8000/readyz) | 앱 초기화가 완료되면 200과 `{"status":"ready"}`를 반환합니다. 현재 DB·백엔드·모델 연결은 검사하지 않습니다. |

기본 실행은 `.env`를 읽지 않습니다. 로컬 모델 설정이 필요할 때만 [.env.example](.env.example)을 참고해 `.env`를 준비하고 실행 명령 끝에 `--env-file .env`를 붙입니다. 기존 파일은 덮어쓰지 마세요. 예시는 [Haiku 5.5](https://platform.claude.com/docs/en/models/overview)와 [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)를 사용하며 API 키는 비워 둡니다. 설정을 불러와도 모델을 호출하지 않습니다.

## 어디서 시작할까

| 하려는 일 | 읽을 문서 |
| --- | --- |
| 코딩 에이전트와 작업을 시작한다 | [AGENT.md 작업 지침](AGENT.md) |
| 제품의 에이전트 역할과 호출 경로를 확인한다 | [에이전트 역할과 실행 경계](docs/agent-roles-and-boundaries.md) |
| 개발 하네스의 범위와 다음 작업을 확인한다 | [구축 계획](docs/plans/000-development-harness.md) |
| 백엔드와 주고받는 채팅·실행 요청과 조회 도구를 확인한다 | [백엔드·채팅 연동 규격](docs/backend-and-chat-contracts.md) |
| 첫 기능을 구현한다 | [구매 담당자 오케스트레이터 계획](docs/plans/001-buyer-orchestrator.md) |

단독으로 클론한 경우 코딩 도구의 시작 지침에 `AGENT.md`를 지정하거나 작업 시작 시 이 파일을 먼저 읽도록 요청합니다.

제품 코드는 이 저장소에서 관리합니다. [백엔드](https://github.com/refactory-lgcns6th/venfit-backend)가 업무 API와 승인 게이트를 담당합니다. [가상 ERP](https://github.com/refactory-lgcns6th/venfit-mock-erp)는 연동 시험에, [배포 저장소](https://github.com/refactory-lgcns6th/venfit-deploy)는 배포 설정에 사용합니다.
