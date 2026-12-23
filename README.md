# venfit-agent

벤핏의 고객사 환경에서 구매 요청과 구매 담당자의 업무를 연결하는 Python 서비스 저장소입니다. Spring Boot 백엔드가 인증과 업무 처리를 맡고, AI 서비스는 FastAPI로 요청을 받아 LangGraph로 에이전트를 연결합니다. LangChain 미들웨어에서 모델과 도구 호출을 검사합니다.

현재 실행할 수 있는 것은 **개발 하네스**입니다. 문서 링크, Git에 포함할 수 없는 파일, Python 코드 품질과 외부 라이브러리 사용 경계를 검사합니다. 에이전트 서버와 실제 모델 호출은 후속 작업입니다.

첫 개발 과제는 [공통 실행 모듈 #8](https://github.com/refactory-lgcns6th/venfit-agent/issues/8)입니다. 오케스트레이터 2개와 업무 에이전트 5개가 같은 방식으로 실행되도록 만들고, 구매 담당자의 “오늘 할 일 보여줘” 요청에 모의 브리핑을 반환하는 흐름부터 검증합니다.

## 로컬에서 검사하기

Git과 Python 3.12 이상을 준비하고 이 저장소 루트에서 실행합니다. CI 기준은 Python 3.12입니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/check.py
```

Windows PowerShell에서는 첫 두 줄을 다음 명령으로 바꿉니다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

설치 후 기본 검사에는 API 키, AWS 계정, Docker 또는 실행 중인 백엔드가 필요하지 않습니다. 실패한 검사를 따로 실행하려면 [개발 검사와 평가 기준](docs/development-checks-and-evaluation.md)을 참고합니다.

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
