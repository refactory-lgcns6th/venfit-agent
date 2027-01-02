# 개발 검사와 구매 AI 평가 기준

[가상환경을 준비](../README.md)한 다음 저장소 루트에서 `python scripts/check.py`를 실행한다. 첫 실패에서 멈추므로 원인을 수정한 다음 전체 검사를 다시 실행한다.

## 실패한 검사만 실행하기

| 명령 | 확인할 내용 |
| --- | --- |
| `python -m pip check` | 설치한 패키지 간 의존성 충돌과 누락 여부 |
| `python -m ruff check .` | 문법, 잘못된 참조, 사용하지 않는 import, import 순서 |
| `python -m ruff format --check .` | 코드 서식. 변경한 파일만 `python -m ruff format 파일경로`로 정리한다. |
| `python -m pytest -q tests/test_repository.py` | 작업 지침 파일명, Markdown의 상대 파일 링크, Git에 포함한 비공개 경로와 무시 규칙 |
| `python -m pytest -q -rs tests/test_architecture.py` | 정적 import 규칙과 실제 제품 모듈의 위반 위치. `src/`가 비어 있으면 제품 검사를 건너뛴다. |
| `python -m pytest -q tests/test_runtime.py` | FastAPI 상태 응답, 고정 응답을 쓰는 LangChain 에이전트의 LangGraph 실행, 예시 설정으로 Anthropic 클라이언트 초기화. 외부 모델은 호출하지 않는다. |
| `python -m pytest -q tests/test_bedrock.py` | AWS에서 쓰는 Bedrock 연결. AWS로 나가기 직전에 가짜로 답해 요청 형식, 도구 호출, 실패, 제한 시간을 확인한다. 제품의 모든 응답 형식에 Bedrock이 거절하는 조건이 없는지도 본다. 실제 Bedrock은 호출하지 않는다. |
| `python -m pytest -q tests/test_model_retry.py` | 모델 호출의 재시도. Anthropic과 Bedrock의 실제 오류 형식으로 어떤 오류를 몇 번 다시 부르는지, 서버가 알려 준 대기 시간과 재시도 금지, 제한 시간과 권한 회수를 지키는지 확인한다. 외부 모델은 호출하지 않는다. |
| `python -m pytest -q tests/test_harness.py` | 모의 T-06 브리핑, 역할·품목행 범위, 호출 전 일괄 검증, 횟수·동시 실행 제한, 토큰 기록, 동시 실행 중 한 품목행의 실패 격리 |
| `python -m pytest -q tests/test_tool_permissions.py` | 7개 역할의 도구 노출과 호출, 권한 철회·정책 장애·다른 품목행 차단, 백엔드의 403·404 거절, T-10 예약 전후의 권한 재검사 |
| `python -m pytest -q tests/test_web_evidence.py` | 웹 근거 수집: 예약한 상품만 조사, 원문에 없는 발췌·값과 다른 업체의 페이지 거절, 미확인 사유 구분, 업체별 실패 격리, Bedrock 형식 |
| `python -m pytest -q tests/test_web_items.py` | 공급 형태·소재·적용 분야 수집: 예약 한 번에 여러 항목, 항목별 저장과 실패 격리, 다른 상품·다른 이름·회사 소개 거절, 값 충돌 |
| `python -m pytest -q tests/test_orchestration.py` | 등록된 7개 노드, 위임 허용·거부, 위임 전후 동일 품목행과 도구 한도 유지, 모의 T-10 예약·반환·실패 격리 |
| `python -m pytest -q tests/test_local_chat.py` | [로컬 채팅](../README.md#로컬-채팅-테스트)의 역할 선택·위임 경로·브리핑·업무 기록·발송 차단, 제품 앱과의 경로 분리, 외부 출처 차단과 모델 선택. 실모델 분기도 대역으로 검사한다. |
| `python -m pytest -q tests/test_service.py` | 서비스 토큰의 서명·발급자·대상·만료·호출 계정 검증, 공개 키 조회 실패와 설정 누락 차단, 키 교체, 토큰 미노출, 실행 API 공통 오류 형식, 확인된 요청자 채팅의 실행 범위와 모델 설정 누락 차단. 공개 키는 로컬 모의 서버에서 받는다. |
| `python -m pytest -q tests/test_runs.py` | R-02의 작업별 입력 검증, 202 즉시 응답, 중복 실행 방지, 재개 거절, 업체 추천·견적요청 초안·독촉 초안·통지 초안·견적 비교·재문의 초안·협상 목표 제안·협상 메일 초안·법률 검토·최종 검토의 성공·실패와 서버 종료 시 T-34 보고. 도구 API는 로컬 모의 서버를 쓴다. |
| `python -m pytest -q tests/test_legal_review.py` | 단가 인하 메일 법률 검토의 버전·대상 확인, 근거 판의 목표 금액과 비교에 포함된 현재 금액, 거래 사실, 검색 횟수, 조문 인용 대조와 한 번 다시 쓰기, 판단 불가 저장과 실패 구분, 저장 재전송과 제한 시간, 로그의 메일·금액 미노출. 모델과 T-36·T-37·T-17·T-19·T-20은 대역을 쓴다. |
| `python -m pytest -q tests/test_rfq_mail.py` | 업체별 견적요청 메일 초안의 본문 값, 모델 입력 범위, 숫자·다른 업체 이름 검사와 한 번 다시 쓰기, 필수 값 누락과 저장 실패의 업체별 격리. 모델과 T-14는 대역을 쓴다. |
| `python -m pytest -q tests/test_reinquiry_mail.py` | 재문의 메일 초안이 고른 항목만 묻는지, 모델 입력 범위, 한 번 다시 쓰기, 값 누락·다른 업체·저장 거절 처리. 모델과 T-35·T-14는 대역을 쓴다. |
| `python -m pytest -q tests/test_followup_mail.py` | 독촉 메일의 업체별 회신 기한과 기한이 지난 업체 차단, 통지 메일의 담당자 사유, 모델 입력 범위, 한 번 다시 쓰기, 업체별 실패 격리와 저장 거절 처리. 모델과 T-35·T-14는 대역을 쓴다. |
| `python -m pytest -q tests/test_negotiation_target.py` | 업체별 협상 목표의 금액 범위 검사와 한 번 다시 묻기, 범위가 없을 때 모델 미호출, 지난 납기 제외, 근거 전달, 모델 입력 범위, 업체별 실패 격리, 저장 재전송과 제한 시간. 모델과 T-17·T-29·T-18은 대역을 쓴다. |
| `python -m pytest -q tests/test_negotiation_mail.py` | 협상 메일 초안의 본문 값, 승인되지 않았거나 최신이 아닌 목표의 차단, 현재 견적이 목표 이하일 때 금액 생략, 모델 입력 범위, 한 번 다시 쓰기, 조회·저장 거절과 제한 시간. 모델과 T-36·T-37·T-35·T-17·T-14는 대역을 쓴다. |
| `python -m pytest -q tests/test_final_review.py` | 최종 검토 설명의 금액·날짜, 모델 입력 범위, 동점과 업체 한 곳, 비교에서 빠진 업체 제외, 숫자·순위 차단과 한 번 다시 쓰기, 업체별 실패 격리, 오래된 비교표 차단, 저장 재전송과 제한 시간. 모델과 T-17·T-21은 대역을 쓴다. |
| `python -m pytest -q tests/test_quotes_api.py tests/test_quotation_extraction.py` | R-04의 입력 검증, 백엔드 응답 형식, 재시도할 실패의 503, 원문 위치 찾기와 품목 일치 여부. 고정 모델을 쓰며 실제 추출 정확도는 확인하지 않는다. |
| `python -m pytest -q tests/test_spec_values.py` | 요청 규격의 단위·범위·비교 방식·배관 호칭과 글자 값의 표기 비교. 단위가 없거나 뜻이 여럿이면 추측하지 않는지 확인 |
| `python -m pytest -q tests/test_item_search.py` | 품목 찾기의 검색어 순서와 개수, 약자 추가, 같은 품목 고르기, 모델에 보내는 값, 60개씩 나눠 묻기, 실패와 후보 0개의 구분. 모델, 임베딩, T-07은 대역을 쓴다. |
| `python -m pytest -q tests/test_embedding.py` | 업체 추천 임베딩의 환경 구분. 노트북용 가짜 벡터의 크기와 일정함, AWS용 Titan의 리전·요청 형식·순서·다시 시도·실패 때 중단, 알 수 없는 설정 거절. Titan은 보내기 직전에 대역이 답하므로 AWS 계정이 필요 없고 실제 호출은 확인하지 않는다. |
| `python -m pytest -q tests/test_spec_link.py` | 규격 이름 잇기의 표기만 다른 이름, 가까운 규격 10개 고르기, 같음·애매함·다름의 구분, 못 이은 규격 다시 묻기, 모델에 보내는 값, 실패와 빈 결과의 구분. 모델과 임베딩은 대역을 쓴다. |
| `python -m pytest -q tests/test_spec_match.py` | 업체 판정의 결과 다섯 가지, 코드 판정 우선, 같음과 애매함의 순서, 상품끼리 규격을 섞지 않는지, 가장 좋은 상품 고르기, T-25 보류, 모델에 보내는 값, 실패와 모름의 구분. 모델과 T-25는 대역을 쓰며 실제 판단 정확도는 확인하지 않는다. |
| `python -m pytest -q tests/test_recommendation.py` | 업체 추천의 조회부터 저장까지. 업체별 추천·제외 결과, 공통 제품에 연결된 상품의 적용 범위, 규격 없는 요청의 근거, ERP 재조회, 임시 순위, 조회 실패 때 저장하지 않는지. 모의 백엔드는 T-13의 거부 조건을 따라 만든 대역이며 실제 백엔드와의 연동은 확인하지 않는다. |
| `python -m pytest -q -rs tests/test_spec_compare.py` | 규격 비교 쿼리의 T-25 규칙, 값의 파라미터 전달, 100개씩 나눠 호출, 검증 보류와 모름의 구분. [실제 그래프 비교](#규격-비교-쿼리를-실제-neo4j에서-실행하기)는 `NEO4J_TEST_URL`이 있을 때만 실행 |
| `python -m pytest -q tests/test_chat_api.py` | R-01의 인증 설정 누락 시 차단, 턴과 실행 범위 대조, SSE 이벤트, T-06 단일 호출 및 부분 실패 처리 |
| `python -m pytest -q tests/test_requester_chat.py` | 요청자 채팅의 분류 전 권한 확인, 의도별 `intent` 이벤트와 답변 순서, 한 경로의 실패 격리, 빈 초안 판단, 되묻는 후보와 용역 제외 동의 이벤트. 고정 모델을 쓰며 실제 분류 정확도는 확인하지 않는다. |
| `python -m pytest -q tests/test_draft_changes.py` | 이어서 말한 내용으로 초안을 고치고 품목을 더하는 T-03 본문·헤더, 말하지 않은 값 유지, 대상이나 값이 불분명할 때 저장 0회, 삭제한 번호 건너뛰기, 그사이 바뀐 초안과 저장 실패 안내. 고정 모델과 모의 백엔드를 쓰며 실제 추출 정확도는 확인하지 않는다. |
| `python -m pytest -q tests/test_intake.py` | 채팅으로 말한 새 요청을 초안에 저장(T-03)하는 본문·헤더, 원문에 없거나 어림잡은 값의 되묻기, 저장 실패·응답 유실 안내, 용역 제외 동의 전 저장 0회. 고정 모델과 모의 백엔드를 쓰며 실제 추출 정확도는 확인하지 않는다. |
| `python -m pytest -q tests/test_item_choice.py` | 초안 품목을 ERP에서 찾아(T-02) 후보를 보내는 `item.choice`, 말한 규격과 ERP 규격의 비교, 조회 실패와 후보 없음의 구분, 다시 찾기, 동시 조회 수, ERP 주문 수량 미리보기(T-27). 고정 모델과 모의 백엔드를 쓰며 실제 ERP 조회와 환산은 확인하지 않는다. |
| `python -m pytest -q tests/test_lookup.py` | 요청자의 실제 조회 도구(T-05, T-23)가 보내는 경로·헤더·검색 조건과 거절·실패 시 답변 차단, 지난 대화 목록과 모델이 고른 건의 되묻기. 백엔드 응답은 대역이다. |
| `python -m pytest -q tests/test_converter.py` | R-05의 인증, 읽을 수 없는 PDF 422, 변환 중 겹친 요청의 즉시 503과 상태 확인 응답. PDF 변환 의존성 없이 실행 |
| `python -m pytest -q` | 저장소의 전체 기본 테스트 |

문서 검사는 Git이 추적하는 파일과 무시되지 않은 새 파일을 대상으로 한다. 외부 URL, 문서 안의 제목 앵커, 링크가 가리키는 내용의 정확성은 직접 확인한다. 파일명 검사는 비밀값 탐지를 대신할 수 없으므로 커밋 전에 변경 내용도 검토한다.

## 규격 비교 쿼리를 실제 Neo4j에서 실행하기

[비교 쿼리](../src/venfit_agent/tools/spec_compare.py)나 [값 읽기](../src/venfit_agent/tools/spec_values.py)를 바꾸면 노트북에서 실행하고 결과를 PR에 적는다. `agent-check`에는 Neo4j가 없어 이 부분을 건너뛴다. 시험은 데이터가 있는 DB에서는 실패하며, 직접 만든 값만 넣고 끝나면 지운다.

```sh
docker run --rm -d --name spec-neo4j -p 127.0.0.1:57474:7474 -e NEO4J_AUTH=none neo4j:5.26.35-community
NEO4J_TEST_URL=http://127.0.0.1:57474 python -m pytest -q tests/test_spec_compare.py
docker stop spec-neo4j
```

Windows PowerShell에서는 `$env:NEO4J_TEST_URL = "http://127.0.0.1:57474"`로 먼저 지정한다.

## 조회 도구를 추가할 때

1. API 명세에서 호출 주체·행위 등급·대상 범위·업무 단계를 확인하고 [역할별 목록](../src/venfit_agent/roles.py)을 갱신한다. 쓰기와 조회가 섞인 도구는 모델에 직접 등록하지 않는다.
2. [모의 백엔드](../tests/fakes/backend.py)에 도구를 등록한다. 식별자와 업무 단계는 `runtime.context.scope`에서 읽는다. 품목행이 필요한 도구는 [LINE_TOOLS](../src/venfit_agent/harness/permissions.py)에도 추가한다.
3. [합성 권한](../tests/fixtures/tool_permissions.json)에서 허용할 역할에만 도구를 추가한다. [로컬 채팅](../tests/local_chat.py)의 해당 업무에만 실행 권한을 부여한다. [검사](../tests/test_tool_permissions.py)에서 허용된 경우의 호출 대상과 횟수, 거부 시 호출 0건과 데이터 미노출을 확인한다.
4. 저장소 루트에서 아래 명령으로 권한과 위임, R-01을 함께 검사한다. 권한 철회는 실행 중 합성 권한을 바꿔 재현한다. 실제 서비스에 접속하지 않는다.

```sh
python -m pytest -q tests/test_tool_permissions.py tests/test_orchestration.py tests/test_chat_api.py
python scripts/check.py
```

## PR 자동 검사

`main`에 병합하려면 GitHub Actions에서 아래 세 검사를 모두 통과하고, 줄 코멘트를 모두 resolve하고, 리뷰어 1명 이상의 승인을 받아야 한다.

- [agent-check](../.github/workflows/check.yml)는 PR을 열거나 다시 열 때, 새 커밋을 푸시할 때, 초안을 리뷰 가능 상태로 바꿀 때 Python 3.13에서 의존성을 설치하고 `python -m pip check`와 `python scripts/check.py`를 실행한다. `main` 푸시에도 같은 검사를 실행한다.
- [pr-rules](../.github/workflows/pr-rules.yml)는 PR을 열거나 다시 열 때, 커밋을 푸시할 때, 제목이나 본문을 수정할 때 실행한다. 저장소를 체크아웃하지 않고 PR 정보와 `Closes`로 연결된 이슈만 읽는다.
- [self-review](../.github/workflows/self-review.yml)는 PR을 열거나 다시 열 때, 커밋을 푸시할 때, 제목이나 본문을 수정할 때, 초안을 리뷰 가능 상태로 바꿀 때 실행한다. PR 작성자의 마지막 셀프 리뷰가 "리뷰 요청 가능"이고 그때 본 커밋이 현재 변경과 맞는지 확인하며, 초안에서는 건너뛴다. 셀프 리뷰를 올려도 다시 실행되지 않으므로 초안을 리뷰 가능 상태로 바꾸거나 Re-run 한다. 검사를 고치면 `bash .github/tests/self-review.sh`를 실행한다.

제목이나 본문만 수정하면 `pr-rules`와 `self-review`만 다시 실행한다. PR 대상을 다른 브랜치에서 `main`으로 바꾼 뒤 `agent-check` 결과가 없으면 PR을 닫았다가 다시 열어 세 검사를 실행한다.

`pr-rules`가 실패하면 아래 항목을 확인한다.

1. 브랜치명은 `feat/12/buyer-chat`처럼 태그, 이슈 번호, 영문 소문자·숫자·하이픈으로 된 설명을 슬래시로 구분한다. 허용 태그는 `feat`, `fix`, `infra`, `docs`, `test`, `refactor`, `chore`, `style`이다.
2. 제목은 `feat : [agent] 구매 담당자 채팅 구현`처럼 작성한다. 공통 검사는 영역 생략을 허용한다. 이 저장소에서는 [협업 순서](../AGENTS.md#github-협업-순서)에 따라 `[agent]`를 붙이고 이슈 제목과 맞춘다.
3. [팀 PR 양식](https://github.com/refactory-lgcns6th/.github/blob/main/.github/pull_request_template.md)의 제목 다섯 개를 그대로 두고 관련 이슈에 `Closes #12`처럼 실제 이슈 번호를 적는다. 브랜치 번호와 이슈 번호가 같은지는 작성자가 확인한다.
4. 연결된 이슈는 제목 형식과 org 이슈 양식의 항목을 그대로 둔다. 이슈만 고쳤으면 `pr-rules`를 Re-run 한다. 명사형이 아닌 문장과 긴 글은 경고만 표시하고 실패시키지 않는다.

## 제품 코드의 import 규칙

[검사 코드](../tests/test_architecture.py)의 `BOUNDARIES`가 제한 모듈 목록의 기준이다. 아래 경로는 `src/venfit_agent/` 기준이며 제품 구현 시 적용한다.

| 경로 | 허용 목적 |
| --- | --- |
| `harness/model.py` | 모델 공급자 SDK 호출과 LangChain 채팅 모델 초기화 |
| `clients/backend.py` | 백엔드 도구 API 통신 |
| `persistence/checkpoint.py` | PostgreSQL 대화 체크포인트 연결 (`psycopg`, `psycopg2` 등) |
| `persistence/cache.py` | 복구 가능한 임시 캐시에만 `redis` 또는 `valkey` 클라이언트 사용 |

`langchain.chat_models`와 `langchain_community.chat_models`는 모델 초기화 경로에서만 가져온다. `openai`, `langchain_openai`와 커뮤니티 패키지의 `ChatOpenAI` 직접 import는 이 경로에서도 금지한다.

실제 ERP·메일·그래프·검색 호출은 백엔드가 맡는다. 예외가 필요한 경우 허용 모듈과 금지 모듈의 테스트를 한 쌍으로 추가한다. 정적 검사는 명시된 import를 확인한다. 동적 로딩, 호출 주소, 인증·권한과 승인 대조는 런타임 테스트에서도 확인해야 한다.

## 제품 구현 후 추가할 검사

1. **단위 테스트**에서 모델 응답과 도구 결과를 고정하고 [구매 담당자 사례](plans/001-buyer-orchestrator.md)의 허용·거부·부분 실패 분기를 확인한다. 호출 기록으로 실제 대상과 횟수를 검증한다.
2. **계약 테스트**에서 [연동 규격](backend-and-chat-contracts.md)과 백엔드 응답의 필드·버전·오류를 대조한다. 권한 철회와 중복 사건도 포함한다.
3. **통합 테스트**에서 가상 고객사와 모의 ERP를 사용한다. 보류 중 회신, 삭제된 행, 체크포인트 복구, 승인본 변경과 ERP 일부 접수를 검증한다.
4. **실모델 평가**는 기본 검사와 별도 실행한다. 사전에 고정한 입력과 모델·프롬프트 버전, 실행 ID, 분자·분모, 지연 시간, 사용량과 비용을 기록한다.

평가 입력은 비식별 합성 자료만 사용한다. 정답은 별도 `ground_truth/`에서 채점할 때만 읽는다. 로컬 결과는 `evals/reports/`에 두고 공개 저장소에서 제외한다. CI와 프롬프트에는 비공개 정답을 넣지 않는다.

## 인수 목표

| 근거 | 평가 항목 | 목표 |
| --- | --- | --- |
| AI 설계안 v2.1 9장 가, E6 | 요청자·구매 담당자 오케스트레이터의 채팅 의도 | 행동·대상 일치율을 각각 기록하고 허용 밖 행동과 승인 우회는 0건, 근거 연결률은 100% |
| NFR-LAT-001 | 채팅 첫 응답, 추천 완료, 비교표 계산 | 동시 사용자 5명, 기능별 100회 이상, p95 각각 3초·10분·1초 이내, 오류율 각각 1% 이하 |
| NFR-TPS-001, NFR-ACL-001 | 세션 목록·상세·검색 | 세션 1만 건, 동시 사용자 5명, 기능별 100회 이상, p95 2초 이내, 오류율 1% 이하, 권한 위반 0건 |

이 수치는 인수 목표다. 개발 하네스 통과만으로 제품 품질이나 배포 성공을 판정하지 않는다.
