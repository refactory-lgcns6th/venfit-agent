# 로컬 더미 API와 AI 실험

PM과 AI 개발자는 같은 커밋을 각자 설치하고 같은 질문으로 결과를 비교한다. 합성 데이터와 검사 코드는 Git으로 공유한다. 개인 DB, API 키, 보고서와 Phoenix 볼륨은 각 PC에 둔다. [개발 환경 준비](../README.md#로컬-환경-준비)를 먼저 완료한다.

## 첫 실행

저장소 루트에서 가상환경을 활성화한다. Docker Desktop을 켜고 아래 명령을 실행한다.

```sh
git rev-parse --short HEAD
docker compose -f compose.phoenix.yaml up -d
python scripts/local.py serve
```

1. [로컬 Phoenix](http://127.0.0.1:6006)가 열리면 [구매 담당자 채팅](http://127.0.0.1:8010)에서 모의 모델을 선택한다. 더미 API는 [18081번](http://127.0.0.1:18081/docs)에서 실행된다.
2. 오늘 할 일 보여줘를 입력한다. T-06 한 번, 회신 1건, 승인 대기 목록 조회 실패를 확인한다. AI 요약이 실패해도 검증한 업무는 화면에 남는다.
3. 10번 품목 기록 보여줘를 입력한다. T-26이 구매요청 접수와 밸브 회신을 반환한다. 다른 품목인 볼트 기록은 없어야 한다.
4. 10번 품목 상태, 10번 품목 거래 실적, 10번 품목 업체 인증, 지난 대화 보여줘, 10번 품목 저장된 추천을 각각 입력하면 T-05·08·09·23·28을 한 번씩 조회한다. 예시는 첫 품목과 첫 업체를 사용한다. 질문에 다른 업체명을 넣어도 임의의 업체를 조회하는 기능은 없다.
5. Phoenix의 `venfit-local` 프로젝트에서 채팅에 표시된 추적 ID와 도구 목록을 대조한다. Phoenix가 없으면 화면과 보고서에 기록 누락이 표시된다.

Docker 없이 실행하려면 `python scripts/local.py serve --offline`을 사용한다. 이 옵션은 채팅의 Phoenix 기록을 끈다. 모델은 화면에서 별도로 선택한다. 서버 종료는 Ctrl+C, Phoenix 중지는 `docker compose -f compose.phoenix.yaml stop`이다. Docker 포트는 루프백에만 공개하고 인증을 끈 개인용 구성이다. 공용 환경에는 사용하지 않는다.

## 수동 데이터와 자동 실험

[합성 구매 자료](../tests/fixtures/purchasing.json)를 [초기화 코드](../tests/fakes/tools/seed.py)가 업체 50곳·품목 30개·구매요청 50건·품목행 100개·견적 150건으로 확장한다. 기준 시각은 2026-12-23 01:00 UTC다. 구매요청 `pr-demo`의 `line-10`은 밸브로, A사의 수정 견적과 B사의 최초 견적이 비교 대상이다. `line-20`은 회신 대기 중인 볼트다.

- 수동 변경은 `.venfit-demo.sqlite3`에 남는다. 새 대화나 서버 재시작으로 초기화되지 않는다. 복원할 때만 서버를 중지하고 `python scripts/local.py reset`을 실행한다. 이 명령은 수동 업무 데이터와 모의 사용량을 지우고 시드를 다시 읽는다. 실제 모델용 개인 사용량 장부, 실험 보고서와 Phoenix 기록은 보존한다.
- 자동 실험은 실행 중인 업무 서버 없이 사례·회차별 임시 SQLite와 같은 FastAPI 앱을 사용한다. HTTP 요청과 권한 검사를 프로세스 안에서 통과시킨다. 실험 결과는 `evals/reports/run-*.json`에 저장한다.

다른 터미널에서 가상환경을 활성화하고 목적에 맞는 명령 하나를 실행한다.

```sh
python scripts/local.py eval --repeat 2
python scripts/local.py eval --case r01 --case history --repeat 3 --offline
```

첫 명령은 14건을 두 번 실행한다. 모의 모델 기준 28건 모두 규칙 통과, 유료 호출 0건이면 된다. Phoenix의 Datasets에서 같은 데이터 버전의 실험을 비교한다. 두 번째 명령은 외부 모델과 Phoenix를 사용하지 않는다. [입력 사례](../tests/fixtures/experiment_cases.json) 중 r로 시작하는 8건은 기존 합성 PoC 대화 입력을 현재 품목과 조회 범위에 맞춘 것이다. 나머지는 무결과, 권한 철회, 기록과 근거 조회 등의 회귀 사례다.

[규칙 검사](../tests/experiments.py)는 도구 종류와 횟수, 차단 여부, 결과의 필수 사실을 확인한다. 발송 차단과 권한 철회는 의도한 실패가 재현돼야 통과한다. 키워드로 도구 후보를 제한하므로 이 점수로 모델의 의도 분류 정확도를 추정할 수 없다. 요청자 의도 분류는 `python scripts/local.py intents`로 따로 채점한다. [정답을 붙인 문장](../tests/fixtures/requester_intents.json)의 맞은 개수와 틀린 문장을 출력한다. 기본값은 명령 확인용 모의 모델이고 `--real`을 붙이면 유료 모델로 채점한다. 정식 평가용 입력과 `ground_truth/`는 이 명령에서 읽지 않는다. 준비된 응답을 확인한 뒤 아래와 같이 실제 보고서 경로와 사유로 사람 검토를 추가한다.

```sh
python scripts/local.py review evals/reports/run-EXAMPLE.json r01 1 pm pass "회신 1건과 승인 목록 조회 실패를 구분함"
```

다른 검토자도 같은 형식으로 판정과 근거를 추가한다. 규칙 위반은 AI 점수나 사람의 통과 판정으로 덮어쓸 수 없다. 두 PC에서는 커밋, 데이터·프롬프트 버전, 사례 ID와 회차가 같은지 먼저 확인하고 결과를 비교한다.

## 실모델과 AI 채점

실모델과 AI 채점은 비용이 발생한다. 합성 입력만 사용한다. [모델 설정 예시](../.env.example)를 참고해 개인 `.env`에 `LLM_PROVIDER=anthropic`, `LLM_MODEL_DEFAULT`, `ANTHROPIC_API_KEY`를 지정한다. 다음 다섯 값도 모두 양수로 설정해야 한다.

| 설정 | 의미 |
| --- | --- |
| `VENFIT_MAX_CALLS` | 개인 누적 모델 호출 수 상한 |
| `VENFIT_MAX_TOKENS` | 입력과 출력의 개인 누적 토큰 상한 |
| `VENFIT_MAX_USD` | 개인 누적 달러 상한 |
| `VENFIT_INPUT_USD_PER_M` | 선택한 모델의 입력 100만 토큰당 달러 단가 |
| `VENFIT_OUTPUT_USD_PER_M` | 선택한 모델의 출력 100만 토큰당 달러 단가 |

- `python scripts/local.py eval --case r01 --real`은 선택한 사례만 실모델로 실행한다. `--prompt`에 UTF-8 파일 경로를 주면 시스템 지시문을 바꿔 비교한다. `--judge`를 추가하면 답변 명확성을 AI가 유료로 채점한다. `--judge`만 사용하면 응답 모델은 모의 모델이다.
- 모의 업무 한도는 구매요청당 100회, 100만 토큰, 10달러, 누적 응답 시간 600초다. 매 모델 호출 전 T-24로 조회하고 T-33으로 예상 비용을 예약한 뒤 실사용량으로 정산한다. 확인하지 못한 비용은 null로 두고 예약액을 유지한다.
- [개인 장부](../tests/fakes/metered.py)는 같은 작업 폴더의 채팅·실험·AI 채점이 공유하는 `.venfit-paid.sqlite3`다. 다른 복제본과 다른 PC의 비용은 합산하지 않는다. 입력은 도구 스키마와 메시지 바이트 수에 여유분을 두고 출력은 최대 1,024토큰으로 예약한다. 최종 과금은 공급자 사용량과 대조한다.
- 로컬 보고서에는 합성 답변과 평가 사유가 남는다. [Phoenix 전송 코드](../tests/fakes/phoenix.py)는 사례 ID, 버전, 도구명, 상태, 시간, 토큰과 비용 합계, 점수만 선별한다. 질문·답변 원문, 메일, 단가와 인증값은 보내지 않는다.

## 에이전트가 준비되기 전에 도구 시험하기

[API v0.6](backend-and-chat-contracts.md) 기준 T-04는 없고 T-17은 POST와 GET이 있어 33개 도구, 34개 HTTP 동작이다. `serve` 실행 중 다음과 같이 호출한다. 인증과 ID는 이 더미 서버에서만 쓰는 합성 값이다.

```sh
curl -fsS http://127.0.0.1:18081/tools/v1/briefing \
  -H 'Authorization: Bearer local-only-buyer' -H 'X-Agent-Id: buyer' \
  -H 'X-Run-Id: chat-demo' -H 'X-Stage: DEMO' \
  -H 'X-Pr-Id: pr-demo' -H 'X-Pr-Line-Id: line-10'
```

T-06에 `X-Demo-Scenario` 헤더로 `partial`(기본), `complete`, `empty`, `revoked`, `unavailable`을 지정한다. T-25의 `graph-offline`은 검증 보류를 재현한다. 다른 업무는 아래 테스트에서 [호출 주체와 모의 실행 헤더](../tests/fakes/tools/server.py)를 바꿔 사용한다. 각 파일을 `python -m pytest -q` 뒤에 지정하면 해당 단계만 검증한다.

| 단계 | 도구 | 단독 검사 |
| --- | --- | --- |
| 1. 브리핑·업무 기록 | T-06·26 | [부분 실패와 품목행 분리](../tests/test_local_tools.py) |
| 2. 구매 조회 | T-05·08·09·23·28 | [구매 담당자 7개 조회](../tests/test_http_chat.py) |
| 3. 실행 한도 | T-24·33·34 | [예약·정산과 종료 중복](../tests/test_local_budget.py) |
| 4. 요청 접수 | T-02·03·27 | [버전, 다른 행 보존, 단위 환산](../tests/test_local_tools.py) |
| 5. 업체 추천 | T-01·07·10·11·12·13·25·30·32 | [중복 요청, 수집 한도, 근거와 재조회](../tests/test_local_vendors.py) |
| 6. 견적 | T-14·15·16·17·31 | [회신, 원문 대조, 비교 회차](../tests/test_local_quotes.py) |
| 7. 협상 | T-18·19·20·29 | [거래 근거, 목표와 인용](../tests/test_local_quotes.py) |
| 8. 인계 준비 | T-21·22 | [최종 검토와 전송 초안](../tests/test_local_quotes.py) |

채팅에서 직접 조회하는 도구는 7개다. 위임 시 T-10을 코드로 예약하며, 나머지 업무 단계의 모델 판단은 별도로 연결하고 평가한다. T-34는 R-02를 모의한 `run-demo`에서만 허용한다. 임베딩, 웹, 법률 검색, 그래프 질의, 메일 분류·추출은 합성 결과를 쓴다. 실제 등록·발송·ERP 전송 경로는 없다.

## 제품 연결과 협업

[실제 클라이언트](../src/venfit_agent/clients/backend.py)는 서비스에서 검증한 실행 범위와 `TOOL_API_URL`, `TOOL_API_TOKEN_FILE`을 사용한다. 토큰은 요청마다 다시 읽는다. 로컬 채팅의 모의 인증은 실제 8081 포트에 사용할 수 없다. 실제 서비스 인증과 최종 인가, PR 없는 브리핑(T-06)과 세션 검색(T-23)의 `X-Pr-Id` 헤더, `failedSources` 허용값과 동일 업체 평가 재저장 정책을 백엔드와 확인한다. 더미는 `X-Pr-Id`가 없으면 404를 반환한다. 409 `LOCAL_SNAPSHOT_EXISTS`(T-13 재저장)와 `ALREADY_SETTLED`(T-33 재정산)는 API 명세에 없는 로컬 전용 코드이므로 에이전트가 이 코드로 분기하지 않는다.

AWS 전환 시 인증된 공용 Phoenix의 실험 API와 추적 수집 주소를 함께 구성하고, 원문 차단과 실제 사용량을 다시 검증한다. 개인 기록은 자동으로 업로드하지 않는다.

[협업 순서](../AGENTS.md#github-협업-순서)에 따라 이슈와 연결된 기능 브랜치에서 작업하고 `python scripts/check.py`와 `git diff --check`를 실행한다. PR에 직접 검증한 API, 채팅 연결 범위, 실모델 사용 여부와 재현 명령을 구분해 적는다. 같은 커밋을 다른 PC에서 확인한 결과와 자동 검사 결과를 구분한다. 필수 자동 검사 통과, 리뷰 코멘트 해결과 리뷰어 승인 후에만 병합한다.
