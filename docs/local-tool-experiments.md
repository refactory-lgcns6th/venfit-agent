# 로컬 더미 API와 AI 실험

PM과 AI 개발자는 같은 커밋을 각자 설치하고 같은 질문으로 결과를 비교한다. 합성 데이터와 검사 코드는 Git으로 공유한다. 개인 DB, API 키, 보고서와 Phoenix 볼륨은 각 PC에 둔다. [개발 환경 준비](../README.md#로컬-환경-준비)를 먼저 완료한다.

## 첫 실행

저장소 루트에서 가상환경을 활성화한다. Node.js 22.12 이상과 npm을 준비한다. Docker Desktop을 켜고 아래 명령을 실행한다.

```sh
git rev-parse --short HEAD
npm ci --prefix tests/chat_ui
npm run build --prefix tests/chat_ui
docker compose -f compose.phoenix.yaml up -d
python scripts/local.py serve
```

1. [로컬 Phoenix](http://127.0.0.1:6006)가 열리면 [구매 담당자 채팅](http://127.0.0.1:8010)에서 모의 모델을 선택한다. 더미 API는 [18081번](http://127.0.0.1:18081/docs)에서 실행된다.
2. 오늘 할 일 보여줘를 입력한다. T-06 한 번, 회신 1건, 승인 대기 목록 조회 실패를 확인한다. AI 요약이 실패해도 검증한 업무는 화면에 남는다.
3. 10번 품목 기록 보여줘를 입력한다. T-26이 구매요청 접수와 밸브 회신을 반환한다. 다른 품목인 볼트 기록은 없어야 한다.
4. 10번 품목 상태, 10번 품목 거래 실적, 10번 품목 업체 인증, 지난 대화 보여줘, 10번 품목 저장된 추천을 각각 입력하면 T-05·08·09·23·28을 한 번씩 조회한다. 거래 실적과 인증의 기본 대상은 첫 업체다. 추천 순서나 이름으로 업체를 선택하면 후속 조회도 그 업체를 기준으로 한다.
5. 실험실의 실행 기록에서 **Phoenix 열기**를 누른다. 실행은 해당 trace로, 에이전트·모델·도구는 해당 span으로 이동한다. Phoenix의 `venfit-local` 프로젝트에서 실행 → 에이전트 → 모델·도구 순서와 단계별 input·output을 확인한다. 같은 대화의 실행은 Sessions에 묶인다. 전송하지 못했으면 화면에는 링크 없이 상태만, 보고서에는 기록 누락이 표시된다. 여러 도구를 동시에 호출하다 하나가 실패해 취소된 나머지 호출은 저장한 기록과 Phoenix에 남지 않고 진행 내역에만 `중단`으로 표시된다.

Docker 없이 실행하려면 `python scripts/local.py serve --offline`을 사용한다. 이 옵션은 채팅의 Phoenix 기록을 끈다. 모델은 화면에서 별도로 선택한다. 서버 종료는 Ctrl+C, Phoenix 중지는 `docker compose -f compose.phoenix.yaml stop`이다. Docker 포트는 루프백에만 공개하고 인증을 끈 개인용 구성이다. 공용 환경에는 사용하지 않는다.

## 채팅과 샘플 검수

[원본 목업](https://github.com/refactory-lgcns6th/venfit-mock-erp/tree/45b783384ec697a624e9b4f8d6fc30a01182252f/venfit_mockup)의 React 화면과 브랜드 자산을 [에이전트 기준 커밋](https://github.com/refactory-lgcns6th/venfit-agent/commit/528344d3e125583397d670956671209ae7fee1cf)에 연결했다. 화면, 대화 저장, 실험실은 8010에서만 제공한다. 목업의 Node 서버와 외부 ERP, 메일 서버는 실행하지 않는다.

1. **구매 담당자**로 들어가 실험실을 열고 `오늘 할 일 보여줘`를 보낸다. 실행 기록에서 T-06 한 번과 일부 조회 실패를 확인한다. 모의 모델의 토큰 수는 미집계다. [실모델](#실모델과-ai-채점)은 기본적으로 전송할 때마다 유료 호출을 확인한다. 해당 대화의 이전 발화도 모델에 전달하므로 합성 자료만 입력한다.
2. `10번 품목 기록 보여줘` → `그 품목의 업체 추천해줘` 순으로 묻는다. 두 번째 질문은 T-28로 이미 저장된 추천을 확인한다. 다른 대화를 열었다 돌아와 `그중 두 번째 업체는 어때?`를 묻고 나래기공이 나오는지 확인한다. 새로 추천을 시도하려면 `10번 품목 업체 추천해줘`를 사용한다. T-10 예약은 새 추천의 완료를 뜻하지 않는다.
3. `견적 요청 준비해줘`에서 **샘플로 계속**을 선택한다. 이미 등록된 구매요청 한 행과 업체 두 곳을 사용한다. 견적요청 메일을 작성하고 업체별로 승인한다. 받는 사람은 선택한 업체의 모의 주소로 고정된다. 제목이나 본문을 수정하면 기존 승인은 무효가 된다. 채팅 문장만으로 발송되지 않는다.
   ERP에 업체 이메일 주소가 없을 때 담당자가 수신자 주소를 직접 입력하는 절차(T-14, U-052·U-053)는 실험실에서 검증할 수 없다.
4. 실험실에서 가온정밀을 선택해 **납기 누락** 예시를 편집한다. 상세 패널을 열었다 돌아와 등록한다. 회신 1건과 대기 1건이 보이면 서버를 재시작해 복원 여부를 확인한다. 나래기공은 **직접 작성**으로 등록한다. 자동 회신이나 메일 추출은 없다. 회신 등록 후 실험실에서 **샘플로 계속**을 선택하면 원문을 복사한 새 대화에서 합성 자료의 예시 단가를 확인할 수 있다. 이 샘플을 초기화하면 분기 당시 받은 원문은 남고 이후 회신과 작업만 사라진다.
5. **샘플 비교표 보기**에서 회신 원문을 비교한다. 납기 협상을 선택하면 모의 발송과 수동 회신을 반복한다. 업체별 납기 협상은 한 번씩 실험할 수 있다. 최종 선정 업체와 사유, ERP에 보낼 견적 범위를 따로 지정해 모의 전송한다.
6. 원본 대화에서 샘플을 하나 더 만든다. **이 샘플 초기화**는 확인한 샘플만 생성 당시 상태로 복원한다. 원본과 다른 샘플은 보존된다. 샘플에서 생성한 업무는 도구 성공이나 일반 실험 점수에 넣지 않고 Phoenix에도 보내지 않는다.
7. **요청자**로 다시 로그인해 `볼트 10개 구매 요청`을 보낸다. 샘플로 계속한 뒤 수량을 수정하고 최신 카드에서만 모의 ERP 등록을 승인한다. 역할 간에 대화나 샘플이 전달되지 않는다.

두 PC에서 같은 커밋으로 `python scripts/check.py`, `npm test --prefix tests/chat_ui`, `npm run build --prefix tests/chat_ui`와 아래 반복 평가를 실행한다. 각자 커밋, Python·Node 버전, 연결한 도구와 결과, 샘플에서 확인한 단계, 미실행 항목을 나눠 기록한다. 화면의 계정 선택은 로컬 시연용이며 인증 기능이 없다.

대화·승인·수동 회신은 `.venfit-chat.sqlite3`에 저장한다. 별도 실험에는 시작 전에 `VENFIT_CHAT_DB`로 다른 로컬 파일을 지정한다. 기존 더미 DB가 `demo-1`이면 저장된 첫 추천은 한 곳일 수 있다. 새로 설치한 `demo-2`에는 두 곳이 있다. 기존 자료가 필요한 경우 보존하고 새 작업 트리에서 시작한다.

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

[규칙 검사](../tests/experiments.py)는 도구 종류와 횟수, 차단 여부, 결과의 필수 사실을 확인한다. 발송 차단과 권한 철회는 의도한 실패가 재현돼야 통과한다. 키워드로 도구 후보를 제한하므로 이 점수로 모델의 의도 분류 정확도를 추정할 수 없다. 요청자 의도 분류는 `python scripts/local.py intents`로 따로 채점한다. [정답을 붙인 문장](../tests/fixtures/requester_intents.json)의 맞은 개수와 틀린 문장을 출력한다. 기본값은 명령 확인용 모의 모델이고 `--real`을 붙이면 유료 모델로 채점한다. 부품과 용역 나누기는 `python scripts/local.py scopes`로 채점한다. [제미나이가 만든 문장과 정답](../tests/fixtures/requester_scopes.json)에 비춰 맞음, 확인 요청(다시 묻거나, 동의를 받으며 수량을 비움), 틀림으로 나눈다. 여기서 모의 모델은 정답대로 나누므로 점수는 코드의 한계만 보여 준다. 정식 평가용 입력과 `ground_truth/`는 이 명령에서 읽지 않는다. 준비된 응답을 확인한 뒤 아래와 같이 실제 보고서 경로와 사유로 사람 검토를 추가한다.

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

개인 데모에서 Anthropic 전송에 미리 동의하려면 `tests/chat_ui/.env.local`에 `VITE_ANTHROPIC_PREAPPROVED=true`를 넣고 `npm run build --prefix tests/chat_ui`를 실행한 뒤 새로고침한다. 이 빌드로 접속한 모든 사용자가 Anthropic을 선택하면 입력창과 실험실에는 모델명과 유료 표시만 남는다. 질문과 이전 대화는 확인창 없이 함께 전송된다. 기본 모델과 비용 한도는 그대로다. 경고와 확인창을 복원하려면 이 설정을 지우고 다시 빌드한 뒤 새로고침한다. `VITE_` 값은 브라우저에 공개되므로 API 키는 저장소 루트의 `.env`에만 둔다.

- `python scripts/local.py eval --case r01 --real`은 선택한 사례만 실모델로 실행한다. `--prompt`에 UTF-8 파일 경로를 주면 시스템 지시문을 바꿔 비교한다. `--judge`를 추가하면 답변 명확성을 AI가 유료로 채점한다. `--judge`만 사용하면 응답 모델은 모의 모델이다.
- 모의 업무 한도는 구매요청당 100회, 100만 토큰, 10달러, 누적 응답 시간 600초다. 매 모델 호출 전 T-24로 조회하고 T-33으로 예상 비용을 예약한 뒤 실사용량으로 정산한다. 확인하지 못한 비용은 null로 두고 예약액을 유지한다.
- [개인 장부](../tests/fakes/metered.py)는 같은 작업 폴더의 채팅·실험·AI 채점이 공유하는 `.venfit-paid.sqlite3`다. 다른 복제본과 다른 PC의 비용은 합산하지 않는다. 입력은 도구 스키마와 메시지 바이트 수에 여유분을 두고 출력은 최대 1,024토큰으로 예약한다. 최종 과금은 공급자 사용량과 대조한다.
- 로컬 보고서에는 합성 답변과 평가 사유가 남는다. 반복 실험의 [Phoenix 전송 코드](../tests/fakes/phoenix.py)는 사례 ID, 버전, 도구명, 상태, 시간, 토큰과 비용 합계, 점수만 선별하고 질문·답변 원문은 보내지 않는다. 로컬 채팅만 합성 데이터의 단계별 input·output을 로컬 Phoenix에 남긴다. AWS Phoenix에는 원문을 남기지 않는다. 인증값은 어디에도 남기지 않는다. 채팅에 실제 견적, 메일이나 인증값을 입력하지 않는다.

## 에이전트가 준비되기 전에 도구 시험하기

[API v0.6](backend-and-chat-contracts.md) 기준 T-04는 없고 T-17은 POST와 GET이 있어 33개 도구, 34개 HTTP 동작이다. `serve` 실행 중 [스웨거](http://127.0.0.1:18081/docs)에서 바로 호출할 수 있다. 인증과 ID는 이 더미 서버에서만 쓰는 합성 값이다.

1. 맨 위 **인증값** 표에서 도구에 맞는 값을 찾아 **Authorize**에 넣는다. 호출하는 에이전트가 바뀌면 인증값도 바꾼다.
2. **먼저 호출**에 적힌 도구가 있으면 순서대로 실행한다.
3. **Try it out**, **Execute**를 차례로 누른다. 예시값은 초기 데이터 기준이다. 저장 도구를 쓴 뒤 버전이 어긋나면 서버를 끄고 `python scripts/local.py reset`을 실행한다.

도구를 추가하거나 요청·응답·오류를 바꾸면 [설명](../tests/fakes/tools/docs.py), [필드 설명](../tests/fakes/tools/fields.py), [예시](../tests/fixtures/tool_docs.json)를 함께 고친다. [스웨거 검사](../tests/test_tool_docs.py)가 빠진 설명을 찾고, 34개 예시를 실제로 호출해 응답이 문서와 같은지 확인한다.

터미널에서는 다음과 같이 호출한다.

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
| 8. 전송 준비 | T-21·22 | [최종 검토와 전송 초안](../tests/test_local_quotes.py) |

채팅에서 직접 조회하는 도구는 7개다. 위임 시 T-10을 코드로 예약하며, 나머지 업무 단계의 모델 판단은 별도로 연결하고 평가한다. T-34는 R-02를 모의한 `run-demo`에서만 허용한다. 임베딩, 웹, 법률 검색, 그래프 질의, 메일 분류·추출은 합성 결과를 쓴다. 실제 등록·발송·ERP 전송 경로는 없다.

### API 명세와 다른 점

2026-12-28에 API 명세 v0.6(12/28)의 도구 33개와 대조했다. 명세에 값이 적혀 있지 않은 상태값은 DB v5.6으로 확인했다. 경로, 메서드, 호출 주체, 요청 필드 이름은 같다. 아래 차이는 더미에만 해당하므로 에이전트가 이 값에 의존하지 않는다.

| 항목 | 더미 | 명세 |
| --- | --- | --- |
| ID | `line-10`, `vendor-1` 같은 문자열 | UUID. `vendorId`는 십진 문자열 |
| 진행 단계(T-05·26) | `IN_PROGRESS`, `QUOTATION`, `WAITING`, `DRAFT` | `RECOMMEND`, `RFQ`, `REPLY`, `COMPARE`, `ERP_TRANSFER` |
| 기록 종류(T-26) | `STATUS` | `STATUS_CHANGED` 등 |
| 요청 수량(T-05) | 숫자 `10`. T-03으로 저장한 행만 문자열 | 소수 3자리 문자열 `"10.000"` |
| 임베딩 불일치(T-01) | 검사하지 않음 | 422 `EMBEDDING_MODEL_MISMATCH` |
| 업체 후보 검색(T-07) | 글자만 비교. `terms`를 비우면 `category`로 찾음 | BM25와 벡터 검색. `terms`를 비운 경우는 정하지 않음 |
| 품목행 헤더 | `X-Pr-Id`, `X-Pr-Line-Id` 항상 필요 | `X-Pr-Line-Id`는 품목행 업무에만 필요 |
| 사용 한도 초과 | T-33에서만 429 | 모든 도구에서 429 가능(추정). 공통 규칙에서 도구 정책 검사기가 사용량 한도를 확인하고, 오류 코드 시트에 `USAGE_LIMIT_REACHED`가 있음 |
| 견적 추출(T-16) | 견적번호, 납기 일수·기준·원문, 최소 주문량, 가격·결제 조건 없음 | 선택 필드로 제공 |
| 필드 확인 상태(T-16) | 미확인은 `UNKNOWN` | `UNVERIFIED`. 담당자가 확인한 `BUYER_CONFIRMED`도 있음 |
| 비교 포함 여부(T-17) | `INCLUDED`, `REFERENCE_ONLY` | `EXCLUDED`, `NO_REPLY`, `HOLD`도 있음 |
| 납기 종류(T-17) | `DELIVERY_DATE`, `UNKNOWN` | `FIXED_DATE`, `LEAD_DAYS`, `UNKNOWN` |
| 비교표(T-17) | 최소 주문량, 가격·결제 조건 없음 | 선택 필드로 제공 |
| 목표 범위(T-29) | 납기 근거 `LEAD_TIME` 없음 | 근거 종류에 포함 |
| 최종 검토 설명(T-21) | 최종 금액, 단가, 예상 입고일만 숫자로 허용 | 수치와 날짜를 비교표와 대조 |
| 그래프(T-25) | 품목 노드 한 종류를 조건 하나로 찾는 형태만 처리 | 읽기 Cypher |
| 로컬 전용 오류 | `LOCAL_SNAPSHOT_EXISTS`, `ALREADY_SETTLED` | 없음 |

도구 명세에는 아래 배열의 세부 필드가 없다. T-02·08은 도구가 호출하는 어댑터 API, T-05·22는 같은 자료를 보여 주는 사용자 API의 이름을 따른다. 도구 명세에 적히기 전까지 확정된 계약으로 보지 않는다.

| 도구 | 따른 API | 남은 차이 |
| --- | --- | --- |
| T-02 `items` | A-01 | `packageRule`은 명세에 형식이 없어 항상 `null` |
| T-05 `lines` | U-021 구매 담당자 응답의 `erpItemCode` | 다른 필드는 U-021과 맞추지 않음 |
| T-08 `records` | A-06 | `leadTimeDays`와 `appliedAt`은 고정값 |
| T-22 `targets`, `excluded` | U-095 | 더미 견적은 납기를 날짜로만 적어 `leadTimeDays`는 항상 `null` |

## 제품 연결과 협업

[실제 클라이언트](../src/venfit_agent/clients/backend.py)는 서비스에서 검증한 실행 범위와 `TOOL_API_URL`, `TOOL_API_TOKEN_FILE`을 사용한다. 토큰은 요청마다 다시 읽는다. 로컬 채팅의 모의 인증은 실제 8081 포트에 사용할 수 없다. 실제 서비스 인증과 최종 인가, PR 없는 브리핑(T-06)과 세션 검색(T-23)의 `X-Pr-Id` 헤더, `failedSources` 허용값과 동일 업체 평가 재저장 정책을 백엔드와 확인한다. 더미는 `X-Pr-Id`가 없으면 404를 반환한다. 409 `LOCAL_SNAPSHOT_EXISTS`(T-13 재저장)와 `ALREADY_SETTLED`(T-33 재정산)는 API 명세에 없는 로컬 전용 코드이므로 에이전트가 이 코드로 분기하지 않는다.

AWS 전환 시 인증된 공용 Phoenix의 실험 API와 추적 수집 주소를 함께 구성하고, 원문 차단과 실제 사용량을 다시 검증한다. 개인 기록은 자동으로 업로드하지 않는다.

[협업 순서](../AGENTS.md#github-협업-순서)에 따라 이슈와 연결된 기능 브랜치에서 작업하고 `python scripts/check.py`와 `git diff --check`를 실행한다. PR에 직접 검증한 API, 채팅 연결 범위, 실모델 사용 여부와 재현 명령을 구분해 적는다. 같은 커밋을 다른 PC에서 확인한 결과와 자동 검사 결과를 구분한다. 필수 자동 검사 통과, 리뷰 코멘트 해결과 리뷰어 승인 후에만 병합한다.
