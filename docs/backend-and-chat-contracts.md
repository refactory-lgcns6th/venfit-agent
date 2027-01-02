# 구매 담당자 채팅과 백엔드 연동 규격

벤핏 API 명세 v0.6(2026-12-23)의 공통 규칙, 사용자 API(U), 에이전트 실행 API(R), 에이전트 도구 API(T)를 기준으로 한다. [공통 실행 모듈 #8](https://github.com/refactory-lgcns6th/venfit-agent/issues/8)에 적힌 v0.5 이후 R-01에 실행 ID가 추가되고 서비스 인증으로 바뀌었다. [계약 검사](../tests/test_chat_api.py)에서는 R-01과 모의 T-06으로 브리핑을 검증한다. 실제 서비스 연결과 운영 환경 검증은 별도다.

## 채팅 한 턴

1. 화면은 U-001로 역할에 맞는 대화(`REQUESTER` 또는 `BUYER`)를 연다. U-002 `POST /api/v1/chat/sessions/{conversationId}/messages`에 `clientMessageId`와 `text`를 보내고 `Idempotency-Key`에 같은 메시지 ID를 넣는다.
2. Spring Boot가 사용자와 대화 권한을 확인하고 턴마다 실행을 만든다(`start_kind=CHAT_TURN`, `event_id=turnId`). R-01에는 이 실행의 `taskRunId`를 전달한다. FastAPI는 서비스 인증과 실행 범위를 확인한 뒤 해당 채널의 오케스트레이터를 호출한다. 문장에 적힌 권한이나 식별자는 권한 판단의 근거로 쓰지 않는다.
3. AI는 U-002와 같은 SSE(`text/event-stream`)로 응답한다. `turn.started`에서 턴 ID를 알리고, 의도와 도구 호출 가능 여부는 `intent`, 답변 조각은 `message.delta`, 종료는 `turn.completed`로 전달한다. 대상 선택은 `target.choice`, 버튼 안내는 `action.suggested`를 쓴다. 일반 질문에는 업무 도구를 호출하지 않는다.

## 백엔드가 호출하는 실행 API

| ID · 메서드와 경로 | 요청 본문 필드 | 인증과 결과 |
| --- | --- | --- |
| R-01 `POST /agent/v1/chat` | `taskRunId`, `conversationId`, `turnId`, `channel`, `text`, `purchaseRequestId?`, `draftVersionNo?`, `purchaseRequestLineId?` | 서비스 계정 토큰. 채팅 응답을 SSE로 전달. 요청자 대화에 연결된 초안이 있으면 구매요청 ID와 버전을, 구매 담당자의 품목별 대화면 구매요청 ID와 품목행 ID를 함께 받음. 짝이 맞지 않으면 422, 실행 범위와 다르면 403으로 거절. `purchaseRequestLineId`는 refactory-lgcns6th/venfit-backend#295에서 합의함 |
| R-02 `POST /agent/v1/runs` | `taskRunId`, `task`, `purchaseRequestId`, `purchaseRequestLineId`, `input`, `resume` | 서비스 계정 토큰. 업무별 입력으로 실행 시작 또는 재개. 202와 `taskRunId` 반환 |
| R-03 `POST /agent/v1/runs/{taskRunId}/stop` | `reason` | 서비스 계정 토큰. 담당자 보류 시 중단 사유는 `BUYER_HOLD`. 202와 `taskRunId` 반환 |
| R-04 `POST /agent/v1/quotes/extract` | `taskRunId`, `purchaseRequestId`, `purchaseRequestLineId`, `mailBody`, `markdown`, `itemName`, `itemCode`, `specs` | 서비스 계정 토큰. 메일과 PDF별 값, 원문 문구, 위치와 품목 일치 여부 반환 |

현재 [채팅 경로](../src/venfit_agent/chat.py)는 잘못된 입력을 422로, 확인된 실행 범위와 다른 요청을 403으로 거부한다. 제품 서버는 [호출자 검증](../src/venfit_agent/service.py)에서 클러스터 공개 키로 서비스 토큰의 서명·발급자·대상·만료·`sub`를 확인한다. 기준값은 `CALLER_TOKEN_ISSUER`, `CALLER_TOKEN_AUDIENCE`, `CALLER_ALLOWED_SUBJECT`로 받는다. 토큰이 없거나 틀리면 401, 공개 키를 받지 못하거나 설정이 없으면 503을 반환한다. 서버 간 시계 차이는 30초까지 허용한다. 토큰이 맞으면 R-01의 값을 그대로 실행 범위로 쓴다. 고객사와 직원 번호는 받지 않으며 도구 호출의 `X-Stage`는 `CHAT`이다. 요청자 채팅만 실행하고, 조회 도구는 T-05와 T-23을, 초안 저장은 T-03과 T-38을, ERP 품목 조회는 T-02를 연결했다. 구매 담당자 채팅과 모델 설정이 없는 서버는 503을 반환한다. 모의 실행은 [로컬 앱](../tests/local_chat.py)에서만 제공한다. 로컬 의도명과 추적 ID는 테스트용이다. `turn.completed`는 응답 종료를 뜻하며 업무 성공을 보장하지 않는다.

R-01은 SSE를 열기 전에 [현재 도구 권한](agent-roles-and-boundaries.md#도구-호출-권한-검사)을 확인한다. 허용된 조회 후보가 모두 거부되면 403, 정책을 확인할 수 없으면 503을 반환한다. 오류 응답의 `error.traceId`는 `X-Trace-Id`와 같다. `intent.toolInvocationAllowed`는 시작 역할의 모델에 노출할 수 있는 도구가 있는지 나타낸다. 스트림을 연 뒤 권한이 철회되면 도구 결과를 숨기고 중단 안내와 `turn.completed`를 보낸다.

요청자 채팅은 `turn.started`를 보낸 뒤 [의도를 분류](../src/venfit_agent/intent.py)하고 [정해진 경로](../src/venfit_agent/requester.py)로 실행한다.

- 의도를 분류하는 모델도 부르기 전에 권한을 확인한다. 일반 질문도 같다.
- `intent`는 의도마다 하나씩 보낸다. 분류하지 못하면 보내지 않고 실패를 안내한다.
- 답변은 경로가 끝나는 대로 `message.delta`로 보내고, 두 번째부터 앞에 빈 줄을 넣는다. 한 경로가 실패하면 그 부분만 실패로 안내하고 나머지 답변은 보낸다.
- 품목이 없는 초안에서 새로 요청하면 [요청 접수](../src/venfit_agent/intake.py)가 T-03으로 저장한다. 모델은 품목만 뽑고, 원문 대조와 저장은 코드가 한다. 원문에서 확인하지 못한 값과 "약", "쯤"이 바로 붙은 값은 비우고 `missingFields`에 넣는다. 저장 결과를 알리는 글 뒤에 `draft.updated`를 보내고, 물을 항목이 있는 행마다 `clarification`을 보낸다. 품목행 ID는 T-38로 읽는다.
- 품목이 있는 초안에서 고치거나 더 사 달라고 말하면 T-38로 초안을 읽어 모델에 함께 준다. 모델은 고칠 품목의 번호와 이번에 말한 값만 뽑고, 코드가 원문과 대조해 그 값만 T-03으로 보낸다. `null`로 보낸 값은 백엔드가 지킨다.
  - 어느 품목인지 하나로 정하지 못하거나 읽은 초안의 버전이 `draftVersionNo`와 다르면 저장하지 않고 되묻는다.
  - 어림잡은 값과 "10개 더", "10mm 늘려 줘", "일주일 늦춰 줘"처럼 지금 값에서 옮기는 말은 저장하지 않고, 바꾸지 않은 항목으로 알린다. 수량을 늘리거나 줄이는 말이면 함께 말한 규격과 날짜도 그 품목에 저장하지 않는다.
  - 품목명을 바꾸면 백엔드가 이전 규격·수량·단위를 `needsReconfirm`에 넣는다. `clarification`의 `fields`에는 `missingFields`와 함께 담는다. 같은 값을 그대로 쓰겠다는 확인은 T-03으로 저장할 수 없다. 수량, 단위, 희망 입고일은 초안의 고치기를 안내한다. 규격은 지우는 방법도 없어, 이전 규격이 필요 없거나 그대로 쓰려면 새 품목으로 추가한 뒤 기존 품목을 삭제하도록 안내한다.
  - 품목 삭제와 초안 취소·등록은 초안의 버튼을 안내한다.
- 저장한 뒤 품목코드가 없거나 다시 확인해야 하는 품목행은 T-02로 찾아 `clarification` 뒤에 `item.choice`를 행마다 보낸다. 후보가 한 건(`SINGLE`)이어도 에이전트가 고르지 않는다. 품목명이나 규격을 더 물어야 하는 행과 미등록으로 표시한 행은 찾지 않는다. 고른 뒤 규격이 바뀌면 백엔드가 품목코드를 지우기 때문이다. 수량, 단위, 희망 입고일은 기다리지 않는다.
  - 품목명으로 찾은 후보 중 말한 규격이 적힌 것만 보낸다. 규격이 모두 적힌 후보가 없으면 표기가 다를 수 있으므로 찾은 후보를 모두 보낸다. 한 행에 최대 20건을 보내고, 뺀 후보가 있으면 글로 알린다. 영문과 숫자로만 된 품목명은 결과가 없으면 품목코드로 한 번 더 찾는다.
  - 고른 품목의 수량이나 단위만 바뀌면 고른 품목코드로 찾아 다시 보낸다.
  - 품목을 다시 찾아 달라고 하면 저장하지 않고 찾는다. `item.choice`에는 초안 ID가 없으므로 지금 버전의 `draft.updated`를 먼저 보낸다. 이때는 규격이 적혀 있지 않은 후보도 모두 보낸다.
  - 보낼 후보가 한 건이고 수량과 단위가 있으면 T-27로 ERP 주문 수량을 물어 답변 글에 환산 근거와 함께 적는다. 저장하지 않으며, 품목을 고를 때 백엔드가 다시 계산한다. `CONVERSION_UNKNOWN`이면 ERP 주문 단위로 전체 수량을 다시 묻고, 그 밖의 실패는 확인하지 못했다고 알린다. 환산이 끝나면 T-38로 초안 버전을 다시 확인하고, 바뀌었거나 확인하지 못하면 수량을 적지 않고 다시 찾도록 안내한다. 포장당 수량(`manualConversion`)은 보내지 않는다. 초안이 2박스일 때 "박스당 10개"라고 하면 전체 수량으로 저장하지 않고 다시 묻는다.
  - 읽기, 저장, 조회, 환산을 합쳐 도구를 한 번에 최대 12회 부른다. 품목을 모두 찾은 뒤 남은 횟수로 환산한다. 횟수가 모자라 찾지 못한 행은 `LOOKUP_FAILED`로 보내고, 환산하지 못한 행과 함께 이유를 글로 알린다.
  - T-02의 403은 `FORBIDDEN`, 그 밖의 실패와 형식이 맞지 않는 응답은 `LOOKUP_FAILED`로 보낸다. T-02의 404, T-27과 초안 확인의 403·404는 `PERMISSION_DENIED`로 중단하고 앞서 찾은 후보도 보내지 않는다. 이미 저장한 초안은 남는다. `NONE`은 조회에 성공했고 후보가 없을 때만 보낸다.
- T-03은 한 번만 부른다. 5xx나 연결 오류면 저장했을 수도 있으므로 저장됐는지 확인하지 못했다고 안내한다. 삭제한 품목의 `lineNo`는 다시 쓸 수 없고 T-38에도 보이지 않으므로, 새 품목의 번호가 이 이유로 거절됐을 때만 뒤 번호로 다시 보낸다.
- 연결된 초안이 없으면 답변 끝에 이번 말을 저장하지 않았다는 안내를 코드가 붙인다.
- 되묻는 답변 바로 뒤에 `target.choice`나 `scope.consent.required`를 보낸다. 형식은 refactory-lgcns6th/venfit-backend#296에서 정했고, 후보는 T-05에서 받은 행을 그대로 보낸다. `scope.consent.required`는 한 턴에 한 번만 보낸다.
- 상태 질문은 [T-05](../src/venfit_agent/tools/lookup.py)로 조회한다. 경로와 `X-Pr-Id`는 연결된 초안 ID, `X-Stage`는 `CHAT`이다. `TOOL_API_URL`이나 `TOOL_API_TOKEN_FILE`을 쓸 수 없으면 채팅을 받지 않고 503을 반환한다.
- 지난 대화는 T-23으로 찾아 답변 글에 목록으로 보여 준다. 대화를 여는 버튼에 쓸 이벤트는 명세에 없어 보내지 않는다.
- `draftVersionNo`가 1이면 아직 저장하지 않은 빈 초안으로 보고 초안이 없는 것으로 분류한다. 백엔드가 말을 전달하기 전에 빈 초안을 버전 1로 만들기 때문이다.

R-05 `POST /convert`는 에이전트가 아니라 [PDF 변환 서버](../src/venfit_agent/converter.py)가 받는다. PDF 원본(`application/pdf`)을 보내면 `{markdown, scanned}`를 반환한다. 서비스 계정 토큰을 확인하고, 변환 중이면 바로 503, 읽을 수 없거나 한도를 넘은 PDF는 422로 거절하고 이유를 `error.message`에 적는다.

[작업 실행 경로](../src/venfit_agent/runs.py)는 R-02를 받으면 작업이 끝나기 전에 202를 반환하고, 같은 프로세스에서 실행한 뒤 T-34로 결과를 알린다. 지금은 `VENDOR_RECOMMEND`(T-28, T-07), `RFQ_DRAFT`(T-35, T-14), `REMINDER_DRAFT`(T-35, T-14), `NOTICE_DRAFT`(T-35, T-14), `QUOTE_COMPARE`(T-17), `REINQUIRY_DRAFT`(T-35, T-14), `NEGO_TARGET`(T-17, T-29, T-18), `NEGOTIATION_DRAFT`(T-36, T-37, T-35, T-17, T-14), `LEGAL_REVIEW`(T-36, T-37, T-17, T-19, T-20), `FINAL_REVIEW`(T-17, T-21)를 실행하며 나머지 작업은 422로 거절한다.

- **중복:** 같은 `taskRunId`를 다시 받으면 실행 중이거나 끝난 업무를 다시 시작하지 않는다. 기록은 프로세스 메모리에만 있어 다른 파드나 재시작 뒤에는 막지 못한다.
- **재개:** 체크포인트가 없어 실행 중이 아닌 작업의 `resume=true`는 `409 NOT_RESUMABLE`로 거절한다.
- **종료 보고:** 성공은 `DONE`, 실패는 `FAILED`와 백엔드 오류 코드를 보낸다. 하네스가 정책·형식 위반으로 멈춘 실행은 `STOPPED`와 그 사유를 보낸다. 연결 오류와 5xx는 약 30초에 걸쳐 최대 5회 보낸다. 그래도 실패한 작업은 같은 요청이 다시 오면 처음부터 다시 실행한다. 백엔드는 202를 받지 못한 요청만 다시 보내므로, 이미 접수된 작업은 `RUNNING`으로 남을 수 있다. 서버를 종료하면 10초까지 기다리고, 끝내지 못한 작업은 `FAILED`(`SERVER_SHUTDOWN`)로 알린다.
- **도구 헤더:** `X-Pr-Id`는 R-02의 `purchaseRequestId`, `X-Stage`는 작업 이름으로 정한다. 업체 추천은 `RECOMMEND`, 견적요청 초안과 통지 초안은 `RFQ`, 견적 비교와 협상 목표 제안, 협상 메일 초안, 법률 검토는 `COMPARE`, 재문의 초안과 독촉 초안은 `REPLY`, 최종 검토는 `ERP_TRANSFER`다.
- **업체 추천:** [추천 실행](../src/venfit_agent/tools/recommendation.py)은 아래 순서로 평가하고 T-13으로 저장한다. 1~4의 업체 조회와 규격 대조는 [후보 업체 선정](../src/venfit_agent/tools/candidates.py)에 있다.
  1. 평가 조건(T-28)을 읽고 [품목 찾기](../src/venfit_agent/tools/item_search.py)를 실행한다. 모델이 품목명(R-02의 `itemName`)을 여러 검색어로 늘리고, T-07이 찾은 상품에서 같은 품목만 고른다. 검색어는 품목명을 합쳐 7개까지 보내고, 상품은 60개씩 나눠 묻는다. 모델에는 품목명과 상품명만 보낸다.
  2. 영업 중이고 같은 품목의 상품이 있는 업체만 ERP 거래 상태(T-08)를 조회한다. 조회에 실패하거나 15초 안에 답이 없으면 그 업체만 한 번 더 조회한다.
  3. 거래할 수 있는 업체의 [규격 이름을 잇고](../src/venfit_agent/tools/spec_link.py) [값을 비교해](../src/venfit_agent/tools/spec_match.py) 판정한다. 코드가 정하지 못한 값만 모델에 물으며, 요청 규격과 상품의 규격 이름·값만 보낸다.
  4. 근거의 적용 모델과 근거 번호를 T-09로 확인한다. 업체 자료에 없는 근거로 한 판정은 미확인(`NO_RESULT`)으로 바꾼다.
  5. T-07이 찾은 업체를 모두 저장한다. 필수 조건이 모두 맞은 업체만 `RECOMMENDABLE`이고 나머지는 `EXCLUDED`다. 필수 조건이 맞아도 추천 이유로 보낼 근거가 없으면 `NOT_RECOMMENDED`다. 제외 사유는 백엔드가 정한다. 규격이 아닌 조건은 [판정 코드](../src/venfit_agent/tools/vendor_judge.py)가 아직 평가하지 않아 `NOT_TRIED`로 저장한다.
- **업체 추천의 순위와 미정 항목:** [순위](../src/venfit_agent/tools/ranking.py)는 이름이 확실한 규격으로 맞은 업체가 먼저고, 같으면 T-07의 순서다. 팀에서 기준을 정할 때까지 쓰는 임시 순서다. `itemMatch.matches[]`는 형식이 정해지지 않아 판정에 쓴 상품의 `itemId`와 `rawName`을 담는다. ERP에 묻지 않은 업체의 `erpTradingStatus`는 필수 값이라 `LOOKUP_FAILED`로 보낸다.
- **업체 추천의 종료:** 저장할 업체가 없거나 모두 저장하면 `DONE`이다. 모델, 임베딩, 조회 가운데 하나라도 실패하거나 응답 형식이 틀리면 아무 업체도 저장하지 않고 그 사유와 함께 `FAILED`로 끝낸다. 저장이 중간에 실패하면 먼저 저장한 업체는 남고 `FAILED`가 된다. 하네스가 멈춘 경우도 `STOPPED`가 아니라 `FAILED`다. 모델이 60초 안에 답하지 않으면 사유는 `TIME_LIMIT`이다. 그래프(T-25)가 답하지 않은 규격은 실패가 아니라 `GRAPH_UNAVAILABLE`로 저장한다.
- **대화 모델:** [모델 코드](../src/venfit_agent/harness/model.py)의 `chat_model()`이 `LLM_PROVIDER`로 환경을 나눈다. 모델은 두 환경 모두 `LLM_MODEL_DEFAULT`에서 읽는다. 시간 제한은 작업마다 정한다. 요청이 몰리거나(429) 서버 오류(408·5xx)가 나거나 연결이 끊기면 하네스가 간격을 늘려 두 번까지 다시 부르고, 재시도까지 더한 시간도 그 제한을 넘지 않는다. 서버가 `retry-after`로 더 긴 시간을 알려 주면 그만큼 기다리고, 남은 시간을 넘으면 바로 끝낸다. `x-should-retry`가 있으면 상태 코드보다 먼저 따른다. 월 사용 한도에 닿은 429와 다른 오류는 다시 부르지 않는다(SYS-10).
  - `anthropic`(노트북): `ANTHROPIC_API_KEY`로 Anthropic API를 부른다.
  - `bedrock`(AWS): 서울 리전의 Bedrock을 `Converse`로 부른다. 권한은 파드 역할로 받는다. `LLM_MODEL_DEFAULT`에는 인프라가 만든 Haiku 5.5 애플리케이션 추론 프로필 ARN(`bedrock_app_profile_arns`)을 넣는다. ARN만으로는 모델을 알 수 없어 모델 이름은 코드의 `BEDROCK_MODEL`에 적어 두었다. 다른 모델의 ARN을 넣으려면 이 값도 바꾼다.
  - 값이 비었거나 `LLM_PROVIDER`가 다른 값이면 모델을 부르지 않는다. 채팅(R-01)과 견적 추출(R-04)은 503으로 답하고, 작업(R-02)은 `FAILED`(`LocalModelConfigError`)로 끝난다.
- **업체 추천의 임베딩:** [임베딩 코드](../src/venfit_agent/tools/embedding.py)가 `LLM_PROVIDER`로 환경을 나눈다. T-07에 함께 보내는 모델 ID는 두 환경 모두 `TERM_EMBEDDING_MODEL_ID`에서 읽고, 없으면 조회 전에 `FAILED`(`EMBEDDING_MODEL_MISSING`)로 끝낸다.
  - `anthropic`(노트북): 글자 두 개씩의 겹침으로 만든 1024차원 가짜 벡터를 쓴다. AWS 계정과 비용이 필요 없다. 글자가 비슷한 글끼리만 가깝고 뜻은 알지 못하므로, 상품의 규격 이름이 10개를 넘을 때 모델에 물어볼 가까운 이름 10개가 AWS와 다를 수 있다.
  - `bedrock`(AWS): 서울 리전의 Titan Text Embeddings V2를 `InvokeModel`로 부른다. 글마다 한 번씩, 동시에 10개까지 부르고 일시 오류는 두 번까지 다시 시도한다. 그래도 실패하면 오류 이름을 사유로 `FAILED`가 된다.
  - 비었거나 다른 값: 가짜 벡터로 넘어가지 않고 조회 전에 `FAILED`(`LocalModelConfigError`)로 끝낸다.
- **견적요청 초안:** [작성 코드](../src/venfit_agent/tools/rfq_mail.py)는 업체마다 견적요청을 조회해 초안을 하나씩 저장한다. 한 업체가 실패해도 나머지 초안은 저장하고, 작업은 `FAILED`와 업체별 사유로 끝낸다. 실패가 모두 같은 이유의 중단이면 `STOPPED`로 끝낸다. 메일 작성 제한 시간 110초는 업체마다 모델을 부를 차례가 온 뒤부터 센다. 모델은 동시에 3개까지 부르므로 업체가 많으면 작업 전체는 더 걸릴 수 있다. T-35는 모의 응답으로만 확인했다(refactory-lgcns6th/venfit-backend#204).
- **독촉·통지 초안:** [작성 코드](../src/venfit_agent/tools/followup_mail.py)는 견적요청 초안과 같은 방식으로 업체마다 조회하고 저장하며, 실패와 제한 시간도 똑같이 처리한다. 모델은 제목, 인사말, 맺음말만 쓴다.
  - **독촉(`REMINDER_DRAFT`):** 코드가 품목, 수량, 그 업체의 회신 기한을 적는다. 기한이 지났으면 모델을 부르지 않고 그 업체만 실패로 끝낸다. 독촉할 업체와 횟수는 백엔드가 정한다.
  - **통지(`NOTICE_DRAFT`):** 코드가 품목, 수량, 담당자가 입력한 사유를 적는다. 사유는 고치지 않고 본문에 넣으며 모델에는 보내지 않는다.
  - 모의 응답으로만 확인했다.
- **재문의 초안:** [작성 코드](../src/venfit_agent/tools/reinquiry_mail.py)는 담당자가 고른 항목만 묻는다. 모델은 제목, 인사말, 맺음말만 쓰고 품목, 수량, 물을 항목은 코드가 적는다. 백엔드가 회신을 앞 견적과 합치지 않으므로 전체 견적서를 다시 요청한다. 모델이 110초 안에 쓰지 못하면 `STOPPED`(`TIME_LIMIT`)로 끝낸다. T-14 저장은 다시 보내지 않는다.
- **협상 목표 제안:** [제안 코드](../src/venfit_agent/tools/negotiation_target.py)는 비교표를 한 번 조회하고, 업체마다 T-29의 범위 안에서 목표 금액을 골라 T-18로 저장한다. 모델은 금액만 고르고, 범위를 두 번 벗어나면 금액을 비운다. 범위가 없거나 최소와 최대가 같으면 모델을 부르지 않는다. 목표 납기는 `LEAD_TIME` 날짜를 옮기되 한국 날짜로 오늘까지인 값은 비운다. 모델에는 금액만 보내고 업체 이름은 보내지 않는다. 비교표가 요청의 `quoteComparisonId`와 다르면 `FAILED`(`REVIEW_VERSION_STALE`)로 끝낸다. T-18은 같은 제안에 기존 판을 돌려주므로 저장 응답이 끊기면 같은 내용을 다시 보낸다. 일부 업체의 실패와 모델 제한 시간은 견적요청 초안과 같게 처리한다. 모의 응답으로만 확인했다.
- **협상 메일 초안:** [작성 코드](../src/venfit_agent/tools/negotiation_mail.py)는 T-36의 초안이 요청한 목표에 연결되어 있고, 그 목표가 T-37의 최신 판이면서 승인됐을 때만 쓴다. 아니면 모델을 부르지 않고 `FAILED`(`TARGET_NOT_APPROVED`)로 끝낸다. 모델은 제목, 인사말, 맺음말만 쓰고 품목, 수량, 희망 금액, 희망 납기는 코드가 적는다. 현재 견적(T-17)이 목표 금액 이하이면 희망 금액을 적지 않는다. 현재 견적을 모르거나 비교에 포함되지 않은 견적(`INCLUDED`가 아님)이면 적는다. 납기만 협의하는 메일이 가격 인하 요청으로 분류되지 않게 하기 위해서다. 다른 업체의 이름과 견적은 모델과 본문에 넣지 않는다. 제한 시간과 T-14 저장은 재문의 초안과 같게 처리한다. T-35, T-36, T-37은 모의 응답으로만 확인했다(refactory-lgcns6th/venfit-backend#204).
- **법률 검토:** [검토 코드](../src/venfit_agent/tools/legal_review.py)는 T-36의 초안이 요청한 버전·해시와 같고 단가 인하를 요청할 때만 검토한다. 아니면 모델을 부르지 않고 `FAILED`(`VERSION_MISMATCH`, `NO_PRICE_CUT_REQUEST`)로 끝낸다.
  - **금액:** 목표 금액은 초안이 근거로 삼은 판(T-37), 현재 금액은 비교에 포함된(`INCLUDED`) 그 업체의 견적(T-17)이다. 값이 없으면 "모름"으로 두고 검토하고, 조회가 실패하면 저장하지 않는다. 다른 업체의 금액은 모델에 보내지 않는다.
  - **검토:** 모델이 쓴 질문으로 T-19를 최대 3번 검색한다. 모델이 매긴 등급의 인용은 코드가 조문과 대조하고, 틀리면 한 번 다시 쓰게 한다. 그래도 틀리거나 조문을 찾지 못하면 `UNDETERMINED`로 저장하고 작업은 `DONE`이다.
  - **종료:** 모델 호출 하나가 110초를 넘기거나 저장 전까지 300초를 넘기면 `STOPPED`(`TIME_LIMIT`), 모델 답의 형식이 틀리면 `STOPPED`(`VALIDATION_FAILED`)다. 300초는 실측값이 아니다. T-20은 같은 검토에 기존 결과를 돌려주므로 응답이 끊기면 같은 내용을 다시 보낸다. 모의 응답으로만 확인했다(T-36, T-37은 refactory-lgcns6th/venfit-backend#204).
- **최종 검토:** [작성 코드](../src/venfit_agent/tools/final_review.py)는 비교표(T-17)를 한 번 조회하고, 비교 대상 업체마다 설명을 써서 T-21로 한 번에 저장한다. 요청한 비교표가 최신이 아니면 모델을 부르지 않고 `FAILED`(`REVIEW_VERSION_STALE`)로 끝낸다.
  - **대상:** 비교에 포함되고(`INCLUDED`) 품목이 일치하며 금액과 도착 예정일이 있는 업체다. 대상이 없으면 설명 없이 T-21만 부른다.
  - **설명:** 최저 금액인지, 가장 빨리 도착하는지, 희망 입고일을 지키는지는 코드가 계산한다. 모델은 이 사실만 받아 문장을 쓰고, 금액과 도착 예정일은 코드가 앞에 적는다. 숫자나 순위를 쓰면 한 번 다시 쓰게 한다. 순위는 백엔드가 정하고 에이전트에 주지 않는다.
  - **종료:** 일부 업체의 설명만 실패하면 나머지는 저장하고 `FAILED`와 업체별 사유로 끝낸다. 모두 실패하면 저장하지 않는다. T-21은 같은 내용에 같은 검토판을 돌려주므로 응답이 끊기면 다시 보낸다.
  - 모의 응답으로만 확인했다. 백엔드는 아직 이 작업을 시작하지 않는다.
- **설정:** `TOOL_API_URL`이나 `TOOL_API_TOKEN_FILE`을 쓸 수 없으면 작업을 받지 않고 503을 반환한다.

R-03과 중단한 실행의 재개는 후속 구현 범위다.

[견적 항목 추출 경로](../src/venfit_agent/quotes.py)는 백엔드의 `QUOTE_EXTRACT`가 부르는 R-04다. 값만 뽑아 응답하고 저장과 원문 대조는 백엔드가 한다.

- **요청 품목:** 여러 행 중 어느 행을 읽을지 고르는 데만 쓴다. 행이 불명확하거나 같은 품목이 여러 행이면 품목·수량·단가·금액을 비운다. 합계에 다른 품목이 들어 있으면 최종 금액을 비운다.
- **품목 일치:** `itemMatched`와 `itemMatchReason`은 원문별로 준다. 품목을 언급하지 않은 원문은 `null`이다.
- **실패:** 입력 오류는 422, 모델 오류·형식 오류·110초 초과·모델 설정 누락은 503이다. 백엔드는 503만 다시 시도한다.
- **후속 범위:** 사용량 기록(T-24·T-33)과 AWS용 모델 설정은 아직 없다.

## 구매 담당자 조회 도구

구매 담당자 오케스트레이터가 Spring Boot에 직접 요청할 수 있는 도구는 아래 7개다. 모두 행위 등급 0이며 메서드는 GET, 경로 앞에는 `/tools/v1`이 붙는다.

| ID · 도구명 | 경로 | 조회 범위와 처리 기준 |
| --- | --- | --- |
| T-05 `pr.status.get` | `/purchase-requests/{purchaseRequestId}/status` | 구매요청 상태와 품목행별 진행 단계·기준 시각을 확인한다. 후보가 여러 건이면 허용된 후보만 제시한다. |
| T-06 `briefing.get` | `/briefing` | U-030과 같은 `groups`, `asOf`, `meta`를 받는다. `meta.partial`과 `meta.failedSources`를 보존한다. |
| T-08 `erp.trade-history` | `/erp/suppliers/{businessRegNo}/transactions` | `itemCode`, `from`, `to`로 과거 거래를 조회한다. 거래 가능 상태와 실적 조회 결과를 구분한다. |
| T-09 `vendor.meta.get` | `/vendors/{vendorId}/meta` | `metaCodes`와 해당 모델·사업장 범위로 업체 정보를 조회한다. 유효기간과 `evidenceRefs`를 확인한다. |
| T-23 `session.search` | `/sessions` | U-003과 같은 검색 조건과 결과를 쓴다. 품목코드·PR 번호는 일치, 품목명은 포함으로 검색하고 조건을 모두 만족하는 대화만 반환한다. |
| T-26 `work-records.list` | `/purchase-request-lines/{purchaseRequestLineId}/work-records` | 품목행의 단계·보류 여부와 기록을 조회한다. 함께 반환된 PR 전체 기록과 구분한다. |
| T-28 `recommendation.get` | `/purchase-request-lines/{purchaseRequestLineId}/recommendation` | 저장된 추천 결과를 U-040과 같은 형식으로 조회한다. `evalRunId` 생략 시 최신 결과를 쓴다. 저장은 업체 추천 에이전트만 할 수 있다. |

- 도구 호출과 R-01~R-04는 호출 대상을 지정한 Kubernetes ServiceAccount 단기 토큰을 쓴다. 사용자 토큰은 AI로 전달하지 않는다. 도구 공통 헤더는 `X-Agent-Id`, `X-Run-Id`(백엔드의 `taskRunId`), `X-Pr-Id`, `X-Stage`이며 필요 시 `X-Pr-Line-Id`를 추가한다. 백엔드는 실행 상태, 최초 실행자의 현재 권한, 대상과 호출 주체, 업무 단계를 다시 확인한다.
- 하네스가 도구와 인자를 검사하고 백엔드가 현재 권한을 다시 확인한다. 권한 밖이거나 권한을 확인할 수 없는 대상은 `404 NOT_FOUND`로 처리하고 후보와 건수에서 제외한다. 요청과 다른 품목행·업체·버전의 결과를 쓰지 않는다.
- 추가 추천·근거 보완, 견적·회신·비교, 협상, 최종 검토는 [담당 에이전트와 워크플로](agent-roles-and-boundaries.md#요청은-어디로-가는가)에 위임한다. 확인한 대상과 필요한 버전만 전달하고 위임으로 권한을 넓히지 않는다.

## 사용자 확인과 외부 실행

화면에서 사용자가 누른 버튼에 따라 **Spring Boot가 실행**한다. 채팅이나 모델 출력은 승인으로 인정하지 않는다.

| 작업 | 에이전트의 준비 범위 | 백엔드의 실행 조건 |
| --- | --- | --- |
| 구매요청 등록 | 요청 접수가 초안 저장(T-03) | 요청자가 등록(U-017)하면 확인한 초안 버전과 모든 품목행을 대조한 뒤 ERP에 등록 |
| 메일 발송 | 견적·협상이 메일 초안 저장(T-14) | 담당자 승인(U-054) 후 발송 직전 권한·내용 해시·수신자·보류·회신 여부와 남은 발송 횟수를 확인 |
| ERP 견적 전송 | ERP 전송 준비 워크플로가 최종 검토판(T-21)과 전송 묶음(T-22) 작성 | 최초 선정과 전송 승인(U-096), 선정 뒤 전송 승인(U-131)을 구분한다. 업체 선정 결과는 ERP로 보내지 않는다. |

- 사용자가 보류를 요청하면 대상과 범위만 안내한다. 품목행(U-121) 또는 PR 전체(U-123) 보류 버튼을 눌러야 적용한다. 재개 전에는 이미 승인한 메일·ERP 전송도 실행하지 않는다.
- 품목행 재개(U-122) 시 권한·상태·승인·대상 버전을 다시 확인하고 누적 호출·발송 횟수를 유지한다. PR 전체 재개(U-124) 시 따로 보류한 행은 계속 보류한다.
- 외부 실행은 `Idempotency-Key`가 필요하다. 같은 키·같은 내용은 기존 결과를 반환하고 다른 내용은 `409 IDEMPOTENCY_CONFLICT`로 거부한다. 승인본과 실제 내용이 다르면 `409 VERSION_MISMATCH`로 중단하고 재승인을 받는다.
- 응답이 유실되면 원 요청 키로 결과를 대조한다. 실행 ID를 받았다면 U-116 `GET /api/v1/operations/{operationId}`로 상태를 조회한다. `UNKNOWN` 상태에서는 재전송하지 않는다. `NOT_PROCESSED`가 확인된 건만 재실행한다.

## 세션과 실패 처리

- 대화의 LangGraph `thread_id`는 `conversation_id`다. 대화 없이 시작한 업무는 `task_run_id`를 쓴다. 브리핑 첫 화면에는 품목행이 없다. 품목 세션은 고객사 안에서 ERP PR 번호와 행 번호로 만든 `session_key`를 기준으로 중복을 막는다.
- DB v5.6의 `chat_message.turn_id`로 질문과 답변을 묶고, `task_run.trace_id`와 응답의 `X-Trace-Id`로 한 실행을 추적한다. 백엔드가 요청 헤더 `X-Trace-Id`(소문자 16진수 32자리)로 보낸 번호를 응답·오류·로그에 그대로 쓰고, 없거나 형식이 다르면 새로 만든다. 토큰·단가를 로그에 남기지 않는다.
- 정상 조회 결과가 비었을 때만 ‘없음’으로 표시한다. 일부 실패하면 확인된 값과 실패한 범위를 함께 표시한다. 마지막 정상값을 쓰면 그 시점과 갱신 실패를 밝힌다.
- [배포 정책의 agent-to-db](https://github.com/refactory-lgcns6th/venfit-deploy/blob/45a81d20b4805d1e2d427b9f24587fb1a67380eb/platform/overlays/customer-a/network-policies.yaml#L174-L188)는 에이전트 파드의 Aurora 연결을 허용한다. PostgresSaver 전용 계정의 범위는 체크포인트 스키마로 한정한다. 장기 업무 상태는 백엔드에서 다시 조회한다.

## 실제 연동 전 확인할 사항

- 배포 환경에서 실제 발급자의 서비스 토큰과 공개 키로 R-01 인증을 시험한다.
- `purchaseRequestId`가 없는 R-02는 422로 거절한다. 백엔드가 이 값을 보내기 전에는 `AGENT_RUNS_ENABLED`를 켜지 않는다.
- uvicorn은 열린 요청이 끝난 뒤에 작업을 정리한다. R-04는 최대 110초, 채팅 SSE는 답변이 끝날 때까지 열려 있으므로 `--timeout-graceful-shutdown`을 5초로 두어 작업 정리에 25초를 남긴다. 5초 안에 끝나지 않은 R-04는 5xx로 끝나고 백엔드가 다시 요청한다.
- 백엔드의 `AGENT_RUNS_ENABLED`를 켜면 지원하지 않는 작업이 실패로 끝난다. 작업별로 켜는 방법을 정한 뒤 켠다.
- 실행 범위와 `task_run.trace_id` 조회 경로, 특정 PR을 고르기 전 브리핑의 `X-Pr-Id` 처리 방식을 백엔드·인프라 담당과 확인한다.
- 권한 철회, 부분 실패, 오래된 카드와 중복 클릭을 실제 백엔드 응답으로 검증한다. 대화 한 턴을 Phoenix까지 추적하고 파드 재시작 뒤 체크포인트 복구와 업무 테이블 접근 차단을 확인한다.
