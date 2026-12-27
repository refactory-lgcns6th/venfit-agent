# venfit-agent 개발 하네스 구축 계획

개발 하네스는 로컬과 CI에서 같은 명령으로 문서와 코드를 검사한다. 제품에서 모델·도구 호출을 검사하는 실행 하네스는 [공통 실행 모듈 #8](https://github.com/refactory-lgcns6th/venfit-agent/issues/8)에서 구현한다.

## 문서별 책임

| 파일 | 이 문서에만 관리할 내용 | 갱신 시점 |
| --- | --- | --- |
| [README.md](../../README.md) | 팀원용 시작 방법과 실행 가능 범위 | 설치·실행 방법 변경 |
| [AGENTS.md](../../AGENTS.md) | 코딩 에이전트의 작업 순서, 읽을 문서, 변경과 검증 규칙 | 개발 절차 변경 |
| [agent-roles-and-boundaries.md](../agent-roles-and-boundaries.md) | 에이전트별 책임, 위임, 상태·승인 원칙과 설계 출처 | 역할·권한 변경 |
| [backend-and-chat-contracts.md](../backend-and-chat-contracts.md) | 채팅·실행 API, 구매 담당자 조회 도구, 백엔드 실행 조건과 연동 전 확인 사항 | 연동 합의나 규격 변경 |
| [development-checks-and-evaluation.md](../development-checks-and-evaluation.md) | 검사 명령, 실패 해석, 자동 검사와 별도 평가의 범위 | 검사 항목과 인수 기준 변경 |
| [000-development-harness.md](000-development-harness.md) | 하네스 도입 순서와 단계별 완료 조건 | 개발 체계 확장 |
| [001-buyer-orchestrator.md](001-buyer-orchestrator.md) | 첫 기능의 구현 순서와 검수 시나리오 | 구매 담당자 기능 구현·검수 |
| [002-requester-orchestrator.md](002-requester-orchestrator.md) | 요청자 의도별 경로, 구현 순서와 검수 시나리오 | 요청자 기능 구현·검수 |

## 단계별 완료 조건

| 단계 | 작업 | 검증 |
| --- | --- | --- |
| 1. 진입점 정리 | 문서별 책임을 정하고 작업 지침에서 필요한 문서로 연결한다. | 파일명 대소문자와 상대 링크를 검사한다. |
| 2. 로컬 검사 | [검사 명령](../../scripts/check.py)에 Ruff와 pytest를 묶는다. | 키 없이 실행하고, 잘못된 링크와 금지된 import를 넣은 경우 각각 실패하는지 확인한다. |
| 3. CI 연결 | `main` 대상 PR에서 [코드와 PR 양식](../development-checks-and-evaluation.md#pr-자동-검사)을 검사하고 `main` 푸시에서 코드 검사를 반복한다. | 최신 커밋에서 `agent-check`, `pr-rules`, `self-review`가 모두 통과하고 리뷰 코멘트가 모두 해결되고 리뷰어 1명 이상이 승인해야 병합할 수 있다. |
| 4. 공통 실행 검증 | 두 오케스트레이터와 다섯 업무 에이전트에 같은 실행 인터페이스를 적용한다. | 고정 모델과 모의 도구로 [브리핑과 위임](001-buyer-orchestrator.md#공통-실행-모듈에서-먼저-검증할-범위)을 검증한다. |
| 5. 연동·평가 확장 | 백엔드 계약 테스트와 실모델 평가를 분리한다. | 승인 우회, 권한 밖 조회, 근거 없는 수치가 0건인지 확인한다. 품질·비용 기록과 배포 전환 기준을 연결한다. |

## 변경 한 건을 처리하는 방법

1. 관련 기능 ID와 관찰할 결과를 찾는다. 예를 들어 `BRF-01`에서 승인 목록 조회만 실패하면 회신 건수는 남아야 한다.
2. 실패를 재현하는 테스트를 만든다. 도구 응답은 가상 업체·품목으로 작성한다.
3. 필요한 부분만 구현하고 해당 테스트를 다시 돌린다. 계약이 바뀌면 영향받는 서비스와 확인한 내용을 기록한다.
4. 전체 검사 후 변경한 동작, 확인한 범위와 미검증 항목을 PR에 남긴다.

새 구현 계획은 `docs/plans/번호-구현대상.md`로 작성한다. 범위와 제외 항목, 근거 ID, 의존 계약, 구현 순서, 실패 사례와 통과 조건을 포함한다. 구현하면서 바뀐 공통 규칙은 해당 기준 문서에 반영한다.
