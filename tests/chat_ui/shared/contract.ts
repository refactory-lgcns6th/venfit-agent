// 로컬 실험실 전용. 제품 API 계약과 분리한다.

export type Role = 'requester' | 'buyer'

export type User = {
  id: string // VDF 로그인 (M12345, P10031)
  erpUser: string // X-Erp-User 값 (C01/AS/M12345)
  name: string
  role: Role
  dept: string
}

export type Notice = 'reply' | 'wait' | 'check'

export type SessionSummary = {
  sample?: boolean
  revision: number
  canSample?: boolean
  id: string
  title: string
  updatedAt: string // ISO
  notice?: Notice
  noticeText?: string // '회신 2'
  prKey?: string
  recommendation?: { status: 'pending' | 'ready' | 'failed'; count?: number }
  hold?: { reason: string; at: string } | null
  archived?: boolean // 보관함으로 옮긴 세션. 목록에서는 '보관함' 묶음에만 보임
  stage?: { steps: string[]; at: number; completed?: boolean[] } // 구매 진행 단계. at은 끝낸 마지막 단계 번호(-1이면 시작 전)
}

export type Mascot = 'idle' | 'thinking' | 'working' | 'awaiting-approval' | 'completed' | 'needs-review' | 'error'

// 카드 안 버튼. 누르면 POST /api/sessions/:id/act { cardId, action, payload }
export type CardAction = { id: string; label: string; kind?: 'primary' | 'secondary' | 'destructive' }

export type Verdict = 'ok' | 'fail' | 'unknown'

export type Evidence = { title: string; verdict: Verdict; quote?: string; source?: string }

// 대화 속 카드. type별 data 모양이 정해져 있다.
export type Card =
  | { id: string; type: 'kv'; title: string; meta?: string; rows: { label: string; value: string; note?: string; status?: string }[] }
  | {
      id: string
      type: 'erp_item'
      title: string
      meta?: string
      rows: { label: string; value: string; note?: string }[]
      actions: CardAction[]
      done?: { action: string; label: string; by: string; at: string }
    }
  | {
      id: string
      type: 'vendors'
      title: string
      meta?: string
      columns: string[]
      rows: { code: string; name: string; sub?: string; verdict: Verdict; cells: string[]; selectable: boolean; selected: boolean; evidence?: Evidence[]; summary?: string }[]
      actions: CardAction[] // payload: { selected: string[] }
      done?: { action: string; label: string; by: string; at: string }
    }
  | {
      id: string
      type: 'mail'
      title: string // '유니진공 · 메일 초안 v1'
      vendor: string
      to: string
      subject: string
      body: string
      version: number
      kind: 'rfq' | 'reminder' | 'inquiry' | 'negotiation' | 'extension'
      status: 'draft' | 'approved' | 'sent' | 'rejected' | 'cancelled'
      previousApproval?: { version: number; nextVersion?: number }
      actions: CardAction[] // approve / edit(payload: {to, subject, body}) / reject
      done?: { action: string; label: string; by: string; at: string }
    }
  | {
      id: string
      type: 'table'
      title: string
      meta?: string
      columns: string[]
      rows: { cells: string[]; source?: { title: string; lines: string[] } }[]
      notes?: string[]
    }
  | {
      id: string
      type: 'bundle'
      offers?: { code: string; name: string; version: number }[]
      title: string
      meta?: string
      rows: { label: string; value: string; note?: string }[]
      actions: CardAction[]
      done?: { action: string; label: string; by: string; at: string }
    }
  | { id: string; type: 'result'; title: string; tone: 'ok' | 'fail'; rows: { label: string; value: string }[]; note?: string; link?: { label: string; href: string } }
  | { id: string; type: 'human_check'; title: string; rows: { label: string; value: string; danger?: boolean }[]; options: { label: string; desc: string }[]; actions: CardAction[]; done?: { action: string; label: string; by: string; at: string } }
  | { id: string; type: 'legal'; title: string; items: { level: '위험' | '주의' | '판단 불가' | '해당 없음'; article: string; why: string; quote?: string; source: string }[]; note?: string }
  | { id: string; type: 'progress'; title: string; meta?: string; held?: boolean; steps: { label: string; state: 'done' | 'now' | 'todo'; at?: string; note?: string }[] }
  | { id: string; type: 'briefing'; title: string; items: { title: string; sub: string; action: string; send: string }[]; meta?: string }

export type ModelMode = 'mock' | 'anthropic'

// 호출 또는 에이전트 단계 하나. 선택 필드는 예전에 저장한 대화에 없다.
export type CallLog = {
  name: string
  status: string
  agent_id: string
  label?: string
  span_id?: string
  parent_id?: string | null
  ms?: number
  input_tokens?: number | null
  output_tokens?: number | null
  model_id?: string | null
  cost_usd?: number | null
  http_status?: number | null
  error_code?: string | null
}

export type RunLog = {
  mode: ModelMode
  status: string
  reason?: string | null
  roles: string[]
  traceId: string
  phoenix: 'sent' | 'missing' | 'disabled'
  phoenixUrl?: string
  inputTokens: number | null
  outputTokens: number | null
  calls: CallLog[]
  steps?: CallLog[]
  intent?: string
  allowedTools?: string[]
  costUsd?: number | null
  partial: boolean
}

export type ChatMessage = {
  sample?: boolean
  lab?: RunLog
  id: string
  role: 'user' | 'assistant' | 'event' // event: 화면 조작 기록(버튼을 눌러 일어난 일)
  text: string
  cards: Card[]
  next?: { question: string; actions: string[] } // 버튼을 누르면 그 문장을 보냄. 첫 버튼이 추천
  chips?: string[] // 입력창 위 추천 칩, 자동완성 후보
  mascot?: Mascot
  trace?: TraceStep[] // 이 답을 만들며 에이전트가 한 일(도구 호출 순서)
  took?: number // 답을 만드는 데 걸린 시간(ms)
  at: string // ISO
}

export type TraceStep = { text: string; ms: number; state?: 'end' | 'blocked' | 'error' }

export type WorkEventKind = 'registered' | 'recommended' | 'approved' | 'sent' | 'replied'
  | 'held' | 'resumed' | 'compared' | 'handed_off' | 'approval_invalidated' | 'draft_cancelled'

export type WorkEvent = {
  id: string
  kind: WorkEventKind
  at: string
  label: string
  prKey?: string
  cardId?: string
  messageId?: string
  sourceId?: string
}

export type MailText = { subject: string; body: string }
export type ReplyTarget = MailText & {
  sampleQuote?: {unitPrice: number}
  id: string
  vendor: string
  kind: 'rfq' | 'negotiation'
  version: number
  sentAt: string
  to: string
  reply?: MailText
}

export type Session = SessionSummary & {
  messages: ChatMessage[]
  work?: WorkEvent[]
  targets?: ReplyTarget[]
}

export type ProgressEvent = {
  type: 'progress'
  kind: 'model' | 'tool'
  name: string
  state: 'start' | 'end' | 'blocked' | 'error'
  ms: number
}

// POST /api/sessions/:id/messages 와 /act 는 줄마다 JSON 하나(NDJSON)를 흘려보낸다
export type StreamEvent =
  | ProgressEvent
  | { type: 'status'; text: string; visual?: boolean } // '업체 근거 찾는 중'. visual: 표·카드를 만드는 단계
  | { type: 'message'; message: ChatMessage } // 새로 붙은 메시지(사용자·이벤트·벤핏 응답)
  | { type: 'card'; messageId: string; card: Card } // 기존 카드 갱신(처리됨 등)
  | { type: 'session'; session: SessionSummary } // 제목·알림 변화
  | { type: 'error'; text: string }
  | { type: 'done' }

export type Home = {
  user: User
  greeting: string
  items: { title: string; sub: string; action: string; send: string; sessionId?: string }[] // 브리핑·최근 요청. send는 새 대화로 보낼 문장
  chips: string[]
  erpOk: boolean
  llmOk: boolean
}
