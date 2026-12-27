import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { IconAttach, IconSend } from './Icons'

type Props = {
  predictions: string[] // 지금 단계의 추천 문장. 입력 중이면 이어지는 나머지를 회색으로 보여 줌
  ghostWhenEmpty?: boolean // 빈 입력창에 첫 추천 문장을 통째로 보일지
  disabled?: boolean // 보내기만 막음. 일하는 중에도 다음 문장은 쓸 수 있음
  working?: boolean // 벤핏이 일하는 중: 테두리를 따라 빛이 돎
  placeholder?: string
  fill?: { text: string; n: number } // 추천 칩을 누르면 그 문장을 입력창에 채움(보내지는 않음)
  onSend: (text: string) => void | false
  onStop?: () => void // 일하는 중이면 보내기 대신 멈추기
}

// 자동완성: 회색 고스트를 Tab으로 받고, Esc로 숨김. Enter 보내기, Shift+Enter 줄바꿈
export function Composer({ predictions, ghostWhenEmpty = true, disabled, working, placeholder = '무엇을 도와 드릴까요?', fill, onSend, onStop }: Props) {
  const [typed, setTyped] = useState('')
  const [dismissed, setDismissed] = useState(false)
  const ta = useRef<HTMLTextAreaElement>(null)
  const id = useId()
  const hit = dismissed || (!typed && !ghostWhenEmpty) ? undefined : predictions.find((p) => p.startsWith(typed) && p !== typed)
  const ghost = hit ? hit.slice(typed.length) : ''

  useEffect(() => {
    if (!fill) return
    setTyped(fill.text)
    setDismissed(false)
    ta.current?.focus()
  }, [fill])

  // 줄이 늘면 입력창도 같이 늘어남(최대 6줄쯤)
  useLayoutEffect(() => {
    const el = ta.current
    if (!el) return
    el.style.height = '0'
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [typed])

  const send = () => {
    if (disabled || !typed.trim()) return
    if (onSend(typed) === false) return
    setTyped('')
    setDismissed(false)
  }

  return (
    <form className={`composer${working ? ' is-working' : ''}`} onSubmit={(e) => { e.preventDefault(); send() }}>
      <div className="composer-field">
        <label htmlFor={id} className="sr">벤핏에게 쓰기</label>
        <textarea
          ref={ta}
          id={id}
          rows={1}
          maxLength={2000}
          value={typed}
          placeholder={ghost ? '' : placeholder}
          aria-describedby={`${id}-hint`}
          onChange={(e) => { setTyped(e.target.value); setDismissed(false) }}
          onKeyDown={(e) => {
            if (e.key === 'Tab' && !e.shiftKey && hit && !e.nativeEvent.isComposing) { e.preventDefault(); setTyped(hit) }
            else if (e.key === 'Escape' && hit) { e.preventDefault(); setDismissed(true) }
            else if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send() }
          }}
        />
        <div className="ghost" aria-hidden="true">
          {ghost && <><span className="typed">{typed}</span>{ghost}<kbd>Tab</kbd></>}
        </div>
        <span id={`${id}-hint`} className="sr">{hit ? `추천 문장: ${hit}. Tab 키로 입력` : ''}</span>
      </div>
      <div className="composer-bar">
        <button type="button" className="btn btn-ghost btn-sm btn-ico" disabled aria-label="파일 붙이기 미지원" title="파일 첨부는 지원하지 않아요"><IconAttach /></button>
        <span className="hint">Enter 보내기 · Shift+Enter 줄바꿈</span>
        {onStop
          ? <button type="button" className="stop" onClick={onStop}><i />멈추기</button>
          : <button type="submit" className="send" aria-label="보내기" disabled={disabled || !typed.trim()}><IconSend /></button>}
      </div>
    </form>
  )
}
