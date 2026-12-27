// 화면 모드: html[data-theme]로 색을 바꿈. ''는 기본, 'team light'는 라이트, 'team dark'는 다크
export type Mode = '' | 'team light' | 'team dark'

export const MODES: { value: Mode; label: string }[] = [
  { value: '', label: '기본 모드' },
  { value: 'team light', label: '라이트 모드' },
  { value: 'team dark', label: '다크 모드' },
]

const KEY = 'venfit.mode'

export const savedMode = (): Mode => {
  const v = localStorage.getItem(KEY)
  return MODES.some((m) => m.value === v) ? (v as Mode) : ''
}

export const applyMode = (m: Mode) => {
  document.documentElement.dataset.theme = m
  localStorage.setItem(KEY, m)
}

// 모드 바꾸기: 누른 버튼에서 새 색이 원으로 퍼져 나가며 화면을 덮음(View Transitions). 지원하지 않거나 움직임 줄이기면 바로 바꿈
export const flowMode = (m: Mode, from: HTMLElement) => {
  const doc = document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void> } }
  if (!doc.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return applyMode(m)
  const r = from.getBoundingClientRect()
  const x = r.left + r.width / 2, y = r.top + r.height / 2
  const end = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
  doc.startViewTransition(() => applyMode(m)).ready.then(() => {
    document.documentElement.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${end}px at ${x}px ${y}px)`] },
      { duration: 650, easing: 'cubic-bezier(0.4, 0, 0.2, 1)', pseudoElement: '::view-transition-new(root)' },
    )
  })
}
