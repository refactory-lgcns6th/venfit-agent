import { useEffect, useRef, type CSSProperties, type ReactNode } from 'react'

// 바깥 클릭·Esc로 닫고, 닫으면 연 버튼으로 포커스를 돌려줌
export function Menu({ label, onClose, style, children }: { label: string; onClose: () => void; style?: CSSProperties; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    ref.current?.querySelector('button')?.focus()
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) onClose() }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
      opener?.focus()
    }
  }, [onClose])
  return <div ref={ref} className="menu" role="menu" aria-label={label} style={style}>{children}</div>
}
