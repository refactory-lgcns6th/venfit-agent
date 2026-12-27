type P = { size?: number }
const base = (size = 16, w = 2) => ({ width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: w, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, 'aria-hidden': true })

export const IconPlus = ({ size }: P) => <svg {...base(size)}><path d="M12 5v14M5 12h14" /></svg>
export const IconChevron = ({ size = 14 }: P) => <svg {...base(size, 2.2)}><path d="M6 9l6 6 6-6" /></svg>
export const IconChevronRight = ({ size = 14 }: P) => <svg {...base(size, 2.2)}><path d="M9 6l6 6-6 6" /></svg>
export const IconDots = ({ size = 16 }: P) => <svg {...base(size)} fill="currentColor" stroke="none"><circle cx="5" cy="12" r="1.8" /><circle cx="12" cy="12" r="1.8" /><circle cx="19" cy="12" r="1.8" /></svg>
export const IconClose = ({ size }: P) => <svg {...base(size)}><path d="M6 6l12 12M18 6L6 18" /></svg>
export const IconSend = ({ size = 17 }: P) => <svg {...base(size, 2.4)}><path d="M12 19V6M6 11.5L12 5.5l6 6" /></svg>
export const IconAttach = ({ size }: P) => <svg {...base(size)}><path d="M20 11.5l-7.8 7.8a5 5 0 0 1-7.1-7.1l8.2-8.2a3.4 3.4 0 0 1 4.8 4.8l-8.2 8.2a1.7 1.7 0 0 1-2.4-2.4l7.5-7.5" /></svg>
export const IconErp = ({ size = 15 }: P) => <svg {...base(size, 1.8)}><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M4 9h16M9 9v11" /></svg>
export const IconCheck = ({ size = 13 }: P) => <svg {...base(size, 2.8)}><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>
export const IconPanel = ({ size }: P) => <svg {...base(size)}><rect x="3.5" y="4.5" width="17" height="15" rx="2.5" /><path d="M14.5 4.5v15" /></svg>
