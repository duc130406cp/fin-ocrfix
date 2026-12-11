/**
 * Vòng bút chì đỏ khoanh con số bị đổi sai, như kiểm toán viên khoanh số sai trên chứng từ.
 * Nét vẽ hở, hai đầu chồng lên nhau để giống nét tay; vẽ một lần khi xuất hiện.
 */
export function PencilRing({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <ins className="pencil-ring no-underline" title={label}>
      {children}
      <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true" focusable="false">
        <path
          pathLength={1}
          d="M 12 9 C 34 1, 74 1, 92 10 C 101 16, 99 30, 84 35 C 62 41, 26 40, 10 33 C -1 27, 1 13, 18 7 C 24 5, 30 4, 36 4"
        />
      </svg>
    </ins>
  )
}
