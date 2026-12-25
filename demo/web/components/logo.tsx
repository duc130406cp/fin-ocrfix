export function Logo({ className = "h-6 w-6" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="#1c2a3a" />
      <path d="M9 6h10l5 5v15H9z" fill="#fbfcfa" />
      <path d="M12 12h6M12 15.5h8M12 19h4" stroke="#cad8cd" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M16.5 22.5l2.5 2.5 5-5.5" fill="none" stroke="#1e7a4c" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
