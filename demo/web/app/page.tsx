import { Suspense } from "react"

import { Logo } from "@/components/logo"
import { Workbench } from "@/components/workbench/workbench"

async function Content({ searchParams }: { searchParams: PageProps<"/">["searchParams"] }) {
  const { lang } = await searchParams
  return <Workbench initialLang={lang === "en" ? "en" : "vi"} />
}

export default function Home({ searchParams }: PageProps<"/">) {
  return (
    <main className="min-h-full">
      <nav className="flex h-12 items-center border-b border-rule bg-sheet px-4 text-sm">
        <Logo />
        <span className="ml-2 font-semibold">FinOCRFix</span>
      </nav>
      <Suspense fallback={<p className="px-8 py-12 text-sm text-ink-soft">Đang tải…</p>}>
        <Content searchParams={searchParams} />
      </Suspense>
    </main>
  )
}
