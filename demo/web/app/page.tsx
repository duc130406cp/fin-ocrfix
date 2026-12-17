import Link from "next/link"
import { Suspense } from "react"

import { DemoApp } from "@/components/demo-app"
import { Workbench } from "@/components/workbench/workbench"

// Chế độ và ngôn ngữ đọc từ URL (?mode=lab, ?lang=en); phần đọc URL nằm trong Suspense để khung trang vẫn prerender được.
async function Content({ searchParams }: { searchParams: PageProps<"/">["searchParams"] }) {
  const { lang, mode } = await searchParams
  const language = lang === "en" ? "en" : "vi"
  const lab = mode === "lab"
  const tab = (active: boolean) => `rounded px-3 py-1 ${active ? "bg-ink text-sheet" : "text-ink-soft hover:text-ink"}`
  return (
    <>
      <nav className="flex h-12 items-center gap-2 border-b border-rule bg-sheet px-4 text-sm">
        <span className="mr-4 font-semibold">FinOCRFix 2.0</span>
        <Link href="/" className={tab(!lab)}>Số hoá & Kiểm tra BCTC</Link>
        <Link href="/?mode=lab" className={tab(lab)}>So sánh mô hình (Lab Mode)</Link>
      </nav>
      {lab ? <DemoApp initialLang={language} /> : <Workbench lang={language} />}
    </>
  )
}

export default function Home({ searchParams }: PageProps<"/">) {
  return (
    <main className="min-h-full">
      <Suspense fallback={<p className="px-8 py-12 text-sm text-ink-soft">Đang tải…</p>}>
        <Content searchParams={searchParams} />
      </Suspense>
    </main>
  )
}
