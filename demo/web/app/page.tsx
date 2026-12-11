import { Suspense } from "react"

import { DemoApp } from "@/components/demo-app"

// Ngôn ngữ đọc từ ?lang=en; phần đọc URL nằm trong Suspense để khung trang vẫn prerender được.
async function DemoWithLang({ searchParams }: { searchParams: PageProps<"/">["searchParams"] }) {
  const { lang } = await searchParams
  return <DemoApp initialLang={lang === "en" ? "en" : "vi"} />
}

export default function Home({ searchParams }: PageProps<"/">) {
  return (
    <main className="min-h-full">
      <Suspense fallback={<p className="px-8 py-12 text-sm text-ink-soft">Đang tải…</p>}>
        <DemoWithLang searchParams={searchParams} />
      </Suspense>
    </main>
  )
}
