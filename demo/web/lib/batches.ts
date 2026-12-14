import type { CorrectResponse, ModelResult, ReviewBatch } from "./api"

export interface CorrectionBatch {
  index: number
  start: number
  lines: string[]
  status: "waiting" | "running" | "done" | "error"
  response?: CorrectResponse
  error?: string
}

export function createBatches(lines: string[], size = 20): CorrectionBatch[] {
  const batches: CorrectionBatch[] = []
  for (let start = 0; start < lines.length; start += size) {
    batches.push({ index: batches.length, start, lines: lines.slice(start, start + size), status: "waiting" })
  }
  return batches
}

export function combineBatches(batches: CorrectionBatch[], lang: CorrectResponse["lang"], targets: string[]): CorrectResponse {
  const entries = new Map<string, ModelResult>()
  for (const batch of batches) {
    for (const model of batch.response?.results ?? []) entries.set(model.model, model)
  }
  return {
    mode: "live", lang, lines: batches.flatMap((batch) => batch.response?.lines ?? batch.lines), targets: targets.length ? targets : null,
    warnings: [...new Set(batches.flatMap((batch) => batch.response?.warnings ?? []))],
    complete: batches.every((batch) => batch.status === "done" || batch.status === "error"),
    line_reviews: batches.flatMap((batch) => batch.response?.line_reviews ?? batch.lines.map(() => ({ bypass: false, bypass_reasons: [], needs_review: false }))),
    results: [...entries.values()].map((entry) => {
      const reviews: ReviewBatch[] = []
      const errors: string[] = []
      const predictions: string[] = []
      const stats: NonNullable<ModelResult["stats"]> = []
      const accepted: boolean[] = []
      const reasons: string[][] = []
      let seconds = 0
      let loadSeconds = 0
      for (const batch of batches) {
        const model = batch.response?.results.find((model) => model.model === entry.model)
        predictions.push(...(model?.predictions ?? batch.response?.lines ?? batch.lines))
        stats.push(...(model?.stats ?? []))
        accepted.push(...(model?.accepted ?? batch.lines.map(() => false)))
        reasons.push(...(model?.abstention_reasons ?? batch.lines.map(() => [])))
        seconds += model?.seconds ?? 0
        loadSeconds += model?.load_seconds ?? 0
        if (model && !model.error && model.source !== undefined && model.prediction !== undefined && model.review_edits) {
          reviews.push({ index: batch.index, line_start: batch.start, source: model.source, prediction: model.prediction, review_edits: model.review_edits })
        }
        const error = batch.error ?? model?.error
        if (error) errors.push(`Lô ${batch.index + 1}: ${error}`)
      }
      return { ...entry, source: undefined, prediction: undefined, review_edits: undefined,
        review_text: undefined, accepted: entry.policy ? accepted : undefined,
        abstention_reasons: entry.policy ? reasons : undefined, load_seconds: loadSeconds,
        review_batches: reviews, batch_errors: errors, predictions, stats: stats.length === predictions.length ? stats : null,
        seconds, error: null }
    }),
  }
}
