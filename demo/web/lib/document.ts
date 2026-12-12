import type { BoundingBox } from "./api"

export interface Point { x: number; y: number }

export function relativePoint(clientX: number, clientY: number, rect: Pick<DOMRect, "left" | "top" | "width" | "height">): Point {
  return {
    x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
    y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
  }
}

export function regionFromPoints(start: Point, end: Point): BoundingBox | null {
  const region = {
    x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
    width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),
  }
  return region.width >= 0.005 && region.height >= 0.005 ? region : null
}

export function boxStyle(box: BoundingBox, width = 1, height = 1) {
  return { left: `${box.x / width * 100}%`, top: `${box.y / height * 100}%`,
    width: `${box.width / width * 100}%`, height: `${box.height / height * 100}%` }
}
