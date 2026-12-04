import { request } from './client'
import { moduleMeta } from '@/data/modules'
import type { ActionResult, EntryRow, OverviewResult, PageResult } from '@/data/types'

export { moduleMeta }

export async function listEntries(
  key: string,
  filters: Record<string, string> = {},
): Promise<PageResult> {
  const query = new URLSearchParams(filters)
  query.set('size', '200')
  const items: EntryRow[] = []
  for (let page = 1; ; page++) {
    query.set('page', String(page))
    const response = await request(`/api/${key}?${query}`)
    if (!response.ok) throw new Error('业务数据读取失败')
    const result: PageResult = await response.json()
    items.push(...result.items)
    if (!result.items.length || items.length >= result.total) {
      return { ...result, items, total: items.length }
    }
  }
}

export async function createEntry(
  key: string,
  values: Record<string, string>,
): Promise<ActionResult> {
  const response = await request(`/api/${key}`, {
    method: 'POST',
    body: JSON.stringify({ values }),
  })
  return await response.json()
}

export async function runAction(
  key: string,
  id: number,
  action: string,
): Promise<ActionResult> {
  const response = await request(`/api/${key}/${id}/actions`, {
    method: 'POST',
    body: JSON.stringify({ action }),
  })
  return await response.json()
}

export async function downloadEntries(
  key: string,
  filters: Record<string, string> = {},
): Promise<void> {
  const query = new URLSearchParams(filters).toString()
  const response = await request(`/api/${key}/export?${query}`)
  if (!response.ok) throw new Error('业务数据导出失败')
  const url = URL.createObjectURL(await response.blob())
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `${key}.csv`
  document.body.appendChild(anchor)
  anchor.click()
  document.body.removeChild(anchor)
  URL.revokeObjectURL(url)
}

export async function loadOverview(): Promise<OverviewResult> {
  const response = await request('/api/overview')
  if (!response.ok) throw new Error('运营概览读取失败')
  return await response.json()
}

export type SimilarCaseCandidate = {
  登记编号: string
  参考咨询: string
  参考分类: string
  相似度分值: string
  source_type: string
}

export type MatchResult = {
  取证编号: string
  输入文本: string
  候选: SimilarCaseCandidate[]
  样本范围: Record<string, string | number>
  说明: string
}

export type ReviewFromEvidenceResult = {
  ok: boolean
  message: string
  调查受理编号?: string
  证据?: SimilarCaseCandidate[]
  样本范围?: Record<string, string | number>
  与首页差别?: string
}

export type EvidenceVerifyResult = {
  ok: boolean
  取证编号?: string
  评分入口?: string
  样本范围?: Record<string, string | number>
  一致?: boolean
  明细?: { 项目: string; 记录: unknown; 复算: unknown; 一致: boolean }[]
  说明?: string
}

async function postJson<T>(path: string, body: unknown, fallback: string): Promise<T> {
  const response = await request(path, { method: 'POST', body: JSON.stringify(body) })
  const result = await response.json()
  if (!response.ok) {
    throw new Error(typeof result.detail === 'string' ? result.detail : fallback)
  }
  return result as T
}

export async function matchSimilarCases(text: string, topK = 5): Promise<MatchResult> {
  return postJson('/api/feature/similar-case-match', { text, top_k: topK }, '匹配案例失败')
}

export async function createReviewFromEvidence(payload: {
  取证编号: string
  案例编号: string[]
  原预测分类: string
  人工判定: string
  修正原因: string
  复核人?: string
}): Promise<ReviewFromEvidenceResult> {
  return postJson('/api/feature/review-from-evidence', payload, '登记复核失败')
}

export async function verifyScoreEvidence(ref: string): Promise<EvidenceVerifyResult> {
  return postJson(
    `/api/feature/score-evidence/${encodeURIComponent(ref)}/verify`,
    {},
    '取证复算核查失败',
  )
}
