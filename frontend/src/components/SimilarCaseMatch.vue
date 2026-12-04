<template>
  <section class="match-panel" data-testid="similar-case-match">
    <h3>匹配案例查询（评分取证）</h3>
    <p class="page-desc">
      查询即留存评分取证记录，冻结当时的候选样本范围；之后案例撤回、首页语料更新都不回写本次结果。
    </p>
    <form class="filter-bar" @submit.prevent="runMatch">
      <label class="filter-item match-input">
        <span>咨询文本</span>
        <input v-model="queryText" data-testid="match-text" placeholder="输入咨询文本匹配相似案例" required />
      </label>
      <button class="btn primary" data-testid="match-submit" type="submit" :disabled="matching">
        {{ matching ? '匹配中…' : '匹配案例' }}
      </button>
    </form>

    <template v-if="match">
      <p class="evidence-line" data-testid="match-evidence">
        取证记录 <strong>{{ match.取证编号 }}</strong>
        <span v-for="(value, key) in match.样本范围" :key="key" class="scope-chip">{{ key }}：{{ value }}</span>
      </p>
      <p class="page-desc">{{ match.说明 }}</p>

      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>选为证据</th>
              <th>登记编号</th>
              <th>参考咨询</th>
              <th>参考分类</th>
              <th>相似度分值</th>
              <th>来源</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="cand in match.候选" :key="cand.登记编号" :data-testid="`cand-${cand.登记编号}`">
              <td>
                <input
                  v-model="selected"
                  type="checkbox"
                  :value="cand.登记编号"
                  :data-testid="`pick-${cand.登记编号}`"
                />
              </td>
              <td>{{ cand.登记编号 }}</td>
              <td>{{ cand.参考咨询 }}</td>
              <td>{{ cand.参考分类 }}</td>
              <td>{{ cand.相似度分值 }}</td>
              <td>{{ cand.source_type }}</td>
            </tr>
            <tr v-if="!match.候选.length">
              <td colspan="6" class="empty-state">无命中候选（相似度需超过 0.1）</td>
            </tr>
          </tbody>
        </table>
      </div>

      <form class="review-box" @submit.prevent="submitReview">
        <p class="page-desc">
          已选 {{ selected.length }} 份证据（发起人工复核需选择两份）；证据与分数以取证记录为准，
          与首页意图预测的样本范围和分数口径不同。
        </p>
        <label class="create-field">
          <span>原预测分类</span>
          <input v-model="reviewForm.原预测分类" data-testid="review-orig" required />
        </label>
        <label class="create-field">
          <span>人工判定</span>
          <input v-model="reviewForm.人工判定" data-testid="review-verdict" required />
        </label>
        <label class="create-field">
          <span>修正原因</span>
          <input v-model="reviewForm.修正原因" data-testid="review-reason" required />
        </label>
        <label class="create-field">
          <span>复核人</span>
          <input v-model="reviewForm.复核人" data-testid="review-owner" />
        </label>
        <button
          class="btn primary"
          data-testid="review-submit"
          type="submit"
          :disabled="selected.length !== 2 || submitting"
        >
          {{ submitting ? '提交中…' : '选择两份证据发起人工复核' }}
        </button>
      </form>
    </template>

    <p v-if="reviewResult" class="evidence-line" data-testid="review-result">
      {{ reviewResult.message }}
      <template v-if="reviewResult.ok">
        调查受理编号 <strong>{{ reviewResult.调查受理编号 }}</strong>
        ，请到「人工复核」模块对该编号执行提交复核。{{ reviewResult.与首页差别 }}
      </template>
    </p>

    <form class="filter-bar verify-bar" @submit.prevent="runVerify">
      <label class="filter-item">
        <span>取证编号核查</span>
        <input v-model="verifyRef" data-testid="verify-ref" placeholder="EVID-0001" />
      </label>
      <button class="btn" data-testid="verify-submit" type="submit">复算核查</button>
    </form>
    <p v-if="verifyResult" class="evidence-line" data-testid="verify-result">
      {{ verifyResult.取证编号 }}（{{ verifyResult.评分入口 }}）复算{{ verifyResult.一致 ? '一致' : '不一致' }}：
      <span v-for="item in verifyResult.明细" :key="item.项目" class="scope-chip">
        {{ item.项目 }} 记录{{ item.记录 ?? '—' }} / 复算{{ item.复算 ?? '—' }}
      </span>
    </p>

    <p v-if="errorMessage" class="error-text" data-testid="match-error">{{ errorMessage }}</p>
  </section>
</template>

<script setup lang="ts">
import { reactive, ref } from 'vue'

import {
  createReviewFromEvidence,
  matchSimilarCases,
  verifyScoreEvidence,
} from '@/api/backend-service'
import type {
  MatchResult,
  ReviewFromEvidenceResult,
  EvidenceVerifyResult,
} from '@/api/backend-service'

const emit = defineEmits<{ (e: 'review-created'): void }>()

const queryText = ref('')
const matching = ref(false)
const match = ref<MatchResult | null>(null)
const selected = ref<string[]>([])
const reviewForm = reactive({ 原预测分类: '', 人工判定: '', 修正原因: '', 复核人: '' })
const submitting = ref(false)
const reviewResult = ref<ReviewFromEvidenceResult | null>(null)
const verifyRef = ref('')
const verifyResult = ref<EvidenceVerifyResult | null>(null)
const errorMessage = ref('')

async function runMatch() {
  matching.value = true
  errorMessage.value = ''
  reviewResult.value = null
  verifyResult.value = null
  try {
    match.value = await matchSimilarCases(queryText.value.trim())
    selected.value = []
    verifyRef.value = match.value.取证编号
    const top = match.value.候选[0]
    if (top) reviewForm.原预测分类 = top.参考分类
  } catch (error) {
    match.value = null
    errorMessage.value = error instanceof Error ? error.message : '匹配案例失败'
  } finally {
    matching.value = false
  }
}

async function submitReview() {
  if (!match.value) return
  submitting.value = true
  errorMessage.value = ''
  reviewResult.value = null
  try {
    const result = await createReviewFromEvidence({
      取证编号: match.value.取证编号,
      案例编号: [...selected.value],
      ...reviewForm,
    })
    reviewResult.value = result
    if (!result.ok) throw new Error(result.message)
    emit('review-created')
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '登记复核失败'
  } finally {
    submitting.value = false
  }
}

async function runVerify() {
  errorMessage.value = ''
  verifyResult.value = null
  try {
    verifyResult.value = await verifyScoreEvidence(verifyRef.value.trim())
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '取证复算核查失败'
  }
}
</script>

<style scoped>
.match-panel {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #fff;
  padding: 12px 16px;
  margin-bottom: 16px;
}
.match-panel h3 {
  margin: 0 0 4px;
  font-size: 15px;
}
.match-input {
  flex: 1;
  min-width: 280px;
}
.match-input input {
  width: 100%;
  box-sizing: border-box;
}
.evidence-line {
  font-size: 13px;
  margin: 8px 0;
}
.scope-chip {
  display: inline-block;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1px 8px;
  margin: 0 4px 2px 0;
  font-size: 12px;
  color: var(--muted);
}
.review-box {
  border-top: 1px dashed var(--border);
  margin-top: 10px;
  padding-top: 10px;
  max-width: 520px;
}
.verify-bar {
  margin-top: 12px;
  margin-bottom: 0;
}
</style>
