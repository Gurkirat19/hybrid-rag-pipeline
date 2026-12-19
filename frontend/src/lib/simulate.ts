// Standalone simulation of the Python pipeline (dense TF-IDF + BM25 + RRF +
// rerank + extractive cited answer + citation check), ported from the
// previous single-file frontend so the UI still works with no backend.
// Same seeded corpus as sample_data/. When served by FastAPI the live API
// is used instead and this module is only the fallback.

export interface Hit {
   chunk_id: string
   title: string
   section: string
   text: string
   dense_score: number
   bm25_score: number
   rrf_score: number
   rerank_score?: number
}
export interface QueryResult {
   question: string
   answer: string
   mode?: string
   results: Hit[]
   dense_ranking: Hit[]
   bm25_ranking: Hit[]
   hybrid_ranking: Hit[]
   verification: { supported: number; unsupported: number }
}
export interface EvalResult {
   recall_at_k: number
   mrr: number
   citation_support_rate: number | null
   rows: { expected: string; rank: number | null }[]
}

const DOCS: [string, string, string][] = [["Leave Policy", "Annual Leave", "Full-time employees receive 24 days of paid annual leave per calendar year. Annual leave accrues at 2 days per month and unused leave up to 10 days may be carried forward to the next year. Leave requests longer than 5 consecutive days need manager approval at least 14 days in advance."], ["Leave Policy", "Sick Leave", "Employees receive 12 days of paid sick leave per year. A medical certificate is required for sick leave longer than 3 consecutive days. Sick leave cannot be carried forward or encashed."], ["Leave Policy", "Work From Home", "Employees may work from home up to 8 days per month with manager approval. Work from home requests must be submitted in the HR portal before 9 AM on the same day."], ["Expense Reimbursement Policy", "Travel Expenses", "Business travel must be booked through the company travel desk at least 7 days in advance. Economy class is mandatory for flights under 6 hours. Hotel reimbursement is capped at 6000 rupees per night in metro cities and 4000 rupees in non-metro cities."], ["Expense Reimbursement Policy", "Meal Allowance", "Employees on business travel receive a meal allowance of 1200 rupees per day. Alcohol expenses are never reimbursable. Meal bills above 500 rupees require an itemised receipt."], ["Expense Reimbursement Policy", "Submission Deadline", "Expense claims must be submitted within 30 days of the expense date. Approved claims are reimbursed in the next payroll cycle. Claims without receipts above 1000 rupees are rejected automatically."], ["Incident Response Runbook", "Severity Levels", "A SEV1 incident is a complete production outage affecting all customers and requires paging the on-call engineer immediately. A SEV2 incident is a major degradation affecting a subset of customers. A SEV3 incident is a minor issue with a workaround available."], ["Incident Response Runbook", "Escalation", "If a SEV1 incident is not acknowledged within 15 minutes, escalate to the engineering manager. If it is not mitigated within 60 minutes, escalate to the VP of Engineering and notify the status page."], ["Incident Response Runbook", "Postmortem", "Every SEV1 and SEV2 incident requires a blameless postmortem within 5 business days. The postmortem must include timeline, root cause, customer impact and action items with owners and due dates."], ["Deployment Runbook", "Release Process", "Production deployments happen only on Tuesdays and Thursdays between 10 AM and 4 PM IST. Every deployment requires a passing CI pipeline, two code review approvals and a rollback plan. Friday deployments are prohibited except for SEV1 hotfixes approved by the engineering manager."], ["Deployment Runbook", "Rollback", "If error rate exceeds 2 percent for 10 minutes after deployment, roll back immediately using the previous stable release tag. Database migrations must be backward compatible so rollback never requires a database restore."], ["Deployment Runbook", "Feature Flags", "New features must ship behind a feature flag and be rolled out to 5 percent of users first, then 25 percent, then 100 percent over at least 24 hours."], ["Employee Onboarding Guide", "First Week", "New employees receive a laptop on day one and must complete security training within the first week. Every new joiner is assigned an onboarding buddy from their team. HR documents including PAN, Aadhaar and bank details must be uploaded to the HR portal within 3 days of joining."], ["Employee Onboarding Guide", "Probation", "The probation period is 6 months for all full-time employees. Probation may be extended by up to 3 months based on performance feedback. Confirmation is communicated by HR over email."], ["Employee Onboarding Guide", "Equipment", "Employees may request a second monitor and ergonomic chair after completing probation. Company laptops must be returned within 7 days of the last working day."], ["Information Security Policy", "Passwords and MFA", "Multi-factor authentication is mandatory for email, VPN and all production systems. Passwords must be at least 14 characters and are rotated every 90 days for privileged accounts. Sharing credentials with colleagues is a disciplinary offence."], ["Information Security Policy", "Data Handling", "Customer data must never be copied to personal devices or personal email. Confidential documents must be encrypted at rest with AES-256 and in transit with TLS 1.3. Suspected data breaches must be reported to the security team within 1 hour."], ["Information Security Policy", "Access Reviews", "Production access is reviewed quarterly. Access for employees who change teams is revoked within 24 hours. Dormant accounts inactive for 45 days are disabled automatically."], ["Performance Review Policy", "Review Cycle", "Performance reviews happen twice a year, in June and December. Employees submit self-assessment two weeks before the review meeting. Managers calibrate ratings across teams before sharing final outcomes."], ["Performance Review Policy", "Promotion", "Promotion requires at least 12 months in the current role and consistent performance above expectations in two consecutive review cycles. Promotion cases are reviewed by a panel of senior leaders."], ["Performance Review Policy", "Performance Improvement Plan", "A performance improvement plan lasts 60 days with weekly check-ins. Goals must be specific, measurable and agreed with the employee. HR is involved from the start of every improvement plan."], ["Remote Work Policy", "Eligibility", "Employees who have completed probation may apply for fully remote work if their role allows it. Remote employees must be available during core hours from 11 AM to 4 PM IST. Remote work from outside India requires prior approval from HR and legal for tax compliance."], ["Remote Work Policy", "Home Office Allowance", "Remote employees receive a one-time home office allowance of 25000 rupees. The company reimburses internet expenses up to 1500 rupees per month for remote employees."], ["Remote Work Policy", "Security for Remote Work", "Remote employees must use the company VPN on public networks and keep their laptop disk encrypted. Working from public cafes with customer data on screen is prohibited."]]

export const QA: [string, string][] = [["How many days of paid annual leave do employees get?", "Leave Policy"], ["What is the hotel reimbursement cap in metro cities?", "Expense Reimbursement Policy"], ["When should a SEV1 incident be escalated to the VP of Engineering?", "Incident Response Runbook"], ["On which days are production deployments allowed?", "Deployment Runbook"], ["How long is the probation period?", "Employee Onboarding Guide"], ["Within how many hours must a suspected data breach be reported?", "Information Security Policy"], ["How often do performance reviews happen?", "Performance Review Policy"], ["What is the home office allowance for remote employees?", "Remote Work Policy"], ["What meal allowance do employees get on business travel?", "Expense Reimbursement Policy"], ["What error rate triggers an immediate rollback after deployment?", "Deployment Runbook"]]

export const SAMPLE_QS = QA.slice(0, 5).map(q => q[0]).concat([
   'What happens if a SEV1 is not acknowledged in 15 minutes?',
])

const STOP = new Set(
   'a an the and or of to in on for with is are was were be been what how when where who which why can could should would do does did i you he she it we they my your our their this that at by from as if then than so into about over under per via am'.split(' ')
)
export const tok = (t: string): string[] =>
   (t.toLowerCase().match(/[a-z0-9][a-z0-9\-']*/g) || []).filter(w => !STOP.has(w))

interface SimChunk { chunk_id: string; title: string; section: string; text: string; _all: string[]; _body: string[] }
let chunks: SimChunk[] = DOCS.map((d, i) => ({
   chunk_id: 'sim::c' + i, title: d[0], section: d[1], text: d[2], _all: [], _body: [],
}))
let idf: Record<string, number> = {}
let bm25Idf: Record<string, number> = {}
let avgLen = 0

function buildIndex() {
   const df: Record<string, number> = {}
   const bdf: Record<string, number> = {}
   const n = chunks.length
   chunks.forEach(c => {
      c._all = tok(c.title + ' ' + c.section + ' ' + c.text)
      c._body = tok(c.text)
   })
   chunks.forEach(c => {
      ;[...new Set(c._all)].forEach(t => (df[t] = (df[t] || 0) + 1))
      ;[...new Set(c._body)].forEach(t => (bdf[t] = (bdf[t] || 0) + 1))
   })
   idf = {}
   for (const t in df) idf[t] = Math.log((n + 1) / (df[t] + 1)) + 1
   bm25Idf = {}
   for (const t in bdf) bm25Idf[t] = Math.log(1 + (n - bdf[t] + 0.5) / (bdf[t] + 0.5))
   avgLen = chunks.reduce((s, c) => s + c._body.length, 0) / Math.max(1, n)
}
buildIndex()

export function simDocuments(): { title: string; chunks: number }[] {
   const byTitle: Record<string, number> = {}
   chunks.forEach(c => (byTitle[c.title] = (byTitle[c.title] || 0) + 1))
   return Object.entries(byTitle).map(([title, n]) => ({ title, chunks: n }))
}
export const simChunkCount = () => chunks.length

export function simIngest(title: string, body: string) {
   body.split(/^#{1,6}\s+/m).filter(s => s.trim()).forEach(s => {
      const lines = s.trim().split('\n')
      const head = lines.length > 1 ? lines[0].trim() : '(intro)'
      const text = (lines.length > 1 ? lines.slice(1).join(' ') : lines[0]).trim()
      if (text)
         chunks.push({ chunk_id: 'sim::c' + chunks.length, title, section: head, text, _all: [], _body: [] })
   })
   buildIndex()
}

const vec = (text: string): Record<string, number> => {
   const v: Record<string, number> = {}
   tok(text).forEach(t => (v[t] = (v[t] || 0) + (idf[t] || 1)))
   const norm = Math.sqrt(Object.values(v).reduce((s, x) => s + x * x, 0)) || 1
   for (const t in v) v[t] /= norm
   return v
}

function verify(answer: string, results: Hit[]) {
   if (answer.startsWith('I could not find')) return { supported: 0, unsupported: 0 }
   const byId: Record<string, string> = Object.fromEntries(results.map(r => [r.chunk_id, r.text]))
   let supported = 0
   let unsupported = 0
   ;(answer.match(/[^.!?]+[.!?]+/g) || []).forEach(sent => {
      const cited = [...sent.matchAll(/\[([^\]]+::c\d+)\]/g)].map(m => m[1])
      const claim = sent.replace(/\[[^\]]+\]/g, '').trim().replace(/\.$/, '')
      const terms = new Set(tok(claim))
      let best = 0
      cited.forEach(cid => {
         const ct = byId[cid]
         if (!ct) return
         if (ct.toLowerCase().includes(claim.toLowerCase())) { best = 1; return }
         const cTerms = new Set(tok(ct))
         best = Math.max(best, [...terms].filter(t => cTerms.has(t)).length / Math.max(1, terms.size))
      })
      if (cited.length && best >= 0.35) supported++
      else unsupported++
   })
   return { supported, unsupported }
}

export function simulate(question: string, topK = 4): QueryResult {
   const qv = vec(question)
   const qTerms = tok(question)
   const dense: [number, number][] = chunks
      .map((c, i): [number, number] => {
         const cv = vec(c.title + ' ' + c.section + ' ' + c.text)
         let s = 0
         for (const t in qv) if (cv[t]) s += qv[t] * cv[t]
         return [i, s]
      })
      .filter(x => x[1] > 0)
      .sort((a, b) => b[1] - a[1])
   const bm: [number, number][] = chunks
      .map((c, i): [number, number] => {
         const tf: Record<string, number> = {}
         c._body.forEach(t => (tf[t] = (tf[t] || 0) + 1))
         let s = 0
         qTerms.forEach(t => {
            if (!tf[t] || !bm25Idf[t]) return
            s += bm25Idf[t] * ((tf[t] * 2.5) / (tf[t] + 1.5 * (0.25 + (0.75 * c._body.length) / avgLen)))
         })
         return [i, s]
      })
      .filter(x => x[1] > 0)
      .sort((a, b) => b[1] - a[1])
   const rrf: Record<number, number> = {}
   ;[dense, bm].forEach(list => list.slice(0, 20).forEach(([i], r) => (rrf[i] = (rrf[i] || 0) + 1 / (61 + r))))
   const hybrid: [number, number][] = Object.entries(rrf)
      .map(([i, s]): [number, number] => [+i, s])
      .sort((a, b) => b[1] - a[1])
   const dScore: Record<number, number> = Object.fromEntries(dense)
   const bScore: Record<number, number> = Object.fromEntries(bm)
   const bMax = Math.max(1, ...bm.map(x => x[1]))
   const qSet = new Set(qTerms)
   const reranked: [number, number][] = hybrid
      .slice(0, 20)
      .map(([i]): [number, number] => {
         const c = chunks[i]
         const cSet = new Set(tok(c.text))
         const tSet = new Set(tok(c.title + ' ' + c.section))
         const coverage = [...qSet].filter(t => cSet.has(t)).length / Math.max(1, qSet.size)
         const titleHit = [...qSet].filter(t => tSet.has(t)).length / Math.max(1, qSet.size)
         return [i, 0.42 * coverage + 0.13 * titleHit + 0.25 * Math.max(0, dScore[i] || 0) + 0.2 * ((bScore[i] || 0) / bMax)]
      })
      .sort((a, b) => b[1] - a[1])
   const desc = (i: number, extra: Partial<Hit> = {}): Hit => ({
      chunk_id: chunks[i].chunk_id, title: chunks[i].title, section: chunks[i].section, text: chunks[i].text,
      dense_score: +(dScore[i] || 0).toFixed(4), bm25_score: +(bScore[i] || 0).toFixed(4),
      rrf_score: +(rrf[i] || 0).toFixed(6), ...extra,
   })
   const results = reranked.slice(0, topK).map(([i, s]) => desc(i, { rerank_score: +s.toFixed(4) }))
   const qWeight = qTerms.reduce((s, t) => s + (idf[t] || 1), 0) || 1
   const scored: [number, string, string][] = []
   results.forEach((r, rank) => {
      ;(r.text.match(/[^.!?]+[.!?]+/g) || [r.text]).forEach(sent => {
         const sTerms = new Set(tok(sent))
         const ov = qTerms.filter(t => sTerms.has(t)).reduce((s, t) => s + (idf[t] || 1), 0) / qWeight
         scored.push([ov - rank * 0.02, sent.trim(), r.chunk_id])
      })
   })
   scored.sort((a, b) => b[0] - a[0])
   const picked: string[] = []
   const seen = new Set<string>()
   for (const [s, sent, cid] of scored) {
      if (s < 0.12 || seen.has(sent)) continue
      picked.push(sent.replace(/\.$/, '') + ' [' + cid + '].')
      seen.add(sent)
      if (picked.length >= 3) break
   }
   const answer = picked.length
      ? picked.join(' ')
      : 'I could not find supporting information in the ingested documents to answer that question.'
   return {
      question, answer, mode: 'extractive (standalone simulation)', results,
      dense_ranking: dense.slice(0, topK).map(([i]) => desc(i)),
      bm25_ranking: bm.slice(0, topK).map(([i]) => desc(i)),
      hybrid_ranking: hybrid.slice(0, topK).map(([i]) => desc(i)),
      verification: verify(answer, results),
   }
}

export function evaluateSim(): EvalResult {
   let hits = 0
   let rr = 0
   let sup = 0
   let unsup = 0
   const rows = QA.map(([q, expected]) => {
      const out = simulate(q, 4)
      const rank = out.results.map(r => r.title).indexOf(expected) + 1
      if (rank > 0) { hits++; rr += 1 / rank }
      sup += out.verification.supported
      unsup += out.verification.unsupported
      return { expected, rank: rank || null }
   })
   return {
      recall_at_k: hits / QA.length,
      mrr: rr / QA.length,
      citation_support_rate: sup + unsup ? sup / (sup + unsup) : null,
      rows,
   }
}
