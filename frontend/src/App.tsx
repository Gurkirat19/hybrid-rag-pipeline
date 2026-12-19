// Layout adapted from nicoburniske/muse-frontend: the w-20 gradient
// SideNavBar rail (src/component/container/SideNavBar.tsx) + its
// src/lib/component UI kit (Button/Input/Badge/Tabs/Progress/ScrollArea/
// Separator/Card/Table/TextArea/Label/Skeleton/Alert), dark theme tokens.
// All document/user text renders as React text nodes — no
// dangerouslySetInnerHTML anywhere, so ingested docs cannot inject markup.
import {
   ArrowUpTrayIcon,
   ChartBarIcon,
   DocumentTextIcon,
   MagnifyingGlassIcon,
   ScaleIcon,
   Squares2X2Icon,
} from '@heroicons/react/24/outline'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Alert, AlertDescription, AlertTitle } from '@/lib/component/Alert'
import { Badge } from '@/lib/component/Badge'
import { Button } from '@/lib/component/Button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/lib/component/Card'
import { Input } from '@/lib/component/Input'
import { Label } from '@/lib/component/Label'
import { Progress } from '@/lib/component/Progress'
import { ScrollArea } from '@/lib/component/ScrollArea'
import { Separator } from '@/lib/component/Seperator'
import { Skeleton } from '@/lib/component/Skeleton'
import {
   Table,
   TableBody,
   TableCell,
   TableHead,
   TableHeader,
   TableRow,
} from '@/lib/component/Table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/lib/component/Tabs'
import { Textarea } from '@/lib/component/TextArea'
import {
   evaluateSim,
   SAMPLE_QS,
   simChunkCount,
   simDocuments,
   simIngest,
   simulate,
   tok,
   type EvalResult,
   type Hit,
   type QueryResult,
} from '@/lib/simulate'
import { cn } from '@/lib/utils'

const NAV = [
   { name: 'Retrieve', icon: MagnifyingGlassIcon, href: '#retrieve' },
   { name: 'Rankings', icon: ScaleIcon, href: '#rankings' },
   { name: 'Evaluate', icon: ChartBarIcon, href: '#evaluate' },
   { name: 'Ingest', icon: ArrowUpTrayIcon, href: '#ingest' },
   { name: 'Documents', icon: DocumentTextIcon, href: '#documents' },
]

/** Side rail following the template's SideNavBar pattern. */
function SideRail() {
   return (
      <div className='hidden flex-shrink-0 md:flex'>
         <div className='flex w-20 flex-col'>
            <div className='flex min-h-0 flex-1 flex-col overflow-hidden bg-gradient-to-b from-primary/40 to-background'>
               <div className='flex items-center justify-center py-4' title='Hybrid RAG Pipeline'>
                  <span className='flex h-10 w-10 items-center justify-center rounded-full bg-background text-primary'>
                     <Squares2X2Icon className='h-6 w-6' aria-hidden='true' />
                  </span>
               </div>
               <nav aria-label='Sections' className='flex flex-col items-center space-y-3 py-6'>
                  {NAV.map(item => (
                     <a
                        key={item.name}
                        href={item.href}
                        title={item.name}
                        className='flex flex-col items-center rounded-3xl bg-background p-3 text-foreground transition-all duration-100 hover:w-3/4 hover:rounded-xl hover:bg-accent hover:text-accent-foreground'
                     >
                        <item.icon className='h-6 w-6' aria-hidden='true' />
                        <span className='sr-only'>{item.name}</span>
                     </a>
                  ))}
               </nav>
            </div>
         </div>
      </div>
   )
}

/** Highlight query terms as React nodes (never HTML string injection). */
function Highlighted({ text, question }: { text: string; question: string }) {
   const terms = [...new Set(tok(question))].sort((a, b) => b.length - a.length)
   if (!terms.length) return <>{text}</>
   const re = new RegExp(
      '\\b(' + terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b',
      'gi'
   )
   const parts: React.ReactNode[] = []
   let last = 0
   let m: RegExpExecArray | null
   let k = 0
   while ((m = re.exec(text)) !== null) {
      if (m.index > last) parts.push(text.slice(last, m.index))
      parts.push(
         <mark key={k++} className='rounded-sm bg-primary/40 px-0.5 text-foreground'>
            {m[0]}
         </mark>
      )
      last = m.index + m[0].length
      if (m[0].length === 0) re.lastIndex++
   }
   if (last < text.length) parts.push(text.slice(last))
   return <>{parts}</>
}

function Lane({
   title,
   sub,
   hits,
   question,
   scoreKey,
   scoreLabel,
   flash,
}: {
   title: string
   sub: string
   hits: Hit[]
   question: string
   scoreKey: 'dense_score' | 'bm25_score' | 'rerank_score'
   scoreLabel: string
   flash: string | null
}) {
   const max = Math.max(...hits.map(h => h[scoreKey] || 0), 0.0001)
   return (
      <section className='min-w-0'>
         <h3 className='text-base font-semibold'>{title}</h3>
         <p className='mb-3 text-xs leading-relaxed text-muted-foreground'>{sub}</p>
         <ScrollArea className='h-[430px] pr-3'>
            <div className='space-y-3'>
               {hits.length === 0 && <p className='text-sm text-muted-foreground'>No matches.</p>}
               {hits.map((h, i) => (
                  <article
                     key={h.chunk_id + i}
                     data-chunk={h.chunk_id}
                     className={cn(
                        'rounded-lg border p-3 transition-shadow',
                        flash === h.chunk_id && 'ring-2 ring-primary'
                     )}
                  >
                     <div className='mb-1 flex items-baseline justify-between gap-2'>
                        <p className='min-w-0 truncate text-xs font-medium'>
                           #{i + 1} {h.title} · {h.section}
                        </p>
                        <span className='flex-none text-xs tabular-nums text-muted-foreground'>
                           {scoreLabel} {(h[scoreKey] || 0).toFixed(3)}
                        </span>
                     </div>
                     <p className='text-sm leading-relaxed text-foreground/85'>
                        <Highlighted text={h.text} question={question} />
                     </p>
                     <Progress
                        className='mt-3 h-1.5'
                        value={Math.min(100, Math.max(4, (100 * (h[scoreKey] || 0)) / max))}
                        aria-label={`${scoreLabel} score`}
                     />
                  </article>
               ))}
            </div>
         </ScrollArea>
      </section>
   )
}

/** Answer text with [chunk_id] citations as clickable numbered badges. */
function AnswerText({
   answer,
   onCite,
}: {
   answer: string
   onCite: (chunkId: string) => void
}) {
   const nums = new Map<string, number>()
   const parts: React.ReactNode[] = []
   const re = /\[([^\]]+::c\d+)\]/g
   let last = 0
   let m: RegExpExecArray | null
   let k = 0
   while ((m = re.exec(answer)) !== null) {
      if (m.index > last) parts.push(answer.slice(last, m.index))
      const cid = m[1]
      if (!nums.has(cid)) nums.set(cid, nums.size + 1)
      parts.push(
         <button
            key={k++}
            type='button'
            title={cid}
            onClick={() => onCite(cid)}
            className='mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-primary px-1 align-super text-[11px] font-bold text-primary-foreground hover:bg-primary/70'
         >
            {nums.get(cid)}
         </button>
      )
      last = m.index + m[0].length
   }
   if (last < answer.length) parts.push(answer.slice(last))
   return <p className='text-base leading-relaxed'>{parts}</p>
}

export default function App() {
   const [question, setQuestion] = useState(
      'How many days of paid annual leave do employees get?'
   )
   const [result, setResult] = useState<QueryResult | null>(null)
   const [apiLive, setApiLive] = useState<boolean | null>(null)
   const [counts, setCounts] = useState<{ docs: number; chunks: number } | null>(null)
   const [evaluation, setEvaluation] = useState<EvalResult | null>(null)
   const [docs, setDocs] = useState<{ title: string; chunks: number }[]>([])
   const [flash, setFlash] = useState<string | null>(null)
   const [error, setError] = useState<string | null>(null)
   const [ingestTitle, setIngestTitle] = useState('')
   const [ingestBody, setIngestBody] = useState('')
   const [apiKey, setApiKey] = useState('')
   const liveRef = useRef(false)

   const ask = useCallback(async (q: string) => {
      if (liveRef.current) {
         try {
            const r = await fetch('/query', {
               method: 'POST',
               headers: { 'Content-Type': 'application/json' },
               // LLM mode: Gemini primary, Groq fallback (then OpenAI /
            // Anthropic if configured); the API falls back to extractive
            // cited answers when no provider key is set or all fail.
            body: JSON.stringify({ question: q, top_k: 4, mode: 'llm' }),
            })
            if (r.ok) {
               setResult(await r.json())
               return
            }
         } catch {
            /* fall through to simulation */
         }
      }
      setResult(simulate(q))
   }, [])

   const refreshSimMeta = useCallback(() => {
      setDocs(simDocuments())
      setCounts({ docs: simDocuments().length, chunks: simChunkCount() })
      setEvaluation(evaluateSim())
   }, [])

   useEffect(() => {
      ;(async () => {
         let live = false
         if (location.protocol.startsWith('http')) {
            try {
               const r = await fetch('/health')
               if (r.ok) {
                  const h = await r.json()
                  live = true
                  liveRef.current = true
                  setCounts({ docs: h.documents, chunks: h.chunks })
                  const ev = await (await fetch('/evaluate')).json()
                  setEvaluation({
                     recall_at_k: ev.recall_at_k,
                     mrr: ev.mrr,
                     citation_support_rate: ev.citation_support_rate,
                     rows: (ev.details || []).map(
                        (d: { expected_title: string; rank_of_expected: number | null }) => ({
                           expected: d.expected_title,
                           rank: d.rank_of_expected,
                        })
                     ),
                  })
                  const dj = await (await fetch('/documents')).json()
                  setDocs(
                     (dj.documents || []).map(
                        (d: { title: string; chunk_count?: number; chunks?: number }) => ({
                           title: d.title,
                           chunks: d.chunk_count ?? d.chunks ?? 0,
                        })
                     )
                  )
               }
            } catch {
               live = false
            }
         }
         setApiLive(live)
         if (!live) refreshSimMeta()
         ask('How many days of paid annual leave do employees get?')
      })()
      // eslint-disable-next-line react-hooks/exhaustive-deps
   }, [])

   const onCite = (cid: string) => {
      setFlash(cid)
      document
         .querySelector(`[data-chunk="${CSS.escape(cid)}"]`)
         ?.scrollIntoView({ behavior: 'smooth', block: 'center' })
      setTimeout(() => setFlash(null), 1600)
   }

   const onIngest = async () => {
      setError(null)
      const title = ingestTitle.trim()
      const body = ingestBody.trim()
      if (!title || !body) {
         setError('Add a title and document text first.')
         return
      }
      if (liveRef.current) {
         try {
            const r = await fetch('/ingest', {
               method: 'POST',
               headers: {
                  'Content-Type': 'application/json',
                  ...(apiKey ? { 'X-API-Key': apiKey } : {}),
               },
               body: JSON.stringify({ title, content: body }),
            })
            if (!r.ok) {
               setError(
                  `Ingest rejected by the API (${r.status}). Nothing was indexed.` +
                     (r.status === 401 ? ' Set the ingest API key below.' : '')
               )
               return
            }
         } catch {
            setError('Could not reach the API. Nothing was indexed.')
            return
         }
      }
      simIngest(title, body)
      if (!liveRef.current) refreshSimMeta()
      setIngestTitle('')
      setIngestBody('')
      ask(question.trim() || 'What does the new document say?')
   }

   const v = result?.verification

   return (
      <div className='flex min-h-screen bg-background text-foreground'>
         <SideRail />
         <main className='mx-auto w-full max-w-6xl min-w-0 px-5 pb-16 pt-6 sm:px-8'>
            <header className='flex flex-wrap items-start justify-between gap-4'>
               <div>
                  <p className='text-xs font-semibold uppercase tracking-widest text-primary'>
                     Production RAG over internal docs
                  </p>
                  <h1 className='mt-2 text-3xl font-bold tracking-tight sm:text-4xl'>
                     Hybrid RAG Pipeline
                  </h1>
                  <p className='mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground'>
                     Dense vectors catch meaning, BM25 catches exact terms — Reciprocal Rank
                     Fusion merges both rankings, a reranker re-scores the shortlist jointly with
                     your question, and every sentence of the answer must cite a chunk that
                     actually supports it. Unsupported claims are flagged, never hidden.
                  </p>
               </div>
               <Badge variant={apiLive ? 'default' : 'secondary'}>
                  {apiLive === null
                     ? 'Checking API…'
                     : apiLive
                       ? `API live${counts ? ` · ${counts.docs} docs · ${counts.chunks} chunks` : ''}`
                       : 'Standalone simulation · same corpus + pipeline'}
               </Badge>
            </header>

            <div className='mt-5 flex flex-wrap gap-x-8 gap-y-2 text-sm'>
               <span>
                  <strong className='text-lg'>{counts?.docs ?? '—'}</strong>{' '}
                  <span className='text-muted-foreground'>internal docs</span>
               </span>
               <span>
                  <strong className='text-lg'>{counts?.chunks ?? '—'}</strong>{' '}
                  <span className='text-muted-foreground'>indexed chunks</span>
               </span>
               <span>
                  <strong className='text-lg'>
                     {evaluation ? evaluation.recall_at_k.toFixed(2) : '—'}
                  </strong>{' '}
                  <span className='text-muted-foreground'>recall@4 (eval)</span>
               </span>
               <span>
                  <strong className='text-lg'>{evaluation ? evaluation.mrr.toFixed(2) : '—'}</strong>{' '}
                  <span className='text-muted-foreground'>MRR (eval)</span>
               </span>
            </div>

            <Separator className='my-6' />

            <section id='retrieve'>
               <form
                  className='flex flex-col gap-3 sm:flex-row'
                  onSubmit={e => {
                     e.preventDefault()
                     const q = question.trim()
                     if (q) ask(q)
                  }}
               >
                  <Label htmlFor='question' className='sr-only'>
                     Ask a question about the internal documents
                  </Label>
                  <Input
                     id='question'
                     maxLength={1000}
                     autoComplete='off'
                     value={question}
                     onChange={e => setQuestion(e.target.value)}
                     className='h-11 flex-1 text-base'
                  />
                  <Button type='submit' size='lg'>
                     Retrieve + Answer
                  </Button>
               </form>
               <div className='mt-3 flex flex-wrap gap-2'>
                  {SAMPLE_QS.map(q => (
                     <Button
                        key={q}
                        type='button'
                        variant='outline'
                        size='sm'
                        className='h-auto whitespace-normal rounded-full py-1 text-left text-xs text-muted-foreground'
                        onClick={() => {
                           setQuestion(q)
                           ask(q)
                        }}
                     >
                        {q}
                     </Button>
                  ))}
               </div>
            </section>

            {error && (
               <Alert variant='destructive' className='mt-5'>
                  <AlertTitle>Something needs attention</AlertTitle>
                  <AlertDescription>{error}</AlertDescription>
               </Alert>
            )}

            <section className='mt-6' aria-label='Grounded answer'>
               {result ? (
                  <Card>
                     <CardHeader className='pb-3'>
                        <CardTitle className='text-sm uppercase tracking-widest text-primary'>
                           Grounded answer
                        </CardTitle>
                     </CardHeader>
                     <CardContent>
                        <AnswerText answer={result.answer} onCite={onCite} />
                        <div className='mt-4 flex flex-wrap gap-2'>
                           <Badge variant={v && v.unsupported === 0 ? 'default' : 'destructive'}>
                              Citation check: {v?.supported ?? 0} supported ·{' '}
                              {v?.unsupported ?? 0} unsupported
                           </Badge>
                           <Badge variant='outline'>
                              {apiLive ? 'FastAPI backend' : 'JS simulation (same corpus)'}
                           </Badge>
                           {result.mode && (
                              <Badge variant='outline'>Answer mode: {result.mode}</Badge>
                           )}
                        </div>
                     </CardContent>
                  </Card>
               ) : (
                  <div className='space-y-2'>
                     <Skeleton className='h-6 w-40' />
                     <Skeleton className='h-24 w-full' />
                  </div>
               )}
            </section>

            {result && (
               <section id='rankings' className='mt-8 grid gap-8 lg:grid-cols-3'>
                  <Lane
                     title='Dense ranking'
                     sub='Cosine over hashing TF-IDF vectors — meaning-level match.'
                     hits={result.dense_ranking}
                     question={result.question}
                     scoreKey='dense_score'
                     scoreLabel='cos'
                     flash={flash}
                  />
                  <Lane
                     title='BM25 ranking'
                     sub='Exact-term relevance with length normalisation (k1=1.5, b=0.75).'
                     hits={result.bm25_ranking}
                     question={result.question}
                     scoreKey='bm25_score'
                     scoreLabel='bm25'
                     flash={flash}
                  />
                  <Lane
                     title='Hybrid → reranked'
                     sub='RRF fusion (k=60), then joint query×chunk reranking. This feeds the answer.'
                     hits={result.results}
                     question={result.question}
                     scoreKey='rerank_score'
                     scoreLabel='rerank'
                     flash={flash}
                  />
               </section>
            )}

            <Separator className='my-8' />

            <Tabs defaultValue='evaluate'>
               <TabsList>
                  <TabsTrigger value='evaluate'>Evaluation</TabsTrigger>
                  <TabsTrigger value='ingest'>Ingest</TabsTrigger>
                  <TabsTrigger value='documents'>Documents</TabsTrigger>
               </TabsList>

               <TabsContent value='evaluate' id='evaluate'>
                  <Card>
                     <CardHeader>
                        <CardTitle>Evaluation · 10-question QA set</CardTitle>
                        <CardDescription>
                           Recall@4, MRR and citation support. Small clean corpus — a correctness
                           smoke test, not a benchmark.
                        </CardDescription>
                     </CardHeader>
                     <CardContent>
                        <div className='mb-4 flex flex-wrap gap-8'>
                           <div>
                              <p className='text-2xl font-bold'>
                                 {evaluation ? evaluation.recall_at_k.toFixed(2) : '—'}
                              </p>
                              <p className='text-xs uppercase tracking-wide text-muted-foreground'>
                                 Recall@4
                              </p>
                           </div>
                           <div>
                              <p className='text-2xl font-bold'>
                                 {evaluation ? evaluation.mrr.toFixed(2) : '—'}
                              </p>
                              <p className='text-xs uppercase tracking-wide text-muted-foreground'>
                                 MRR
                              </p>
                           </div>
                           <div>
                              <p className='text-2xl font-bold'>
                                 {evaluation?.citation_support_rate != null
                                    ? evaluation.citation_support_rate.toFixed(2)
                                    : '—'}
                              </p>
                              <p className='text-xs uppercase tracking-wide text-muted-foreground'>
                                 Citation support
                              </p>
                           </div>
                        </div>
                        <Table>
                           <TableHeader>
                              <TableRow>
                                 <TableHead>Expected document</TableHead>
                                 <TableHead className='text-right'>Rank of expected</TableHead>
                              </TableRow>
                           </TableHeader>
                           <TableBody>
                              {(evaluation?.rows || []).map((r, i) => (
                                 <TableRow key={i}>
                                    <TableCell>{r.expected}</TableCell>
                                    <TableCell className='text-right tabular-nums'>
                                       {r.rank ?? '—'}
                                    </TableCell>
                                 </TableRow>
                              ))}
                           </TableBody>
                        </Table>
                     </CardContent>
                  </Card>
               </TabsContent>

               <TabsContent value='ingest' id='ingest'>
                  <Card>
                     <CardHeader>
                        <CardTitle>Ingest a document</CardTitle>
                        <CardDescription>
                           Markdown headings become sections. Size caps and the optional ingest API
                           key are enforced by the backend.
                        </CardDescription>
                     </CardHeader>
                     <CardContent className='space-y-3'>
                        <div className='space-y-1.5'>
                           <Label htmlFor='ingestTitle'>Document title</Label>
                           <Input
                              id='ingestTitle'
                              maxLength={200}
                              placeholder='e.g. Parking Policy'
                              value={ingestTitle}
                              onChange={e => setIngestTitle(e.target.value)}
                           />
                        </div>
                        <div className='space-y-1.5'>
                           <Label htmlFor='ingestBody'>Content</Label>
                           <Textarea
                              id='ingestBody'
                              maxLength={200000}
                              rows={5}
                              className='h-auto'
                              placeholder={
                                 '# Parking\n## Permits\nEmployee parking permits cost 500 rupees per month…'
                              }
                              value={ingestBody}
                              onChange={e => setIngestBody(e.target.value)}
                           />
                        </div>
                        <div className='space-y-1.5'>
                           <Label htmlFor='apiKey'>Ingest API key (only if INGEST_API_KEY is set)</Label>
                           <Input
                              id='apiKey'
                              type='password'
                              autoComplete='off'
                              value={apiKey}
                              onChange={e => setApiKey(e.target.value)}
                           />
                        </div>
                        <Button type='button' variant='secondary' onClick={onIngest}>
                           Ingest + re-index
                        </Button>
                     </CardContent>
                  </Card>
               </TabsContent>

               <TabsContent value='documents' id='documents'>
                  <Card>
                     <CardHeader>
                        <CardTitle>Indexed documents</CardTitle>
                     </CardHeader>
                     <CardContent>
                        <Table>
                           <TableHeader>
                              <TableRow>
                                 <TableHead>Document</TableHead>
                                 <TableHead className='text-right'>Chunks</TableHead>
                              </TableRow>
                           </TableHeader>
                           <TableBody>
                              {docs.map((d, i) => (
                                 <TableRow key={i}>
                                    <TableCell>{d.title}</TableCell>
                                    <TableCell className='text-right tabular-nums'>
                                       {d.chunks}
                                    </TableCell>
                                 </TableRow>
                              ))}
                           </TableBody>
                        </Table>
                     </CardContent>
                  </Card>
               </TabsContent>
            </Tabs>

            <footer className='mt-10 border-t pt-4 text-xs leading-relaxed text-muted-foreground'>
               FastAPI backend · <code>POST /query</code> <code>POST /ingest</code>{' '}
               <code>GET /documents</code> <code>GET /evaluate</code> <code>GET /health</code> ·
               Grounded LLM answers via Gemini (primary) with Groq fallback — then OpenAI /
               Claude if configured — or extractive cited answers with no API key;
               sentence-transformers, ChromaDB / Qdrant and Cohere rerank are optional adapters —
               see README. UI built from the nicoburniske/muse-frontend template components
               (GPL-3.0, see frontend/LICENSE.muse-frontend).
            </footer>
         </main>
      </div>
   )
}
