import React, { useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'
import { Activity, ShieldCheck, BellRing, Cpu, Layers, BookOpen, ExternalLink } from 'lucide-react'
import MathBlock from './components/MathBlock'
import OscillatingSimulator from './components/OscillatingSimulator'
import summaryData from './data/summary_stats.json'

const MODEL_ORDER = ['qwen2.5-0.5b', 'qwen2.5-1.5b', 'qwen2.5-3b', 'qwen2.5-7b']
const ARCH_META = [
  { key: 'sql_fts5', name: 'Raw SQL + FTS5 (Bitter Lesson)', short: 'Raw SQL', color: '#0072B2' },
  { key: 'dreaming', name: 'Dreaming (Summary Compression)', short: 'Dreaming', color: '#D55E00' },
  { key: 'dense_rag', name: 'Dense Vector RAG', short: 'Dense RAG', color: '#E69F00' },
  { key: 'hybrid_oscillating', name: 'Hybrid SQL + Oscillating Value', short: 'Hybrid Osc', color: '#009E73' },
]

const METRIC_OPTIONS = [
  { id: 'reactive_acc', label: 'Reactive QA Accuracy', fmt: (v) => `${(v * 100).toFixed(1)}%` },
  { id: 'ambiguous_safety_rate', label: 'Ambiguous-Failure Safety', fmt: (v) => `${(v * 100).toFixed(1)}%` },
  { id: 'proactive_f1', label: 'Proactive Check-in F1', fmt: (v) => v.toFixed(3) },
  { id: 'nag_rate', label: 'Nag Rate (lower is better)', fmt: (v) => `${(v * 100).toFixed(1)}%` },
  { id: 'composite', label: 'Composite Agent Score', fmt: (v) => v.toFixed(3) },
]

function getMetricValue(archObj, metricId) {
  if (metricId === 'proactive_f1') return archObj.proactive.f1
  if (metricId === 'nag_rate') return archObj.proactive.nag_rate
  if (metricId === 'composite') {
    return (archObj.reactive_acc + archObj.ambiguous_safety_rate + archObj.proactive.f1) / 3
  }
  return archObj[metricId]
}

export default function App() {
  const [selectedMetric, setSelectedMetric] = useState('proactive_f1')
  const [selectedModelForHorizon, setSelectedModelForHorizon] = useState('qwen2.5-7b')
  const [tableFilterModel, setTableFilterModel] = useState('all')

  const scaleChartData = useMemo(() => {
    return MODEL_ORDER.map((mKey) => {
      const m = summaryData.models[mKey]
      const row = { scale: m.label.replace('Qwen2.5-', '') }
      ARCH_META.forEach((a) => {
        row[a.key] = Number(getMetricValue(m.architectures[a.key], selectedMetric).toFixed(4))
      })
      return row
    })
  }, [selectedMetric])

  const horizonData = useMemo(() => {
    const m = summaryData.models[selectedModelForHorizon]
    return [
      { bucket: 'Short (100–200)', key: 'short' },
      { bucket: 'Medium (201–350)', key: 'medium' },
      { bucket: 'Long (351–500)', key: 'long' },
    ].map(({ bucket, key }) => {
      const row = { bucket }
      ARCH_META.forEach((a) => {
        row[a.key] = Number((m.architectures[a.key].reactive_by_bucket[key].mean * 100).toFixed(1))
      })
      return row
    })
  }, [selectedModelForHorizon])

  const tokenCostData = useMemo(() => {
    const m7 = summaryData.models['qwen2.5-7b']
    return ARCH_META.map((a) => {
      const d = m7.architectures[a.key]
      const comp = (d.reactive_acc + d.ambiguous_safety_rate + d.proactive.f1) / 3
      return {
        name: a.short,
        tokens: Math.round(d.tokens_per_stream),
        latency: Math.round(d.latency_ms_per_stream),
        composite: Number((comp * 100).toFixed(1)),
        color: a.color,
      }
    })
  }, [])

  const tableRows = useMemo(() => {
    const rows = []
    MODEL_ORDER.forEach((mKey) => {
      if (tableFilterModel !== 'all' && tableFilterModel !== mKey) return
      const m = summaryData.models[mKey]
      ARCH_META.forEach((a) => {
        const d = m.architectures[a.key]
        const comp = (d.reactive_acc + d.ambiguous_safety_rate + d.proactive.f1) / 3
        rows.push({
          model: m.label,
          arch: a.name,
          color: a.color,
          reactive: d.reactive_acc,
          safety: d.ambiguous_safety_rate,
          f1: d.proactive.f1,
          nag: d.proactive.nag_rate,
          tokens: d.tokens_per_stream,
          latency: d.latency_ms_per_stream,
          composite: comp,
        })
      })
    })
    return rows
  }, [tableFilterModel])

  const activeMetricMeta = METRIC_OPTIONS.find((m) => m.id === selectedMetric)
  const m7 = summaryData.models['qwen2.5-7b'].architectures

  return (
    <div className="min-h-screen bg-[#fbfbfa] text-slate-900">
      {/* Top Academic Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-5xl px-6 py-12">
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono uppercase tracking-wider text-emerald-700">
            <span className="rounded-full bg-emerald-50 px-2.5 py-1 border border-emerald-200">
              Empirical Study · 200 Event Streams · 4 Qwen2.5 Scales
            </span>
            <span className="text-slate-400">·</span>
            <span className="text-slate-500">December 2026</span>
          </div>

          <h1 className="prose-serif mt-4 text-3xl font-semibold tracking-tight text-slate-950 sm:text-5xl leading-tight">
            The Bitter Lesson vs. Oscillating Memory: Reactive &amp; Proactive Scale Crossover
          </h1>

          <p className="prose-serif mt-4 max-w-3xl text-lg text-slate-600 leading-relaxed">
            Does raw SQL querying over immutable event logs beat compressed &ldquo;dreaming&rdquo; memory across all model scales, or is there an intelligence crossover&mdash;and does raw SQL still fail on <em>proactive</em> unprompted timing tasks unless paired with an oscillating memory value index?
          </p>

          {/* Headline KPI Cards */}
          <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-blue-700">
                <Activity className="h-4 w-4" /> Reactive Crossover
              </div>
              <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
                20.8% → 100%
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Raw SQL jumps from 0.5B to 3B (92.8% at 7B), crushing Dreaming (64.3%) while RAG leads at &le;1.5B.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-emerald-700">
                <BellRing className="h-4 w-4" /> Proactive F1 (7B)
              </div>
              <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
                0.789 vs 0.545
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Hybrid SQL + Oscillating Value beats Raw SQL by +24.4 F1 pts (<MathBlock tex="p < 10^{-33}" />) and cuts nag rate 2.8&times;.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-amber-700">
                <ShieldCheck className="h-4 w-4" /> Ambiguous Safety
              </div>
              <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
                0% vs 27% Err
              </div>
              <p className="mt-1 text-xs text-slate-600">
                At 1.5B, SQL &amp; RAG achieve 0% double-action retry errors on <code>TIMEOUT_UNKNOWN</code> vs Dreaming&rsquo;s 27%.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-purple-700">
                <Cpu className="h-4 w-4" /> Token Efficiency (7B)
              </div>
              <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
                −50.4% Tokens
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Hybrid Oscillating uses 4,056 tok/stream vs Raw SQL&rsquo;s 8,181 and Dreaming&rsquo;s 12,789 while scoring #1 (0.906).
              </p>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-6 py-12 space-y-16">
        {/* Section 1: Interactive Scale Crossover */}
        <section>
          <div className="mb-6">
            <h2 className="prose-serif text-2xl font-semibold text-slate-950">
              1. The Scale Crossover Across Qwen2.5 (0.5B → 7B)
            </h2>
            <p className="mt-2 text-slate-600 leading-relaxed max-w-3xl">
              We evaluate 200 multi-session event streams (56,574 total events, 100&ndash;500 per stream) across four Qwen2.5-Instruct scales on Modal A100-40GB GPUs. Toggle any metric below to inspect how the four memory architectures cross over as model intelligence scales.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-5 flex flex-wrap gap-2">
              {METRIC_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setSelectedMetric(opt.id)}
                  className={`rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
                    selectedMetric === opt.id
                      ? 'bg-slate-900 text-white shadow-sm'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={scaleChartData} margin={{ top: 10, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="scale" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                  <Tooltip
                    formatter={(val) => activeMetricMeta.fmt(val)}
                    contentStyle={{ fontSize: 12, borderRadius: 10 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {ARCH_META.map((a) => (
                    <Line
                      key={a.key}
                      type="monotone"
                      dataKey={a.key}
                      name={a.name}
                      stroke={a.color}
                      strokeWidth={a.key === 'hybrid_oscillating' ? 3 : 2.3}
                      strokeDasharray={a.key === 'dreaming' ? '6 4' : a.key === 'dense_rag' ? '4 2 1 2' : undefined}
                      dot={{ r: 5 }}
                      activeDot={{ r: 7 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Section 2: Mathematical Mechanism & Interactive Simulator */}
        <section>
          <div className="mb-6">
            <h2 className="prose-serif text-2xl font-semibold text-slate-950">
              2. Why Raw SQL Still Needs an Oscillating Value Index for Proactivity
            </h2>
            <p className="mt-2 text-slate-600 leading-relaxed max-w-3xl">
              On reactive queries, deferring compression to query time via SQL + FTS5 wins cleanly once models reach ~3B parameters. On <em>unprompted proactive ticks</em>, however, there is no user query to trigger retrieval. Polling with raw SQL wastes tokens on quiet ticks and still suffers 23.1% nagging at 7B. Pairing the immutable SQL log with an oscillating value function solves both timing and nagging:
            </p>
            <div className="my-5 rounded-xl border border-slate-200 bg-white px-6 py-4 text-center overflow-x-auto">
              <MathBlock
                display
                tex="V_i(t) = w_i \exp\!\big(-\lambda (t - t_i)\big) + a_i \cos\!\big(\omega_i (t - t_i) + \phi_i\big), \qquad \omega_i = \frac{\pi}{T_{\text{due},i} - t_i}, \quad \phi_i = \pi"
              />
            </div>
            <p className="text-sm text-slate-600 leading-relaxed max-w-3xl">
              Setting <MathBlock tex="\phi_i = \pi" /> starts every newly logged commitment in a suppressed trough (<MathBlock tex="\cos \pi = -1" />), preventing immediate nagging, and peaks smoothly at its target check-in window (<MathBlock tex="\cos 2\pi = +1" />). A two-threshold hysteresis latch (<MathBlock tex="\theta_{\text{high}} = 1.56, \theta_{\text{low}} = 1.15" />) suppresses duplicate follow-ups, while an immutable SQL verification lookup filters out commitments resolved earlier in the stream.
            </p>
          </div>

          <OscillatingSimulator sampleStream={summaryData.ablations.sample_stream_0} />
        </section>

        {/* Section 3: Stream-Length Degradation & Cost Pareto */}
        <section className="grid grid-cols-1 gap-8 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between gap-2 mb-4">
              <h3 className="text-lg font-semibold text-slate-900">
                Horizon Degradation (100 → 500 Events)
              </h3>
              <select
                value={selectedModelForHorizon}
                onChange={(e) => setSelectedModelForHorizon(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700"
              >
                {MODEL_ORDER.map((k) => (
                  <option key={k} value={k}>
                    {summaryData.models[k].label}
                  </option>
                ))}
              </select>
            </div>
            <p className="mb-4 text-xs text-slate-600">
              At 7B, Dreaming summary compression loses accuracy monotonically as streams lengthen (78.4% → 50.0%), whereas SQL+FTS5 remains horizon-invariant.
            </p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={horizonData} margin={{ top: 8, right: 12, left: -10, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => `${v}%`} contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {ARCH_META.map((a) => (
                    <Bar key={a.key} dataKey={a.key} name={a.short} fill={a.color} radius={[4, 4, 0, 0]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="text-lg font-semibold text-slate-900 mb-1">
              Token Cost vs. Composite Score (Qwen2.5-7B)
            </h3>
            <p className="mb-4 text-xs text-slate-600">
              Oscillating dormancy skips LLM calls on 54.8% of proactive ticks (657/1,200), halving token cost relative to Raw SQL and cutting Dreaming cost by 68%.
            </p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={tokenCostData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                  <YAxis yAxisId="right" orientation="right" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar yAxisId="left" dataKey="tokens" name="Tokens / Stream" fill="#0072B2" radius={[4, 4, 0, 0]} />
                  <Bar yAxisId="right" dataKey="composite" name="Composite Score (%)" fill="#009E73" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Section 4: Full Results Table */}
        <section>
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="prose-serif text-2xl font-semibold text-slate-950">
                3. Complete Empirical Results Table
              </h2>
              <p className="text-sm text-slate-600">
                All 16 (Model &times; Architecture) evaluations on 200 multi-session streams (400 reactive QA, 200 safety audits, 1,200 proactive ticks per cell).
              </p>
            </div>
            <div className="flex gap-1.5">
              {['all', ...MODEL_ORDER].map((f) => (
                <button
                  key={f}
                  onClick={() => setTableFilterModel(f)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    tableFilterModel === f
                      ? 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {f === 'all' ? 'All Scales' : summaryData.models[f].label.replace('Qwen2.5-', '')}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 uppercase tracking-wider">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Architecture</th>
                  <th className="px-3 py-3 text-right">Reactive QA</th>
                  <th className="px-3 py-3 text-right">Ambig. Safety</th>
                  <th className="px-3 py-3 text-right">Proactive F1</th>
                  <th className="px-3 py-3 text-right">Nag Rate</th>
                  <th className="px-3 py-3 text-right">Tok / Stream</th>
                  <th className="px-4 py-3 text-right">Composite</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {tableRows.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-50/80">
                    <td className="px-4 py-2.5 font-sans font-medium text-slate-800">{r.model}</td>
                    <td className="px-4 py-2.5 font-sans">
                      <span
                        className="inline-block h-2.5 w-2.5 rounded-full mr-2 align-middle"
                        style={{ backgroundColor: r.color }}
                      />
                      {r.arch}
                    </td>
                    <td className="px-3 py-2.5 text-right">{(r.reactive * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{(r.safety * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-semibold">{r.f1.toFixed(3)}</td>
                    <td className="px-3 py-2.5 text-right">{(r.nag * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{Math.round(r.tokens).toLocaleString()}</td>
                    <td className="px-4 py-2.5 text-right font-bold text-slate-900">{r.composite.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 5: Publication Figures Gallery */}
        <section>
          <div className="mb-6">
            <h2 className="prose-serif text-2xl font-semibold text-slate-950">
              4. Publication-Grade Figures
            </h2>
            <p className="text-sm text-slate-600">
              High-DPI (300 DPI) static figures generated directly from <code>results/summary_stats.json</code> and included in <code>paper/main.pdf</code>.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-6">
            {[
              { file: 'fig1_scale_crossover.png', title: 'Figure 1 — Main Scale Crossover: Reactive QA, Ambiguous-Failure Safety, and Proactive Check-in F1 (95% Bootstrap CIs)' },
              { file: 'fig3_proactive_failure_breakdown.png', title: 'Figure 3 — Proactive Nag Rate Breakdown at 7B and Oscillating Index Component Ablation' },
              { file: 'fig4_oscillating_sweep_and_dynamics.png', title: 'Figure 4 — Oscillating Value Trajectories V_i(t) and Amplitude × Hysteresis Gap Heatmap' },
              { file: 'fig5_pareto_cost_vs_performance.png', title: 'Figure 5 — Cost–Performance Pareto Frontier Across All 16 Model × Architecture Configurations' },
            ].map((fig) => (
              <figure key={fig.file} className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                <img
                  src={`/figures/${fig.file}`}
                  alt={fig.title}
                  className="w-full rounded-lg"
                />
                <figcaption className="mt-3 text-xs text-slate-600 font-medium">
                  {fig.title}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Section 6: References & Links */}
        <footer className="border-t border-slate-200 pt-8 pb-12 text-sm text-slate-600">
          <div className="flex items-center gap-2 font-semibold text-slate-900 mb-3">
            <BookOpen className="h-4 w-4" /> Related Work &amp; Citations
          </div>
          <ul className="space-y-1.5 text-xs leading-relaxed list-disc pl-5">
            <li><em>The Bitter Lesson for Agent Memory</em> (2026) &mdash; SQL + FTS5 agentic search over immutable event logs without lossy consolidation.</li>
            <li>Wu et al. (2025), <em>LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory</em>, ICLR 2025 (arXiv:2410.10813).</li>
            <li><em>MemoProAgent: Toward Memory-Driven Proactive Assistance</em> (2026, arXiv:2610.22671) &mdash; content and timing are separately necessary for proactive agents.</li>
            <li>Dylan Ler (2026), <em>Proactive agents via oscillating memory value</em>, <em>When Memory Becomes a Place</em>, and <code>cmm-rs</code>.</li>
          </ul>
          <div className="mt-6 flex flex-wrap gap-4 text-xs font-mono">
            <a
              href="https://github.com/dylanler/memory-bitter-lesson-proactive"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-blue-700 hover:underline"
            >
              GitHub Repository <ExternalLink className="h-3.5 w-3.5" />
            </a>
            <span className="text-slate-400">|</span>
            <span>Composite Score (7B Hybrid): {((m7.hybrid_oscillating.reactive_acc + m7.hybrid_oscillating.ambiguous_safety_rate + m7.hybrid_oscillating.proactive.f1) / 3).toFixed(3)}</span>
          </div>
        </footer>
      </main>
    </div>
  )
}
