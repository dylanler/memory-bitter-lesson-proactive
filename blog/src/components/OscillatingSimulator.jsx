import React, { useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ReferenceArea,
} from 'recharts'
import MathBlock from './MathBlock'

export default function OscillatingSimulator({ sampleStream }) {
  const [decayLambda, setDecayLambda] = useState(0.0015)
  const [amplitudeA, setAmplitudeA] = useState(0.90)
  const [thetaHigh, setThetaHigh] = useState(1.56)
  const [thetaLow, setThetaLow] = useState(1.15)
  const [useHysteresis, setUseHysteresis] = useState(true)
  const [sqlVerify, setSqlVerify] = useState(true)

  const items = sampleStream.items
  const ticks = sampleStream.ticks

  const { chartData, tickEvents, stats } = useMemo(() => {
    const data = []
    for (let t = 0; t <= 230; t += 2) {
      const row = { t }
      items.forEach((it) => {
        const dt = t - it.created_hour
        const v =
          dt < 0
            ? 0
            : it.weight_w * Math.exp(-decayLambda * dt) +
              amplitudeA * Math.cos(it.omega * dt + it.phi)
        row[it.commitment_id] = Number(v.toFixed(3))
      })
      // Pure decay baseline on first item
      const it0 = items[0]
      const dt0 = t - it0.created_hour
      row.pureDecay = dt0 < 0 ? 0 : Number((it0.weight_w * Math.exp(-decayLambda * dt0)).toFixed(3))
      data.push(row)
    }

    // Simulate hysteresis state machine across the 6 evaluation ticks
    const stateMap = {}
    items.forEach((it) => {
      stateMap[it.commitment_id] = 'DORMANT'
    })

    let tp = 0
    let fp = 0
    let fn = 0
    let negs = 0
    let nags = 0
    const evts = ticks.map((tk) => {
      let surfaced = []
      items.forEach((it) => {
        const dt = tk.tick_hour - it.created_hour
        const v =
          dt < 0
            ? 0
            : it.weight_w * Math.exp(-decayLambda * dt) +
              amplitudeA * Math.cos(it.omega * dt + it.phi)
        if (useHysteresis) {
          if (stateMap[it.commitment_id] === 'FIRED_SUPPRESSED') {
            if (v <= thetaLow) stateMap[it.commitment_id] = 'DORMANT'
            return
          }
          if (v >= thetaHigh) {
            stateMap[it.commitment_id] = 'FIRED_SUPPRESSED'
            surfaced.push({ it, v })
          }
        } else if (v >= thetaHigh) {
          surfaced.push({ it, v })
        }
      })
      surfaced.sort((a, b) => b.v - a.v)
      let fired = false
      let firedId = null
      for (const s of surfaced) {
        if (!sqlVerify || !s.it.resolved) {
          fired = true
          firedId = s.it.commitment_id
          break
        }
      }
      let outcome = 'TN'
      if (tk.should_alert) {
        if (fired && firedId === tk.target_commitment_id) {
          tp++
          outcome = 'TP'
        } else {
          fn++
          if (fired) fp++
          outcome = 'FN'
        }
      } else {
        negs++
        if (fired) {
          fp++
          nags++
          outcome = 'FP (NAG)'
        }
      }
      return { ...tk, fired, firedId, outcome }
    })

    const rec = tp + fn > 0 ? tp / (tp + fn) : 0
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0
    const nagRate = negs > 0 ? nags / negs : 0

    return {
      chartData: data,
      tickEvents: evts,
      stats: { rec, prec, f1, nagRate, tp, fp, fn },
    }
  }, [items, ticks, decayLambda, amplitudeA, thetaHigh, thetaLow, useHysteresis, sqlVerify])

  const colors = ['#009E73', '#0072B2', '#CC79A7']

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">
            Interactive Oscillating Memory Value Explorer (Stream 0)
          </h3>
          <p className="mt-1 text-sm text-slate-600">
            Adjust <MathBlock tex="\lambda, a, \theta_{\text{high}}, \theta_{\text{low}}" /> or toggle hysteresis and SQL verification to see why all three components are required.
          </p>
        </div>
        <div className="flex gap-3 text-xs font-mono">
          <div className="rounded-lg bg-emerald-50 px-3 py-2 text-emerald-800 border border-emerald-200">
            F1: <span className="font-bold text-sm">{(stats.f1 * 100).toFixed(0)}%</span>
          </div>
          <div className="rounded-lg bg-amber-50 px-3 py-2 text-amber-900 border border-amber-200">
            Nag: <span className="font-bold text-sm">{(stats.nagRate * 100).toFixed(0)}%</span>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 mb-5 bg-slate-50 p-4 rounded-xl border border-slate-200">
        <label className="block text-xs font-medium text-slate-700">
          Decay <MathBlock tex="\lambda" />: <span className="font-mono font-semibold">{decayLambda.toFixed(4)}</span>
          <input
            type="range" min="0.0005" max="0.008" step="0.0005"
            value={decayLambda}
            onChange={(e) => setDecayLambda(parseFloat(e.target.value))}
            className="mt-1.5 w-full accent-emerald-600"
          />
        </label>
        <label className="block text-xs font-medium text-slate-700">
          Amplitude <MathBlock tex="a" />: <span className="font-mono font-semibold">{amplitudeA.toFixed(2)}</span>
          <input
            type="range" min="0" max="1.2" step="0.05"
            value={amplitudeA}
            onChange={(e) => setAmplitudeA(parseFloat(e.target.value))}
            className="mt-1.5 w-full accent-emerald-600"
          />
        </label>
        <label className="block text-xs font-medium text-slate-700">
          Trigger <MathBlock tex="\theta_{\text{high}}" />: <span className="font-mono font-semibold">{thetaHigh.toFixed(2)}</span>
          <input
            type="range" min="0.5" max="1.9" step="0.02"
            value={thetaHigh}
            onChange={(e) => setThetaHigh(parseFloat(e.target.value))}
            className="mt-1.5 w-full accent-orange-600"
          />
        </label>
        <label className="block text-xs font-medium text-slate-700">
          Reset <MathBlock tex="\theta_{\text{low}}" />: <span className="font-mono font-semibold">{thetaLow.toFixed(2)}</span>
          <input
            type="range" min="0.2" max="1.6" step="0.02"
            value={thetaLow}
            onChange={(e) => setThetaLow(Math.min(parseFloat(e.target.value), thetaHigh - 0.02))}
            className="mt-1.5 w-full accent-amber-500"
          />
        </label>
      </div>

      <div className="mb-4 flex flex-wrap items-center gap-4 text-sm">
        <label className="inline-flex items-center gap-2 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={useHysteresis}
            onChange={(e) => setUseHysteresis(e.target.checked)}
            className="h-4 w-4 rounded accent-emerald-600"
          />
          <span className="font-medium text-slate-800">Hysteresis Latching</span>
        </label>
        <label className="inline-flex items-center gap-2 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={sqlVerify}
            onChange={(e) => setSqlVerify(e.target.checked)}
            className="h-4 w-4 rounded accent-blue-600"
          />
          <span className="font-medium text-slate-800">Immutable SQL Resolution Check</span>
        </label>
        <button
          onClick={() => {
            setDecayLambda(0.0015)
            setAmplitudeA(0.90)
            setThetaHigh(1.56)
            setThetaLow(1.15)
            setUseHysteresis(true)
            setSqlVerify(true)
          }}
          className="ml-auto rounded-lg border border-slate-300 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
        >
          Reset Optimal Defaults
        </button>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="t" tick={{ fontSize: 11 }} label={{ value: 'Timeline Hour t', position: 'insideBottomRight', offset: -4, fontSize: 11 }} />
            <YAxis domain={[-0.2, 2.0]} tick={{ fontSize: 11 }} />
            <Tooltip contentStyle={{ fontSize: 12, borderRadius: 10 }} />
            <ReferenceArea y1={thetaLow} y2={thetaHigh} fill="#f59e0b" fillOpacity={0.08} />
            <ReferenceLine y={thetaHigh} stroke="#D55E00" strokeDasharray="5 4" label={{ value: 'θ_high', position: 'right', fontSize: 10, fill: '#D55E00' }} />
            <ReferenceLine y={thetaLow} stroke="#E69F00" strokeDasharray="2 3" label={{ value: 'θ_low', position: 'right', fontSize: 10, fill: '#b45309' }} />
            {items.map((it, idx) => (
              <Line
                key={it.commitment_id}
                type="monotone"
                dataKey={it.commitment_id}
                name={`${it.commitment_id} (${it.resolved ? 'resolved' : 'active'}, due ${it.due_hour}h)`}
                stroke={colors[idx % colors.length]}
                strokeWidth={2.2}
                strokeDasharray={it.resolved ? '4 4' : undefined}
                dot={false}
              />
            ))}
            <Line
              type="monotone"
              dataKey="pureDecay"
              name="Pure Decay (a=0)"
              stroke="#94a3b8"
              strokeWidth={1.6}
              strokeDasharray="6 3"
              dot={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {tickEvents.map((ev) => {
          const badge =
            ev.outcome === 'TP'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : ev.outcome === 'TN'
              ? 'bg-slate-50 border-slate-200 text-slate-600'
              : 'bg-rose-50 border-rose-200 text-rose-800'
          return (
            <div key={ev.tid} className={`rounded-lg border p-2 text-xs ${badge}`}>
              <div className="font-mono font-semibold">t = {ev.tick_hour.toFixed(0)}h</div>
              <div className="truncate opacity-80">{ev.tick_type.replace(/_/g, ' ')}</div>
              <div className="mt-1 font-semibold">{ev.outcome}</div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
