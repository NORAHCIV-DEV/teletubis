import { useEffect, useMemo, useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts';
import { AlertTriangle, BarChart3, CheckCircle2, Database, Target } from 'lucide-react';

const API = 'http://localhost:8000/resultados';
const BAND_COLORS = ['#22c55e', '#f59e0b', '#f97316', '#ef4444'];

const porcentaje = (value) => value == null ? '—' : `${Number(value).toFixed(1)} %`;
const numero = (value) => Number(value || 0).toLocaleString('es-BO');

function Matrix({ data }) {
  const cells = [
    { row: 'Real: sin evento', col: 'Pred.: sin evento', value: data[0][0], kind: 'correct' },
    { row: 'Real: sin evento', col: 'Pred.: evento', value: data[0][1], kind: 'miss' },
    { row: 'Real: evento', col: 'Pred.: sin evento', value: data[1][0], kind: 'miss' },
    { row: 'Real: evento', col: 'Pred.: evento', value: data[1][1], kind: 'correct' },
  ];
  return <div className="confusion-table" role="table" aria-label="Matriz de confusión">
    <div className="confusion-axis" role="row"><span>Valor real ↓</span><strong>Predicción del modelo →</strong></div>
    <div className="confusion-head" role="row"><span></span><strong>Sin evento</strong><strong>Evento</strong></div>
    {['Sin evento', 'Evento'].map((label, row) => <div className="confusion-row" role="row" key={label}>
      <strong role="rowheader">{label}</strong>
      {data[row].map((value, col) => <span
        className={`confusion-cell ${row === col ? 'confusion-correct' : 'confusion-error'}`}
        role="cell" key={`${row}-${col}`} title={cells[row * 2 + col].row + ' · ' + cells[row * 2 + col].col}
      >{numero(value)}</span>)}
    </div>)}
    <p className="chart-note">Los errores se muestran en ámbar y los aciertos en azul para distinguirlos por posición y color.</p>
  </div>;
}

export default function Resultados() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    fetch(API, { signal: controller.signal })
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
        setData(body);
      })
      .catch((err) => { if (err.name !== 'AbortError') setError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  const metrics = useMemo(() => data ? [
    { nombre: 'Exactitud', valor: data.metricas.accuracy },
    { nombre: 'F1 macro', valor: data.metricas.f1_macro },
    { nombre: 'Precisión', valor: data.metricas.precision },
    { nombre: 'Sensibilidad', valor: data.metricas.recall },
  ].map((item) => ({ ...item, porcentaje: Number((item.valor * 100).toFixed(2)) })) : [], [data]);

  if (loading) return <section className="results-state glass-card" aria-live="polite"><BarChart3 size={30} /><p>Cargando los resultados de evaluación…</p></section>;
  if (error) return <section className="results-state results-error glass-card" role="alert">
    <AlertTriangle size={30} /><h2>No se pudieron verificar los resultados</h2><p>{error}</p>
    <small>El endpoint exige que modelo, dataset, métricas y partición sean compatibles.</small>
  </section>;
  if (!data) return null;

  const source = data.origen;
  const falseNegatives = data.matriz_confusion.valores[1][0];
  const highestBand = [...data.bandas_riesgo].filter((band) => band.registros > 0)
    .sort((a, b) => (b.tasa_evento_pct ?? -1) - (a.tasa_evento_pct ?? -1))[0];

  return <div className="results-story">
    <header className="top-header results-header">
      <div><span className="story-kicker">LECTURA PARA LA TOMA DE DECISIONES</span>
        <h1>Qué tan bien distingue eventos el modelo</h1>
        <p>Una vista de la partición de evaluación del Random Forest que utiliza el servicio.</p></div>
      <span className={`verification-pill ${data.verificado ? 'verified' : 'historical'}`}>
        {data.verificado ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
        {data.verificado ? 'Procedencia verificada' : 'Referencia histórica'}
      </span>
    </header>

    <div className="results-context glass-card">
      <Database size={20} /><p><strong>Escenario {source.scenario}</strong> · {source.registros_evaluacion.toLocaleString('es-BO')} registros evaluados
        · partición <code>{source.partition_id}</code></p>
      <span>Conjunto sintético; sus tasas no representan incidencia real en Bolivia.</span>
    </div>

    <section className="story-section" aria-labelledby="indicators-title">
      <div className="story-section-heading"><span>01</span><div><h2 id="indicators-title">Desempeño en la evaluación</h2>
        <p>Las cuatro métricas usan la misma partición y el mismo modelo.</p></div></div>
      <div className="metric-grid results-metric-grid">
        {metrics.map((item) => <article className="glass-card metric result-metric" key={item.nombre}>
          <span>{item.nombre}</span><strong>{porcentaje(item.porcentaje)}</strong>
          <small>Escala común de 0 a 100 %</small>
        </article>)}
      </div>
      <div className="glass-card chart-card results-chart-card">
        <h3>Comparación de indicadores</h3>
        <p className="chart-note">Una barra por métrica; todas se calculan sobre los mismos registros.</p>
        <div className="results-chart">
          <ResponsiveContainer width="100%" height="100%"><BarChart data={metrics} margin={{ top: 12, right: 16, left: 0, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.1)" vertical={false} />
            <XAxis dataKey="nombre" stroke="#94a3b8" tick={{ fontSize: 12 }} />
            <YAxis stroke="#94a3b8" domain={[0, 100]} tickFormatter={(value) => `${value}%`} />
            <Tooltip formatter={(value) => [`${value}%`, 'Resultado']} contentStyle={{ background: '#0f172a', borderColor: '#334155' }} />
            <ReferenceLine y={50} stroke="#64748b" strokeDasharray="4 4" />
            <Bar dataKey="porcentaje" name="Resultado" fill="#60a5fa" radius={[6, 6, 0, 0]} maxBarSize={64} />
          </BarChart></ResponsiveContainer>
        </div>
      </div>
    </section>

    <section className="story-section" aria-labelledby="confusion-title">
      <div className="story-section-heading"><span>02</span><div><h2 id="confusion-title">Aciertos y eventos que se escapan</h2>
        <p>La matriz permite ver dónde se concentran las decisiones correctas y los errores.</p></div></div>
      <div className="results-two-column">
        <article className="glass-card"><h3>Matriz de confusión</h3>
          <Matrix data={data.matriz_confusion.valores} />
        </article>
        <article className="glass-card business-takeaway">
          <Target size={24} /><span className="story-kicker">LECTURA OPERATIVA</span>
          <h3>{numero(falseNegatives)} eventos reales quedaron sin detectar</h3>
          <p>Este conteo corresponde a la partición sintética evaluada. Antes de usar el sistema para alertas, el equipo debe valorar este tipo de error con datos reales y criterios de respuesta locales.</p>
        </article>
      </div>
    </section>

    <section className="story-section" aria-labelledby="bands-title">
      <div className="story-section-heading"><span>03</span><div><h2 id="bands-title">Qué muestran las bandas de riesgo</h2>
        <p>Los límites corresponden a los niveles que usa <code>POST /predecir</code>.</p></div></div>
      {highestBand && <p className="story-callout">En esta evaluación, la banda <strong>{highestBand.nivel}</strong> tuvo una tasa observada del evento de <strong>{porcentaje(highestBand.tasa_evento_pct)}</strong> en {numero(highestBand.registros)} registros.</p>}
      <div className="glass-card chart-card results-chart-card">
        <div className="results-chart results-band-chart"><ResponsiveContainer width="100%" height="100%">
          <BarChart data={data.bandas_riesgo} margin={{ top: 12, right: 18, left: 0, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.1)" vertical={false} />
            <XAxis dataKey="nivel" stroke="#94a3b8" tick={{ fontSize: 12 }} />
            <YAxis stroke="#94a3b8" allowDecimals={false} />
            <Tooltip formatter={(value, name) => [name === 'Tasa observada' ? porcentaje(value) : numero(value), name]} contentStyle={{ background: '#0f172a', borderColor: '#334155' }} />
            <Legend />
            <Bar dataKey="registros" name="Registros evaluados" radius={[6, 6, 0, 0]} maxBarSize={58}>
              {data.bandas_riesgo.map((band, index) => <Cell key={band.nivel} fill={BAND_COLORS[index]} />)}
            </Bar>
          </BarChart></ResponsiveContainer></div>
        <div className="band-rate-list">{data.bandas_riesgo.map((band, index) => <div className="band-rate" key={band.nivel}>
          <span><i style={{ backgroundColor: BAND_COLORS[index] }} />{band.nivel}<small>{band.limite_inferior_pct}–{band.limite_superior_pct} %</small></span>
          <strong>{porcentaje(band.tasa_evento_pct)}</strong>
          <small>{numero(band.eventos)} eventos / {numero(band.registros)} registros</small>
        </div>)}</div>
      </div>
    </section>

    {data.departamentos.length > 0 && <section className="story-section" aria-labelledby="departments-title">
      <div className="story-section-heading"><span>04</span><div><h2 id="departments-title">Diferencias observadas por departamento</h2>
        <p>Frecuencias descriptivas; no son estimaciones de riesgo territorial real.</p></div></div>
      <p className="story-callout">{data.resumen.hallazgo_departamento}</p>
      <div className="glass-card chart-card results-chart-card"><div className="results-chart">
        <ResponsiveContainer width="100%" height="100%"><BarChart data={data.departamentos} margin={{ top: 12, right: 16, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.1)" vertical={false} />
          <XAxis dataKey="departamento" stroke="#94a3b8" tick={{ fontSize: 11 }} />
          <YAxis stroke="#94a3b8" domain={[0, 100]} tickFormatter={(value) => `${value}%`} />
          <Tooltip formatter={(value, name) => [name === 'Tasa observada' ? porcentaje(value) : numero(value), name]} contentStyle={{ background: '#0f172a', borderColor: '#334155' }} />
          <Bar dataKey="tasa_evento_pct" name="Tasa observada" fill="#a78bfa" radius={[5, 5, 0, 0]} maxBarSize={52} />
        </BarChart></ResponsiveContainer></div>
        <div className="table-scroll"><table className="tabla"><thead><tr><th>Departamento</th><th>Registros</th><th>Eventos</th><th>Tasa observada</th></tr></thead>
          <tbody>{data.departamentos.map((row) => <tr key={row.departamento}><td>{row.departamento}</td><td>{numero(row.registros)}</td><td>{numero(row.eventos)}</td><td>{porcentaje(row.tasa_evento_pct)}</td></tr>)}</tbody>
        </table></div>
      </div>
    </section>}

    <footer className="results-footer glass-card"><strong>Alcance de esta lectura</strong><p>{data.resumen.alcance} Métricas recalculadas con el modelo servido y los IDs de evaluación guardados.</p>
      <small>Modelo: {source.modelo} · Hash de dataset: <code>{source.dataset_sha256?.slice(0, 16) || 'no disponible'}…</code></small>
    </footer>
  </div>;
}
