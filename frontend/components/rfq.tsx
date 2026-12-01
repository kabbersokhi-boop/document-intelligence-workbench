'use client';

import { Fragment, useEffect, useState } from 'react';
import { ArrowRight, ArrowUpRight, ChevronDown, Download, FileSearch } from 'lucide-react';
import { api, Citation, csv, Document, download, message, OpenSource, post, Receipt } from './api';
import { DocumentSelect, RunDetails } from './studio';

const statuses: Record<string, string> = {
  confirmed_match: 'Catalogue match',
  provided: 'Provided by customer',
  within_range: 'Within listed range',
  listed_separately: 'Listed separately',
  conflict: 'Conflicting specification',
  insufficient_evidence: 'Insufficient evidence',
  missing_requirement: 'Missing customer requirement',
  engineering_review: 'Engineering review required',
  review_required: 'Review required',
};

const catalogueScope = 'Catalogue evidence only. Verify engineering approval, stock availability and authorization to quote separately.';

type ReviewRow = {
  field: string; label: string; value: string | null; status: string;
  customer_source: string | null; customer_quote: string | null;
  catalogue_source: string | null; catalogue_quote: string | null; ambiguous: boolean;
};

type ReviewCounts = { total: number; confirmed: number; clarification: number; conflicts: number; engineering: number };
type SavedReport = { id: string; created_at: string; catalogues: string[]; overall: string; enquiry_filename?: string | null; review_mode?: 'single' | 'multi'; summary?: ReviewCounts | null };
type SingleReport = SavedReport & {
  review_mode?: 'single'; configuration: string; enquiry_filename: string | null; requirements: ReviewRow[];
  customer_questions: string[]; engineering_questions: string[];
  citations: Record<string, Citation>; receipt: Receipt;
};

type Question = { item_id: string; reference: string; question: string; source?: string; quote?: string };
type LineReview = {
  id: string; reference: string; description: string | null; quantity: string | null; unit: string | null;
  overall: string; configuration: string; customer_source: string; customer_quote: string;
  requirements: ReviewRow[]; related_sources: string[]; evidence_budget_limited: boolean;
};
type MultiReport = SavedReport & {
  review_mode: 'multi'; summary: ReviewCounts; enquiry_filename: string | null; items: LineReview[];
  customer_questions: Question[]; engineering_handoff: Question[];
  citations: Record<string, Citation>; receipt: Receipt; composer_notice: string; input_warnings?: string[];
};
type Report = SingleReport | MultiReport;

function sourceLabel(citations: Record<string, Citation>, key?: string | null) {
  const cite = key ? citations[key] : undefined;
  return cite ? `${cite.filename} p.${cite.page_start} [${cite.doc_id}/${cite.chunk_id}]` : key === 'email' ? 'Pasted enquiry' : '';
}

function SourceButton({ citations, source, label, onSource }: {
  citations: Record<string, Citation>; source?: string | null; label: string; onSource: OpenSource;
}) {
  const cite = source ? citations[source] : undefined;
  if (!cite) return null;
  return <button type="button" className="source-pill" aria-label={`${label}, ${cite.filename}, page ${cite.page_start}`} onClick={() => onSource(cite)}>
    Page {cite.page_start} <ArrowUpRight size={13}/>
  </button>;
}

function exportCsv(report: SingleReport) {
  function source(key: string | null) {
    const cite = key ? report.citations[key] : undefined;
    return cite ? `${cite.filename} p.${cite.page_start} [${cite.doc_id}/${cite.chunk_id}]` : key === 'email' ? 'Pasted enquiry' : '';
  }
  return csv([
    ['Requirement', 'Requested value', 'Finding', 'Catalogue quotation', 'Catalogue source', 'Enquiry quotation', 'Enquiry source',
      'Overall review', 'Exact configuration', 'Questions for customer', 'Questions for engineering', 'Review scope'],
    ...report.requirements.map(row => [row.label, row.value, statuses[row.status], row.catalogue_quote, source(row.catalogue_source),
      row.customer_quote, source(row.customer_source), statuses[report.overall], statuses[report.configuration],
      report.customer_questions.join(' | '), report.engineering_questions.join(' | '), catalogueScope]),
  ]);
}

function ReportView({ report, onSource }: { report: SingleReport; onSource: OpenSource }) {
  function open(key: string | null, label: string) {
    return <SourceButton citations={report.citations} source={key} label={label} onSource={onSource}/>;
  }
  return <section className="section-space rfq-results">
    <div className={`workflow-verdict ${report.overall === 'conflict' ? 'fail' : 'review'}`}>
      <FileSearch size={21}/><div><strong>{statuses[report.overall]}</strong>
        <small>Exact configuration · {statuses[report.configuration]}</small></div>
      <div className="export-actions">
        <button className="button small secondary" onClick={() => download('rfq-review.csv', exportCsv(report), 'text/csv')}><Download size={15}/> CSV</button>
        <button className="button small secondary" onClick={() => download('rfq-review.json', JSON.stringify(report, null, 2), 'application/json')}><Download size={15}/> JSON</button>
      </div>
    </div>
    <div className="section-heading section-space"><div><h2>Enquiry review</h2><small>{report.catalogues.join(' · ')}</small></div></div>
    <p className="notice">{catalogueScope}</p>
    <div className="table-wrap"><table className="data-table rfq-table">
      <thead><tr><th>Requirement</th><th>Customer request</th><th>Catalogue finding</th><th>Catalogue evidence</th></tr></thead>
      <tbody>{report.requirements.map(row => <tr key={row.field}>
        <td><strong>{row.label}</strong></td><td>{row.value ?? (row.ambiguous ? 'Conflicting values' : 'Not provided')}{open(row.customer_source, `${row.label} enquiry`)}</td>
        <td><span className={`badge ${row.status === 'confirmed_match' ? 'positive' : row.status === 'conflict' ? 'status-mismatched' : 'neutral'}`}>{statuses[row.status]}</span>
          {row.status === 'listed_separately' && <small>Combination unverified</small>}</td>
        <td>{row.catalogue_quote && <small>{row.catalogue_quote}</small>}{open(row.catalogue_source, `${row.label} catalogue evidence`)}</td>
      </tr>)}</tbody>
    </table></div>
    <div className="rfq-questions section-space">
      <div><h3>Questions for the customer</h3>{report.customer_questions.length ? <ul>{report.customer_questions.map(q => <li key={q}>{q}</li>)}</ul> : <p>None identified.</p>}</div>
      <div><h3>Questions for engineering</h3>{report.engineering_questions.length ? <ul>{report.engineering_questions.map(q => <li key={q}>{q}</li>)}</ul> : <p>None identified.</p>}</div>
    </div>
    <RunDetails result={report}/>
  </section>;
}

export function RFQ({ documents, onSource, onRun }: { documents: Document[]; onSource: OpenSource; onRun: () => void }) {
  const [mode, setMode] = useState<'single' | 'multi'>('single');
  const [useComposer, setUseComposer] = useState(false);
  const [method, setMethod] = useState<'paste' | 'pdf'>('paste');
  const [text, setText] = useState('');
  const [enquiry, setEnquiry] = useState('');
  const [catalogues, setCatalogues] = useState<string[]>([]);
  const [authorized, setAuthorized] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [report, setReport] = useState<Report>();
  const [saved, setSaved] = useState<SavedReport[]>([]);
  const selected = documents.filter(doc => catalogues.includes(doc.doc_id) || (method === 'pdf' && doc.doc_id === enquiry));
  const external = mode === 'single' || useComposer;
  const maxLength = mode === 'single' ? 8000 : 12000;
  const ready = (!external || authorized) && catalogues.length > 0 && (method === 'paste' ? Boolean(text.trim()) && text.length <= maxLength : Boolean(enquiry))
    && selected.length === catalogues.length + (method === 'pdf' ? 1 : 0);

  useEffect(() => {
    const controller = new AbortController();
    api<SavedReport[]>('/workspace/rfq', { signal: controller.signal }).then(setSaved)
      .catch(error => { if (!controller.signal.aborted) setProblem(message(error)); });
    return () => controller.abort();
  }, []);

  async function run(event: React.FormEvent) {
    event.preventDefault();
    if (!ready || busy) return;
    setBusy(true); setProblem(''); setAuthorized(false);
    try {
      const next = await api<Report>('/workspace/rfq', post({
        enquiry_text: method === 'paste' ? text.trim() : '',
        enquiry_id: method === 'pdf' ? enquiry : null,
        catalogue_ids: catalogues,
        review_mode: mode,
        use_composer: mode === 'multi' && useComposer,
        authorized_to_share: external && authorized,
        approved_documents: external ? Object.fromEntries(selected.map(doc => [doc.doc_id, doc.sha256])) : {},
      }));
      setReport(next);
      setSaved(items => [next, ...items]);
      onRun();
    } catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  async function replay(id: string) {
    if (!id || busy) return;
    setBusy(true); setProblem('');
    try { setReport(await api<Report>(`/workspace/rfq/${id}`)); }
    catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  return <>
    <form className="control-card rfq-form" onSubmit={run}>
      <div className="section-heading"><div><h2>RFQ Intelligence</h2><small>Qualify a customer enquiry against your technical catalogues.</small></div></div>
      <fieldset disabled={busy}>
        <legend>Review format</legend>
        <div className="rfq-method">
          <label className="check"><input type="radio" checked={mode === 'single'} onChange={() => {setMode('single'); setAuthorized(false);}}/> Single item</label>
          <label className="check"><input type="radio" checked={mode === 'multi'} onChange={() => {setMode('multi'); setAuthorized(false);}}/> Multi-item RFQ / BOQ</label>
        </div>
        {mode === 'multi' && <small>Up to 10 line items. Use an indexed BOQ table, or paste one numbered or bulleted line per item.</small>}
      </fieldset>
      <fieldset disabled={busy}>
        <legend>Customer enquiry</legend>
        <div className="rfq-method">
          <label className="check"><input type="radio" checked={method === 'paste'} onChange={() => {setMethod('paste'); setAuthorized(false);}}/> Paste enquiry</label>
          <label className="check"><input type="radio" checked={method === 'pdf'} onChange={() => {setMethod('pdf'); setAuthorized(false);}}/> Indexed PDF</label>
        </div>
        {method === 'paste' ? <label className="label-stack"><span>Enquiry text</span><textarea value={text} maxLength={maxLength} rows={5} onChange={e => {setText(e.target.value); setAuthorized(false);}}/></label> :
          <DocumentSelect label="Enquiry PDF" value={enquiry} documents={documents.filter(doc => !catalogues.includes(doc.doc_id))}
            onSelect={id => {setEnquiry(id); setAuthorized(false);}}/>}
      </fieldset>
      <fieldset disabled={busy}>
        <legend>Technical catalogues</legend>
        <div className="rfq-catalogues">
          {documents.filter(doc => method !== 'pdf' || doc.doc_id !== enquiry).map(doc => <label className="check" key={doc.doc_id}>
            <input type="checkbox" checked={catalogues.includes(doc.doc_id)} disabled={catalogues.length === 4 && !catalogues.includes(doc.doc_id)}
              onChange={e => {setCatalogues(items => e.target.checked ? [...items, doc.doc_id] : items.filter(id => id !== doc.doc_id)); setAuthorized(false);}}/>
            {doc.filename}
          </label>)}
        </div>
      </fieldset>
      {mode === 'multi' && <label className="check">
        <input type="checkbox" checked={useComposer} disabled={busy} onChange={e => {setUseComposer(e.target.checked); setAuthorized(false);}}/>
        Add Composer engineering handoff notes · up to one run
      </label>}
      <div className="control-footer">
        {external ? <label className="check rfq-approval"><input type="checkbox" checked={authorized} disabled={busy} onChange={e => setAuthorized(e.target.checked)}/>
          I am authorized to share this enquiry and relevant excerpts from the selected PDFs with Composer.</label> :
          <small>Local review. Documents stay on this device.</small>}
        <button className="button primary" disabled={!ready || busy}>{busy ? 'Working…' : 'Review enquiry'} <ArrowRight size={16}/></button>
      </div>
    </form>
    {problem && <p className="notice error" role="alert">{problem}</p>}
    {saved.length > 0 && <label className="label-stack rfq-saved"><span>Saved RFQ reports</span>
      <select disabled={busy} value={report?.id ?? ''} onChange={e => void replay(e.target.value)}><option value="">Choose a saved report</option>
        {saved.map(item => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {item.summary ? `${item.summary.total} items · ` : ''}{item.enquiry_filename ?? item.catalogues.join(', ')}</option>)}
      </select></label>}
    {report && (report.review_mode === 'multi' ? <MultiReportView key={report.id} report={report} onSource={onSource}/> :
      <ReportView report={report} onSource={onSource}/>)}
  </>;
}


function exportMultiCsv(report: MultiReport) {
  const source = (key?: string | null) => sourceLabel(report.citations, key);
  return csv([
    ['Item ID', 'Customer line', 'Product', 'Quantity', 'Unit', 'Item disposition', 'Documented configuration',
      'Requirement', 'Customer value', 'Finding', 'Catalogue quote', 'Catalogue source', 'Customer quote', 'Customer source',
      'Customer clarification', 'Engineering handoff', 'Handoff evidence', 'Related catalogue evidence', 'Evidence budget limited', 'Review scope', 'Input warnings'],
    ...report.items.flatMap(item => {
      const questions = report.customer_questions.filter(entry => entry.item_id === item.id);
      const notes = report.engineering_handoff.filter(entry => entry.item_id === item.id);
      return item.requirements.map(row => [
        item.id, item.reference, item.description, item.quantity, item.unit, statuses[item.overall], statuses[item.configuration],
        row.label, row.value, statuses[row.status], row.catalogue_quote, source(row.catalogue_source),
        item.customer_quote, source(item.customer_source), questions.map(entry => entry.question).join(' | '),
        notes.map(entry => entry.question).join(' | '),
        notes.filter(entry => entry.source).map(entry => [source(entry.source), entry.quote].join(' · ')).join(' | '),
        item.related_sources.map(source).join(' | '), item.evidence_budget_limited ? 'Yes' : 'No', catalogueScope, report.input_warnings?.join(' | '),
      ]);
    }),
  ]);
}

function MultiReportView({ report, onSource }: { report: MultiReport; onSource: OpenSource }) {
  const [expanded, setExpanded] = useState<string[]>([]);
  const source = (key: string | null | undefined, label: string) =>
    <SourceButton citations={report.citations} source={key} label={label} onSource={onSource}/>;

  return <section className="section-space rfq-results">
    <div className="section-heading"><div><h2>Multi-item enquiry review</h2><small>{report.enquiry_filename ?? 'Pasted enquiry'}</small></div>
      <div className="export-actions">
        <button className="button small secondary" onClick={() => download('rfq-boq-review.csv', exportMultiCsv(report), 'text/csv')}><Download size={15}/> CSV</button>
        <button className="button small secondary" onClick={() => download('rfq-boq-review.json', JSON.stringify(report, null, 2), 'application/json')}><Download size={15}/> JSON</button>
      </div>
    </div>
    <p className="notice">{catalogueScope}</p>
    {Boolean(report.input_warnings?.length) && <div className="notice" role="status">
      <strong>Check enquiry coverage</strong>
      <ul>{report.input_warnings?.map((warning, index) => <li key={index}>{warning}</li>)}</ul>
    </div>}
    <dl className="rfq-summary">
      {([
        ['Total line items', report.summary.total], ['Documented configurations', report.summary.confirmed],
        ['Customer clarification', report.summary.clarification], ['Conflicts', report.summary.conflicts],
        ['Engineering review', report.summary.engineering],
      ] as const).map(([label, count]) => <div key={label}><dt>{label}</dt><dd>{count}</dd></div>)}
    </dl>
    <div className="table-wrap"><table className="data-table rfq-items">
      <thead><tr><th>Line</th><th>Requested product</th><th>Quantity</th><th>Review disposition</th></tr></thead>
      <tbody>{report.items.map(item => {
        const open = expanded.includes(item.id);
        return <Fragment key={item.id}>
          <tr>
            <th scope="row">{item.reference}</th>
            <td><button type="button" className="document-button" aria-expanded={open} aria-controls={`rfq-detail-${item.id}`}
              onClick={() => setExpanded(items => open ? items.filter(id => id !== item.id) : [...items, item.id])}>
              <ChevronDown size={16}/> {item.description ?? 'Description missing'}
            </button></td>
            <td>{[item.quantity, item.unit].filter(Boolean).join(' ') || 'Not provided'}</td>
            <td><span className={`badge ${item.overall === 'conflict' ? 'status-mismatched' : item.overall === 'confirmed_match' ? 'positive' : 'neutral'}`}>
              {statuses[item.overall]}
            </span></td>
          </tr>
          <tr hidden={!open} id={`rfq-detail-${item.id}`}><td colSpan={4}>
            {open && <div className="rfq-item-detail">
              <strong>Original customer line</strong> {source(item.customer_source, `Line ${item.reference} customer evidence`)}
              <pre>{item.customer_quote}</pre>
              {item.evidence_budget_limited && <p className="notice">Some evidence exceeded the review budget. Review this item manually.</p>}
              <table className="data-table rfq-table">
                <thead><tr><th>Requirement</th><th>Customer request</th><th>Finding</th><th>Catalogue evidence</th></tr></thead>
                <tbody>{item.requirements.map(row => <tr key={row.field}>
                  <td>{row.label}</td><td>{row.value ?? 'Not provided'}</td><td>{statuses[row.status]}</td>
                  <td>{row.catalogue_quote && <small>{row.catalogue_quote}</small>}
                    {source(row.catalogue_source, `Line ${item.reference} ${row.label} catalogue evidence`)}</td>
                </tr>)}</tbody>
              </table>
              {item.related_sources.length > 0 && <div className="reconcile-sources">
                <small>Related catalogue evidence</small>
                {item.related_sources.map(key => <Fragment key={key}>{source(key, `Line ${item.reference} related evidence`)}</Fragment>)}
              </div>}
            </div>}
          </td></tr>
        </Fragment>;
      })}</tbody>
    </table></div>
    <div className="rfq-questions section-space">
      <QuestionList title="Customer clarifications" entries={report.customer_questions} report={report} onSource={onSource}/>
      <QuestionList title="Engineering handoff" entries={report.engineering_handoff} report={report} onSource={onSource}/>
    </div>
    {report.composer_notice && <p className="notice">{report.composer_notice}</p>}
    <RunDetails result={report}/>
  </section>;
}

function QuestionList({ title, entries, report, onSource }: { title: string; entries: Question[]; report: MultiReport; onSource: OpenSource }) {
  return <div><h3>{title}</h3>{entries.length ? <ul>{entries.map((entry, index) =>
    <li key={index}><strong>{entry.reference}</strong> · {entry.question}
      {entry.quote && <small className="field-quote">{entry.quote}</small>}
      <SourceButton citations={report.citations} source={entry.source} label={`Line ${entry.reference} handoff evidence`} onSource={onSource}/>
    </li>)}</ul> : <p>None identified.</p>}</div>;
}
