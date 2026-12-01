'use client';

import { useEffect, useState } from 'react';
import { ArrowRight, ArrowUpRight, Download, FileSearch } from 'lucide-react';
import { api, Citation, csv, Document, download, message, OpenSource, post, Receipt } from './api';
import { DocumentSelect, RunDetails } from './studio';

const statuses: Record<string, string> = {
  confirmed_match: 'Confirmed match',
  within_range: 'Within listed range',
  listed_separately: 'Listed separately',
  conflict: 'Conflicting specification',
  insufficient_evidence: 'Insufficient evidence',
  missing_requirement: 'Missing customer requirement',
  engineering_review: 'Engineering review required',
  review_required: 'Review required',
};

type ReviewRow = {
  field: string; label: string; value: string | null; status: string;
  customer_source: string | null; customer_quote: string | null;
  catalogue_source: string | null; catalogue_quote: string | null; ambiguous: boolean;
};

type SavedReport = { id: string; created_at: string; catalogues: string[]; overall: string };
type Report = SavedReport & {
  configuration: string; enquiry_filename: string | null; requirements: ReviewRow[];
  customer_questions: string[]; engineering_questions: string[];
  citations: Record<string, Citation>; receipt: Receipt;
};

function exportCsv(report: Report) {
  function source(key: string | null) {
    const cite = key ? report.citations[key] : undefined;
    return cite ? `${cite.filename} p.${cite.page_start} [${cite.doc_id}/${cite.chunk_id}]` : key === 'email' ? 'Pasted enquiry' : '';
  }
  return csv([
    ['Requirement', 'Requested value', 'Finding', 'Catalogue quotation', 'Catalogue source', 'Enquiry quotation', 'Enquiry source',
      'Overall review', 'Exact configuration', 'Questions for customer', 'Questions for engineering'],
    ...report.requirements.map(row => [row.label, row.value, statuses[row.status], row.catalogue_quote, source(row.catalogue_source),
      row.customer_quote, source(row.customer_source), statuses[report.overall], statuses[report.configuration],
      report.customer_questions.join(' | '), report.engineering_questions.join(' | ')]),
  ]);
}

function ReportView({ report, onSource }: { report: Report; onSource: OpenSource }) {
  function open(key: string | null, label: string) {
    const cite = key ? report.citations[key] : undefined;
    return cite && <button type="button" className="source-pill" aria-label={`${label}, ${cite.filename}, page ${cite.page_start}`} onClick={() => onSource(cite)}>
      Page {cite.page_start} <ArrowUpRight size={13}/>
    </button>;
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
    <p className="notice">Confirm stock, pricing and delivery separately. Technical suitability requires engineering approval.</p>
    <RunDetails result={report}/>
  </section>;
}

export function RFQ({ documents, onSource, onRun }: { documents: Document[]; onSource: OpenSource; onRun: () => void }) {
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
  const ready = authorized && catalogues.length > 0 && (method === 'paste' ? Boolean(text.trim()) : Boolean(enquiry))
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
        authorized_to_share: true,
        approved_documents: Object.fromEntries(selected.map(doc => [doc.doc_id, doc.sha256])),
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
        <legend>Customer enquiry</legend>
        <div className="rfq-method">
          <label className="check"><input type="radio" checked={method === 'paste'} onChange={() => {setMethod('paste'); setAuthorized(false);}}/> Paste enquiry</label>
          <label className="check"><input type="radio" checked={method === 'pdf'} onChange={() => {setMethod('pdf'); setAuthorized(false);}}/> Indexed PDF</label>
        </div>
        {method === 'paste' ? <label className="label-stack"><span>Enquiry text</span><textarea value={text} maxLength={8000} rows={5} onChange={e => {setText(e.target.value); setAuthorized(false);}}/></label> :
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
      <div className="control-footer">
        <label className="check rfq-approval"><input type="checkbox" checked={authorized} disabled={busy} onChange={e => setAuthorized(e.target.checked)}/>
          I am authorized to share this enquiry and relevant excerpts from the selected PDFs with Composer.</label>
        <button className="button primary" disabled={!ready || busy}>{busy ? 'Working…' : 'Review enquiry'} <ArrowRight size={16}/></button>
      </div>
    </form>
    {problem && <p className="notice error" role="alert">{problem}</p>}
    {saved.length > 0 && <label className="label-stack rfq-saved"><span>Saved RFQ reports</span>
      <select disabled={busy} value={report?.id ?? ''} onChange={e => void replay(e.target.value)}><option value="">Choose a saved report</option>
        {saved.map(item => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {item.catalogues.join(', ')}</option>)}
      </select></label>}
    {report && <ReportView report={report} onSource={onSource}/>}
  </>;
}
