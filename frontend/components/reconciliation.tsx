'use client';

import { useRef, useState } from 'react';
import { ArrowRight, ArrowUpRight, CheckCircle2, CloudUpload, Download, FileSearch } from 'lucide-react';
import { api, Citation, csv, Document, download, Job, message, OpenSource, post, titleCase } from './api';
import { DocumentSelect } from './studio';

const roles = ['invoice', 'purchase_order', 'contract'] as const;
type Role = typeof roles[number];
const labels = { invoice: 'Supplier invoice', purchase_order: 'Purchase order', contract: 'Contract' };
type Status = 'matched' | 'mismatched' | 'missing' | 'ambiguous';
type ItemValues = { quantity: string | null; price: string | null; amount: string | null; unit: string; currency: string; quantity_is_cap?: boolean; identifier: string; description: string };
type Row = { item: string; description: string; status: Status; checks: {field:string; status:Status; reason:string}[];
  values: Partial<Record<Role, ItemValues>>; sources: Record<Role, Citation[]> };
type Report = { documents: Record<Role, { doc_id: string; filename: string }>; rows: Row[]; warnings: string[];
  references: { label: string; status: Status; values: string[]; sources: Citation[] }[] };
const initial: Record<Role, string> = { invoice: '', purchase_order: '', contract: '' };

function StatusTag({ status }: { status: Status }) {
  return <span className={`badge status-${status}`}>{status === 'mismatched' ? 'Mismatch' : titleCase(status)}</span>;
}

function amountDetails(values?: ItemValues) {
  if (!values) return '—';
  const quantity = values.quantity === null ? 'Quantity unavailable' : `${values.quantity_is_cap ? "Up to " : ""}${values.quantity} ${values.unit}`.trim();
  const price = values.price === null ? 'Price unavailable' : `${values.currency || 'Currency unknown'} ${values.price}`;
  return <><span>{price}</span><small>{quantity}</small></>;
}

function reportCsv(report: Report) {
  function values(row: Row, role: Role) {
    const item = row.values[role];
    return [item?.quantity, item?.unit, item?.currency, item?.price,
      row.sources[role].map(cite => `${cite.filename} p.${cite.page_start} [${cite.doc_id}/${cite.chunk_id}]`).join(' | ')];
  }
  return csv([
    ['Item', 'Description', 'Status',
      ...roles.flatMap(role => ['Quantity', 'Unit', 'Currency', 'Unit price', 'Source references'].map(col => `${labels[role]} ${col}`)),
      'Invoice line amount', 'Reasons', 'Document reference checks',
    ],
    ...report.rows.map(row => [
      row.item, row.description, row.status, ...roles.flatMap(role => values(row, role)), row.values.invoice?.amount,
      row.checks.map(check => `${check.field}: ${check.reason}`).join(' | '),
      report.references.map(ref => `${ref.label}: ${ref.status}; ${ref.values.join(' / ')}; ${ref.sources.map(cite => `${cite.filename} p.${cite.page_start}`).join(' / ')}`).join(' | '),
    ]),
  ]);
}

export function Reconciliation({ documents, onSource, job, percent, uploadError, onUpload, onCancel }: {
  documents: Document[]; onSource: OpenSource; job?: Job; percent?: number; uploadError: string;
  onUpload: (file: File) => void; onCancel: () => void;
}) {
  const [selection, setSelection] = useState(initial);
  const [report, setReport] = useState<Report>();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const files = useRef<HTMLInputElement>(null);
  const uploading = percent !== undefined || job?.state === 'processing';
  const ready = roles.every(role => selection[role] && documents.some(doc => doc.doc_id === selection[role]))
    && new Set(Object.values(selection)).size === 3;

  async function run(event: React.FormEvent) {
    event.preventDefault();
    if (!ready) return;
    setBusy(true); setProblem(''); setReport(undefined);
    try { setReport(await api('/workspace/reconcile', post(selection))); }
    catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  return <>
    <form className="control-card reconcile-form" onSubmit={run}>
      <div className="section-heading"><div><h2>Contract-aware invoice reconciliation</h2><small>Compare line items and verify discrepancies against the original pages.</small></div>
        <button type="button" className="button small secondary" onClick={() => files.current?.click()} disabled={uploading}><CloudUpload size={16}/> Upload PDF</button>
        <input className="sr-only" type="file" aria-label="Upload reconciliation PDF" ref={files} accept=".pdf,application/pdf" onChange={event => {const file = event.target.files?.[0]; if (file) onUpload(file); event.target.value = '';}}/>
      </div>
      <div className="reconcile-documents">{roles.map(role => <DocumentSelect key={role} label={labels[role]} value={selection[role]} documents={documents.filter(doc => !roles.some(other => other !== role && selection[other] === doc.doc_id))}
        onSelect={id => {setSelection(value => ({ ...value, [role]: id })); setReport(undefined); setProblem('');}}/>)}</div>
      <div className="control-footer"><small>Checks run locally against indexed tables. AI access is optional.</small><button className="button primary" disabled={!ready || busy || uploading}>{busy ? 'Comparing…' : 'Compare documents'} <ArrowRight size={16}/></button></div>
    </form>
    {(job || percent !== undefined) && <div className={`upload-state ${job?.state === 'failed' ? 'error' : ''}`} role="status"><div><strong>{job?.filename ?? 'Uploading PDF'}</strong><small>{job?.message ?? `Transferring file · ${percent}%`}</small></div>{uploading && <button className="button small secondary" onClick={onCancel}>Cancel indexing</button>}</div>}
    {(problem || uploadError) && <p className="notice error" role="alert">{problem || uploadError}</p>}
    {report ? <section className="section-space reconciliation-results">
      <div className="section-heading">
        <div><h2>Review report</h2><small>{report.rows.length} line items · {report.rows.filter(row => row.status === 'matched').length} matched · {report.rows.filter(row => row.status !== 'matched').length} to review</small></div>
        <div className="export-actions"><button className="button small secondary" onClick={() => download('invoice-reconciliation.json', JSON.stringify(report, null, 2), 'application/json')}><Download size={15}/> JSON</button><button className="button small secondary" onClick={() => download('invoice-reconciliation.csv', reportCsv(report), 'text/csv')}><Download size={15}/> CSV</button></div>
      </div>
      {report.warnings.map(warning => <p className="notice" key={warning}>{warning}</p>)}
      <div className="reference-checks">{report.references.map(reference => <div key={reference.label}>
        <span><CheckCircle2 size={15}/><strong>{reference.label}</strong><StatusTag status={reference.status}/></span>
        <span>{reference.sources.map((cite, index) => <button title={cite.filename} key={`${cite.doc_id}-${index}`} className="source-pill" onClick={() => onSource(cite)}>{index === 0 ? 'Source' : 'Reference'} p. {cite.page_start}<ArrowUpRight size={12}/></button>)}</span>
      </div>)}</div>
      {report.rows.length ? <div className="table-wrap"><table className="data-table reconcile-table"><thead><tr><th>Item</th><th>Status</th>{roles.map(role => <th key={role}>{labels[role]}</th>)}<th>Review notes</th></tr></thead>
        <tbody>{report.rows.map((row, index) => <tr key={`${row.item}-${index}`}>
          <td><strong>{row.item || 'Unlabeled'}</strong><small>{row.description}</small></td><td><StatusTag status={row.status}/></td>
          {roles.map(role => <td key={role}>{amountDetails(row.values[role])}<div className="reconcile-sources">{row.sources[role].map((cite, index) => <button key={cite.chunk_id} className="source-pill" title={cite.filename} aria-label={`${labels[role]} evidence for ${row.item}, page ${cite.page_start}, source ${index + 1}`} onClick={() => onSource(cite)}>Page {cite.page_start}<ArrowUpRight size={12}/></button>)}</div></td>)}
          <td>{row.checks.length ? <ul>{row.checks.map((check, index) => <li key={index}>{check.reason}</li>)}</ul> : <span className="matched-note">The billed quantity and price satisfy the order and contract.</span>}</td>
        </tr>)}</tbody></table></div> : <p className="empty-note">No comparable line items. Review the source tables and document selection.</p>}
    </section> : <div className="empty-note section-space"><FileSearch size={19}/> Select the supplier invoice, purchase order, and contract to begin.</div>}
  </>;
}
