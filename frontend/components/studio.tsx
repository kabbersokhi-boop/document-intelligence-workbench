'use client';

import { useEffect, useState } from 'react';
import { ArrowRight, ArrowUpRight, CircleCheck, CircleX, Download, ListChecks, Table2, TriangleAlert } from 'lucide-react';
import { api, classificationLabel, Answer, Citation, csv, Details, Document, download, Field, Grid, message, OpenSource, post, RecordResult, Saved, titleCase } from './api';
import { AnswerText, SourceLinks } from './evidence';

export function DocumentSelect({ value, documents, onSelect, label = 'Document' }: { value: string; documents: Document[]; onSelect: (id: string) => void; label?: string }) {
  return <label className="label-stack"><span>{label}</span><select aria-label={label} value={value} onChange={event => onSelect(event.target.value)}><option value="">Select a document</option>{documents.map(doc => <option key={doc.doc_id} value={doc.doc_id}>{doc.filename}</option>)}</select></label>;
}

export function FieldsTable({ fields, map, onSource }: { fields: Field[]; map: Citation[]; onSource: OpenSource }) {
  if (!fields.length) return <p className="empty-note">No fields in this group.</p>;
  return <div className="table-wrap"><table className="data-table"><thead><tr><th>Field</th><th>Value</th><th>Validation</th><th>Evidence</th></tr></thead><tbody>{fields.map((field, index) => {
    const sources = map.filter(cite => field.citation_ids?.includes(cite.cite_id) || field.citation_ids?.includes(cite.chunk_id));
    return <tr key={index}><td><strong>{titleCase(field.name)}</strong></td><td>{String(field.value ?? '')}</td><td><span className={`badge ${field.support_status === 'supported' ? 'positive' : 'review'}`}>{field.support_status === 'supported' ? (field.support_kind === 'calculated' ? 'Calculated' : 'Supported') : 'Review'}</span>{(field.reason || field.support_reason) && <small className="field-reason">{field.reason || field.support_reason}</small>}</td><td>{field.quote && <small className="field-quote">{field.quote}</small>}{field.calculation?.operands.map((operand, position) => (
      <small className="field-quote" key={position}>{titleCase(operand.name)} ({operand.value}) · {operand.quote}</small>
    ))}{sources.map(cite => <button key={cite.cite_id} className="source-pill" onClick={() => onSource(cite)}>Page {cite.page_start} <ArrowUpRight size={13}/></button>)}</td></tr>;
  })}</tbody></table></div>;
}

export function GridList({ grids, onSource }: { grids: Grid[]; onSource: OpenSource }) {
  return <div className="grids">{grids.length ? grids.map((grid, index) => <details key={grid.citation_id} open={index === 0}>
    <summary><Table2 size={17}/><strong>{grid.section}</strong><span>Page {grid.page}</span></summary>
    <div className="table-wrap"><table className="data-table"><thead><tr>{grid.columns.map((cell, i) => <th key={i}>{cell}</th>)}</tr></thead><tbody>{grid.rows.map((row, n) => <tr key={n}>{row.map((cell, i) => <td key={i}>{cell}</td>)}</tr>)}</tbody></table></div>
    <button className="button small secondary grid-source" onClick={() => onSource(grid.citation)}>Open table on page {grid.page} <ArrowUpRight size={14}/></button>
  </details>) : <p className="empty-note">No original table grids were detected in this PDF.</p>}</div>;
}

export function Exports({ title, payload, fields }: { title: string; payload: unknown; fields: Field[] }) {
  return <div className="export-actions"><button className="button small secondary" onClick={() => download(title + '.json', JSON.stringify(payload, null, 2), 'application/json')}><Download size={15}/> JSON</button>
    {fields.length > 0 && <button className="button small secondary" onClick={() => download(title + '.csv', csv([['Field', 'Value', 'Validation', 'Supporting quote', 'Source IDs', 'Reason'], ...fields.map(field => [field.name, String(field.value ?? ''), field.support_status, field.quote, field.citation_ids?.join(' | '), field.reason || field.support_reason])]), 'text/csv')}><Download size={15}/> CSV</button>}</div>;
}

export function Extraction({ documents, selected, details, saved, onSelect, onSource, onRun }: {
  documents: Document[]; selected?: Document; details?: Details; saved: Saved[]; onSelect: (id: string) => void; onSource: OpenSource; onRun: () => void;
}) {
  const [mode, setMode] = useState<'fields'|'summary'>('fields');
  const [instruction, setInstruction] = useState('');
  const [result, setResult] = useState<{ id: string; data: RecordResult }>();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [tab, setTab] = useState('results');
  const old = saved.find(item => item.fields.length && item.citations.some(cite => cite.doc_id === selected?.doc_id));
  const shown = result?.id === selected?.doc_id ? result?.data : old && {summary: old.text, fields: old.fields, citations: old.citations, warnings: old.warnings, receipt: old.receipt};
  const fromArchive = Boolean(shown && result?.id !== selected?.doc_id);

  async function run(event: React.FormEvent) {
    event.preventDefault();
    if (!selected) return;
    setBusy(true); setProblem('');
    try {
      const data = await api<RecordResult>(`/documents/${selected.doc_id}/extract`, post({ mode, instruction: instruction.trim() || (mode === 'fields' ? details?.instruction ?? '' : '') }));
      setResult({ id: selected.doc_id, data }); setTab('results'); onRun();
    } catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  return <div className="view-body">
    <header className="page-heading"><h1>Extraction Studio</h1><p>Turn a PDF into fields you can verify against the source.</p></header>
    <form className="control-card" onSubmit={run}>
      <div className="control-row"><DocumentSelect value={selected?.doc_id ?? ''} documents={documents} onSelect={id => {onSelect(id); setProblem(''); setInstruction('');}}/><label className="label-stack"><span>Analysis</span><select value={mode} onChange={event => setMode(event.target.value as 'fields'|'summary')}><option value="fields">Structured fields</option><option value="summary">Summary</option></select></label></div>
      <label className="label-stack"><span>{mode === 'fields' ? 'Fields to extract' : 'Summary focus'}</span><textarea placeholder={mode === 'fields' ? details?.instruction ?? 'List the fields you need…' : 'Optional focus…'} value={instruction} onChange={event => setInstruction(event.target.value)} maxLength={4000} rows={3}/></label>
      <div className="control-footer"><small>{mode === 'summary' ? 'Long summaries use representative passages.' : selected && !selected.ai_analysis_enabled ? 'Enable AI analysis for this document in the library.' : 'Check extracted values against their evidence before exporting.'}</small><button className="button primary" disabled={!selected?.ai_analysis_enabled || busy}>{busy ? 'Analyzing…' : mode === 'summary' ? 'Summarize' : 'Extract fields'} <ArrowRight size={16}/></button></div>
    </form>
    {problem && <p className="notice error" role="alert">{problem}</p>}
    <nav className="tabs" aria-label="Extraction results"><button className={tab === 'results' ? 'active' : ''} onClick={() => setTab('results')}>Results</button><button className={tab === 'tables' ? 'active' : ''} onClick={() => setTab('tables')}>Original tables {details?.tables.length ? `(${details.tables.length})` : ''}</button></nav>
    {tab === 'tables' ? <GridList grids={details?.tables ?? []} onSource={onSource}/> : shown ? <>
      <div className="section-heading"><div><h2>{fromArchive ? 'Saved extraction' : mode === 'summary' ? 'Document summary' : 'Extracted fields'}</h2><small>{selected?.filename}</small></div><Exports title="document-extraction" payload={shown} fields={shown.fields}/></div>
      <div className="record-summary"><AnswerText text={shown.summary} citations={shown.citations} onSource={onSource}/><SourceLinks citations={shown.citations} onSource={onSource}/></div>
      {shown.fields.length > 0 && <FieldsTable fields={shown.fields} map={shown.citations} onSource={onSource}/>}
      <RunDetails result={shown}/>
    </> : <div className="empty-note">Select a document and run an extraction to see results here.</div>}
  </div>;
}

export function RunDetails({ result }: { result: Pick<Answer, 'receipt' | 'warnings'> }) {
  if (!result.receipt?.run_id && !result.warnings?.length) return null;
  return <details className="diagnostic-inline"><summary>Verification details</summary>{result.receipt?.run_id && <p>Composer run <code>{result.receipt.run_id}</code></p>}{result.warnings?.map(warning => <p key={warning}>{warning}</p>)}</details>;
}

export function Workflows({ documents, selected, details, onSelect, onSource, onRun, extra, rfq }: {
  documents: Document[]; selected?: Document; details?: Details; onSelect: (id: string) => void;
  onSource: OpenSource; onRun: () => void; extra?: React.ReactNode; rfq?: React.ReactNode;
}) {
  const [result, setResult] = useState<{ id: string; data: RecordResult | null }>();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [tab, setTab] = useState('checklist');
  const id = selected?.doc_id;
  const shown = result?.id === id ? result?.data : null;

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    api<RecordResult | null>(`/documents/${id}/workflow`, { signal: controller.signal })
      .then(data => setResult({ id, data })).catch(error => { if (!controller.signal.aborted) setProblem(message(error)); });
    return () => controller.abort();
  }, [id]);

  async function run() {
    if (!id) return;
    setBusy(true); setProblem('');
    try {
      await api(`/documents/${id}/workflow`, { method: 'POST' });
      setResult({ id, data: await api<RecordResult>(`/documents/${id}/workflow`) }); onRun();
    } catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  const StatusIcon = shown?.decision === 'pass' ? CircleCheck : shown?.decision === 'fail' ? CircleX : TriangleAlert;
  return <div className="view-body">
    <header className="page-heading"><h1>Workflows</h1><p>Review your documents, reconcile invoices, or qualify a customer enquiry.</p></header>
    <nav className="tabs workflow-tabs" aria-label="Workflow type"><button className={tab === 'checklist' ? 'active' : ''} onClick={() => setTab('checklist')}><ListChecks size={16}/> Document checklist</button>{extra && <button className={tab === 'reconcile' ? 'active' : ''} onClick={() => setTab('reconcile')}>Invoice reconciliation</button>}{rfq && <button className={tab === 'rfq' ? 'active' : ''} onClick={() => setTab('rfq')}>RFQ Intelligence</button>}</nav>
    {tab === 'reconcile' ? extra : tab === 'rfq' ? rfq : <>
      <div className="control-card">
        <DocumentSelect value={id ?? ''} documents={documents} onSelect={value => {onSelect(value); setProblem('');}}/>
        {details?.instruction && <p className="checklist-instruction">{details.instruction}</p>}
        <div className="control-footer"><small>{selected ? `${classificationLabel(selected.classification, details?.document_types)} checklist` : 'Choose a document to see its checklist.'}{selected && !selected.ai_analysis_enabled ? ' · AI access required to run' : ''}</small><button className="button primary" onClick={run} disabled={busy || !selected?.ai_analysis_enabled}>{busy ? 'Checking…' : 'Run checklist'} <ArrowRight size={16}/></button></div>
      </div>
      {problem && <p className="notice error" role="alert">{problem}</p>}
      {shown ? <>
        <div className={`workflow-verdict ${shown.decision ?? 'review'}`}><StatusIcon size={21}/><div><strong>{titleCase(shown.decision ?? 'review')}</strong><small>Saved checklist{shown.classification ? ` · ${classificationLabel(shown.classification, details?.document_types)}` : ''} · {selected?.filename}</small></div><Exports title="document-checklist" payload={shown} fields={shown.fields}/></div>
        <div className="record-summary"><AnswerText text={shown.summary} citations={shown.citations} onSource={onSource}/><SourceLinks citations={shown.citations} onSource={onSource}/></div>
        <div className="section-heading"><h2>Fields requiring review</h2></div><FieldsTable fields={shown.rejected_fields ?? []} map={shown.citations} onSource={onSource}/>
        <div className="section-heading section-space"><h2>Accepted fields</h2></div><FieldsTable fields={shown.accepted_fields ?? []} map={shown.citations} onSource={onSource}/>
        <RunDetails result={shown}/>
      </> : <div className="empty-note">No saved checklist for this document.</div>}
    </>}
  </div>;
}
