'use client';

import { useRef, useState } from 'react';
import { ArrowUpRight, CloudUpload, FileText, FolderOpen, Search, ShieldCheck, Trash2 } from 'lucide-react';
import { api, Citation, Details, Document, Job, message, OpenSource, Options, post, titleCase } from './api';

export function Library({ documents, selected, details, options, job, percent, onSelect, onUpload, onCancel, onChange, onSource }: {
  documents: Document[]; selected?: Document; details?: Details; options?: Options; job?: Job;
  percent?: number; onSelect: (doc: Document) => void; onUpload: (file: File) => void; onCancel: () => void;
  onChange: () => void; onSource: OpenSource;
}) {
  const [filter, setFilter] = useState('');
  const [search, setSearch] = useState('');
  const [hits, setHits] = useState<Citation[]>();
  const [busy, setBusy] = useState(false);
  const [authorized, setAuthorized] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [problem, setProblem] = useState('');
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const uploading = percent !== undefined || job?.state === 'processing';
  const results = documents.filter(doc => doc.filename.toLowerCase().includes(filter.toLowerCase()));

  async function find(event: React.FormEvent) {
    event.preventDefault();
    if (!selected || !search.trim()) return;
    setBusy(true); setHits(undefined); setProblem('');
    try { setHits(await api(`/documents/${selected.doc_id}/search`, post({ question: search.trim() }))); }
    catch (error) { setProblem(message(error)); }
    finally { setBusy(false); }
  }

  async function approval(approved: boolean) {
    if (!selected) return;
    setProblem('');
    try {
      await api(`/documents/${selected.doc_id}/cloud-approval`, post({ sha256: selected.sha256, approved, authorized_to_share: authorized }, 'PUT'));
      setAuthorized(false); onChange();
    } catch (error) { setProblem(message(error)); }
  }

  async function remove() {
    if (!selected) return;
    try { await api(`/documents/${selected.doc_id}`, { method: 'DELETE' }); setConfirmDelete(false); onChange(); }
    catch (error) { setProblem(message(error)); }
  }

  return <div className="view-body">
    <header className="page-heading"><h1>Document Library</h1><p>Upload PDFs, search their contents, and manage access.</p></header>
    <input className="sr-only" type="file" aria-label="Upload PDF" ref={input} accept="application/pdf,.pdf" onChange={event => {const file = event.target.files?.[0]; if (file && !uploading) onUpload(file); event.target.value = '';}}/>
    <div className={`upload-zone ${dragging ? 'dragging' : ''}`} onDragOver={event => {event.preventDefault(); setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={event => {event.preventDefault(); setDragging(false); const file = event.dataTransfer.files[0]; if (file && !uploading) onUpload(file);}}>
      <span className="square-icon"><CloudUpload size={22}/></span><div><strong>Upload a PDF</strong><small>Drop a file here · Up to {options?.max_pages ?? 500} pages and {options?.max_upload_mb ?? 100} MB</small></div><button className="button secondary" onClick={() => input.current?.click()} disabled={uploading}>Choose file</button>
    </div>
    {(job || percent !== undefined) && <div className={`upload-state ${job?.state === 'failed' ? 'error' : ''}`} role="status"><div><strong>{job?.filename ?? 'Uploading PDF'}</strong><small>{job?.message ?? `Transferring file · ${percent}%`}</small></div>{uploading && <button className="button small secondary" onClick={onCancel}>Cancel indexing</button>}</div>}
    <section className="section-space">
      <div className="section-heading"><div><h2>Workspace documents</h2><small>{documents.length} {documents.length === 1 ? 'document' : 'documents'}</small></div>
        <label className="search-box"><Search size={16}/><input aria-label="Filter documents" placeholder="Filter documents…" value={filter} onChange={event => setFilter(event.target.value)}/></label></div>
      <div className="table-wrap document-list">
        <table className="data-table"><thead><tr><th>Name</th><th>Class</th><th>Pages</th><th>Analysis</th><th><span className="sr-only">Select</span></th></tr></thead><tbody>
          {results.map(doc => <tr key={doc.doc_id} className={selected?.doc_id === doc.doc_id ? 'selected-row' : ''}>
            <td><button className="document-button" onClick={() => {onSelect(doc); setSearch(''); setHits(undefined); setProblem(''); setAuthorized(false); setConfirmDelete(false);}}><FileText size={17}/><span>{doc.filename}</span></button></td>
            <td>{titleCase(doc.classification)}</td><td>{doc.page_count}</td><td><span className={`badge ${doc.ai_analysis_enabled ? 'positive' : 'neutral'}`}>{doc.ai_analysis_enabled ? 'Enabled' : 'Local only'}</span></td><td><button className="icon-button" title="Open PDF" aria-label={`Open ${doc.filename}`} onClick={() => onSource({doc_id: doc.doc_id, filename: doc.filename, page_start: 1, page_end: doc.page_count, cite_id: '', chunk_id: '', excerpt: '', section: '', kind: ''})}><ArrowUpRight size={17}/></button></td>
          </tr>)}
        </tbody></table>
        {!results.length && <div className="empty-note"><FolderOpen size={20}/> {documents.length ? 'No documents match this filter.' : 'Upload your first document to get started.'}</div>}
      </div>
    </section>
    {selected && <section className="section-space">
      <div className="section-heading"><div><h2>{selected.filename}</h2><small>{details?.classification_reason ?? titleCase(selected.classification)}</small></div><button className="icon-button" aria-label="Remove document" title="Remove document" onClick={() => setConfirmDelete(!confirmDelete)}><Trash2 size={18}/></button></div>
      {confirmDelete && <div className="notice error action-notice">Remove this PDF and its local index? Saved answer quotations remain in history.<button className="button small danger" onClick={remove}>Remove PDF</button><button className="button small secondary" onClick={() => setConfirmDelete(false)}>Keep PDF</button></div>}
      <p className="coverage">{['readable','blank','failed','unprocessed'].map(key => `${selected.page_outcomes[key] ?? 0} ${key}`).join(' · ')}</p>
      {selected.truncated && <p className="notice">This index covers only part of the original PDF.</p>}
      {options?.authorization_required && <div className="authorization">
        <ShieldCheck size={19}/><div><strong>External AI analysis</strong><p>Only selected excerpts and questions are sent to Composer.</p>
        {selected.ai_analysis_enabled ? <button className="button small secondary" onClick={() => approval(false)}>Revoke AI access</button> : <>
          <label className="check"><input type="checkbox" checked={authorized} onChange={event => setAuthorized(event.target.checked)}/> I confirm I’m authorized to share this document.</label><button className="button small primary" onClick={() => approval(true)} disabled={!authorized}>Enable AI analysis</button>
        </>}</div>
      </div>}
      <form onSubmit={find} className="inline-form"><label className="search-box"><Search size={16}/><input aria-label="Search this PDF locally" placeholder="Search this PDF locally…" value={search} onChange={event => setSearch(event.target.value)}/></label><button className="button secondary" disabled={busy || !search.trim()}>{busy ? 'Searching…' : 'Search'}</button></form>
      {problem && <p className="notice error" role="alert">{problem}</p>}
      {hits && (hits.length ? <div className="local-results">{hits.map(hit => <button key={`${hit.chunk_id}-${hit.page_start}`} onClick={() => onSource(hit)}><span><small>{hit.section}</small><strong>Page {hit.page_start}</strong></span><span>{hit.excerpt}</span><ArrowUpRight size={15}/></button>)}</div> : <p className="empty-note">No matching passages.</p>)}
    </section>}
  </div>;
}
