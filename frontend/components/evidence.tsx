'use client';

import { useEffect, useState } from 'react';
import { ArrowUpRight, ChevronLeft, ChevronRight, FileText, Minus, Plus, X } from 'lucide-react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Citation, Document, OpenSource, prefix } from './api';

export function AnswerText({ text, citations, onSource }: { text: string; citations: Citation[]; onSource: OpenSource }) {
  const aliases = new Map(citations.flatMap((cite, i) => [[cite.cite_id || cite.chunk_id, i]]));
  const numbered = text.replace(/\[((?:c|s)\d+)\]/g, (original, id) => {
    const index = aliases.get(id);
    return index === undefined ? original : `[${index + 1}](#source-${index})`;
  });
  return <div className="prose">
    <Markdown remarkPlugins={[remarkGfm]} components={{
      a({ href, children }) {
        if (href?.startsWith('#source-')) {
          const index = Number(href.slice(8));
          const cite = citations[index];
          if (cite) return <button className="citation-number" title={`${cite.filename}, page ${cite.page_start}`} aria-label={`Citation ${index + 1}: ${cite.filename}, page ${cite.page_start}`} onClick={() => onSource(cite)}>{index + 1}</button>;
        }
        return <span>{children}</span>;
      },
      img() { return null; },
    }}>{numbered}</Markdown>
  </div>;
}

export function SourceLinks({ citations, onSource }: { citations: Citation[]; onSource: OpenSource }) {
  if (!citations.length) return null;
  return <div className="source-links" aria-label="Answer sources">
    <span>Sources</span>{citations.map((cite, index) => <button key={`${cite.cite_id}-${index}`} onClick={() => onSource(cite)} className="source-pill" title={cite.filename}>
      <span className="pill-number">{index + 1}</span>{cite.filename || 'Document'} <small>p. {cite.page_start}</small>
    </button>)}
  </div>;
}

export function PdfViewer({ citation, document, onClose }: { citation: Citation; document?: Document; onClose: () => void }) {
  const [page, setPage] = useState(citation.page_start);
  const [zoom, setZoom] = useState(100);
  const [image, setImage] = useState('');
  const [error, setError] = useState('');
  const [version, setVersion] = useState(0);
  const total = document?.page_count ?? citation.page_end;
  const boxes = (citation.boxes ?? []).filter(box => box.page === page).slice(0, 300);
  const boxKey = JSON.stringify(boxes);

  useEffect(() => {
    if (!citation.doc_id || !document) return;
    const controller = new AbortController();
    let url = '';
    fetch(`${prefix}/documents/${citation.doc_id}/pages/${page}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: `{"boxes":${boxKey}}`,
      signal: controller.signal,
    }).then(async response => {
      if (!response.ok) throw new Error((await response.json()).detail || 'Page unavailable.');
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setImage(url);
    }).catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url); };
  }, [citation.doc_id, document, page, boxKey, version]);

  function go(next: number) {
    const target = Math.max(1, Math.min(total, next));
    if (target === page) return;
    setImage('');
    setError('');
    setPage(target);
  }

  return <aside className="pdf-panel" aria-label="PDF source viewer">
    <div className="viewer-top"><div className="viewer-title"><span className="square-icon"><FileText size={17} /></span><div><strong>Source preview</strong><small title={citation.filename}>{citation.filename}</small></div></div><button aria-label="Close source viewer" className="icon-button" onClick={onClose}><X size={19}/></button></div>
    <div className="viewer-toolbar">
      <div className="joined"><button onClick={() => go(page - 1)} disabled={page <= 1} aria-label="Previous page"><ChevronLeft size={17}/></button>
        <input key={page} aria-label="PDF page number" inputMode="numeric" defaultValue={page} onBlur={event => {const value = Number(event.target.value); if (Number.isInteger(value)) go(value); event.target.value = String(Math.max(1, Math.min(total, value || page)));}} onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur(); }}/><span>/ {total}</span>
        <button onClick={() => go(page + 1)} disabled={page >= total} aria-label="Next page"><ChevronRight size={17}/></button></div>
      <div className="viewer-actions"><div className="joined zoom"><button disabled={zoom <= 75} aria-label="Zoom out" onClick={() => setZoom(zoom - 25)}><Minus size={15}/></button><small>{zoom}%</small><button disabled={zoom >= 200} aria-label="Zoom in" onClick={() => setZoom(zoom + 25)}><Plus size={15}/></button></div>
        {document && <a title="Open original PDF" aria-label="Open original PDF" target="_blank" rel="noreferrer" className="icon-button" href={`${prefix}/documents/${citation.doc_id}/pdf#page=${page}`}><ArrowUpRight size={18}/></a>}</div>
    </div>
    <div className="pdf-surface">
      {!document ? <div className="empty-note">The source PDF is unavailable. The saved quotation is below.</div> : error ? <div className="empty-note">{error} <button className="text-button" onClick={() => {setError(''); setVersion(version + 1);}}>Retry</button></div> : image ? (
        // The preview is a short-lived object URL, so the browser renders it directly.
        // eslint-disable-next-line @next/next/no-img-element
        <img src={image} alt={`Page ${page} of ${citation.filename}`} style={{ width: `${zoom}%` }} />
      ) : <div className="skeleton paper-skeleton" aria-label="Loading page preview"/>}
    </div>
    {citation.excerpt && <div className="viewer-evidence"><div><strong>{citation.section}</strong><span className="badge">{boxes.length ? 'Evidence highlighted' : `Page ${citation.page_start}`}</span></div><p>{citation.excerpt}</p></div>}
  </aside>;
}
