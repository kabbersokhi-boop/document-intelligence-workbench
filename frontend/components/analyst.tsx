'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowDownToLine, ArrowRight, ArrowUp, BookOpen, CircleHelp, FileText, GitCompareArrows, Layers3, Plus } from 'lucide-react';
import { Answer, Document, OpenSource, Saved } from './api';
import { AnswerText, SourceLinks } from './evidence';

export type Turn = { question: string; answer: Answer };
export type Conversation = { id: string; scope: string[]; turns: Turn[] };

const starters = [
  { label: 'Compare documents', detail: 'Find what two records have in common', icon: GitCompareArrows, question: 'What is the actual relationship between these documents?' },
  { label: 'Find a specific detail', detail: 'Get an answer with its source page', icon: CircleHelp, question: 'What are the most important requirements stated here?' },
  { label: 'Summarize a document', detail: 'Get an overview of the selected files', icon: Layers3, question: 'Summarize the key points and any important exceptions.' },
];

export function Analyst({ documents, scope, saved, thread, pending, problem, onScope, onStart, onLibrary, onSource, onSend }: {
  documents: Document[]; scope: string[]; saved?: Saved; thread?: Conversation; pending: string; problem: string;
  onScope: (scope: string[]) => void; onStart: () => void; onLibrary: () => void; onSource: OpenSource; onSend: (question: string) => void;
}) {
  const [picker, setPicker] = useState(false);
  const [draft, setDraft] = useState('');
  const [jump, setJump] = useState(false);
  const scroll = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const selected = documents.filter(doc => scope.includes(doc.doc_id));
  const available = selected.length > 0 && selected.every(doc => doc.ai_analysis_enabled);
  const turns = saved ? [{ question: saved.question, answer: saved }] : thread?.turns ?? [];

  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      if (scroll.current) scroll.current.scrollTop = pending || (thread?.turns.length && !saved) ? scroll.current.scrollHeight : 0;
    });
    return () => cancelAnimationFrame(frame);
  }, [saved, thread?.turns.length, pending]);

  function send(event?: React.FormEvent) {
    event?.preventDefault();
    if (!available || pending || !draft.trim()) return;
    onSend(draft.trim());
    setDraft('');
  }

  return <div className="analyst">
    <div className="analysis-toolbar">
      <div className="analysis-context"><div className="context-title">Document Analyst</div><span className="context-divider"/>{saved ? <span className="badge quiet"><BookOpen size={13}/> Saved answer</span> : <span className="context-subtitle">{selected.length ? `${selected.length} selected` : 'New conversation'}</span>}</div>
      {saved ? <button className="button small secondary" onClick={onStart}><Plus size={15}/> New conversation</button> :
      <div className="picker-wrap"><button className="button small secondary" aria-expanded={picker} disabled={Boolean(pending)} onClick={() => setPicker(!picker)}><FileText size={16}/> Documents <span className="button-count">{selected.length}</span></button>
        {picker && <div className="scope-picker"><div className="picker-title"><strong>Conversation documents</strong><button className="text-button" onClick={() => setPicker(false)}>Done</button></div>
          {documents.length ? documents.map(doc => <label className="scope-option" key={doc.doc_id}><input type="checkbox" checked={scope.includes(doc.doc_id)} onChange={event => onScope(event.target.checked ? [...scope, doc.doc_id] : scope.filter(id => id !== doc.doc_id))}/><span>{doc.filename}<small>{doc.page_count} pages · {doc.ai_analysis_enabled ? 'AI enabled' : 'Local only'}</small></span></label>) : <div className="empty-note">Upload a document in the library.</div>}
        </div>}</div>}
    </div>
    <div className="conversation-scroll" ref={scroll} onScroll={event => {const element = event.currentTarget; setJump(element.scrollHeight - element.scrollTop - element.clientHeight > 450);}}>
      {turns.length || pending ? <div className="conversation">
        {turns.map((turn, index) => <section className="turn" key={index}>
          <p className="question">{turn.question}</p>
          <div className="response"><div className="response-label"><span className="response-mark"><span/><span/><span/></span> Document Analyst</div>
            <AnswerText text={turn.answer.text} citations={turn.answer.citations} onSource={onSource}/>
            <SourceLinks citations={turn.answer.citations} onSource={onSource}/>
            {(turn.answer.receipt?.run_id || Boolean(turn.answer.warnings?.length)) && <details className="diagnostic-inline"><summary>Answer details</summary>{turn.answer.receipt?.run_id && <div>Composer run <code>{turn.answer.receipt.run_id}</code></div>}{turn.answer.warnings?.map(warning => <p key={warning}>{warning}</p>)}</details>}
          </div>
        </section>)}
        {pending && <section className="turn"><p className="question">{pending}</p><div className="reading" role="status"><span className="loading-dot"/> Reading the selected documents…</div></section>}
      </div> : <div className="welcome">
        <div className="welcome-emblem"><span/><span/><span/></div>
        <h1>What would you like<br className="welcome-break"/> to know?</h1>
        <p>Ask a question, compare documents, or find a detail. Open a numbered citation to see the evidence on the page.</p>
        <div className="starters">{starters.map(item => <button key={item.label} onClick={() => {setDraft(item.question); input.current?.focus();}}><item.icon size={19}/><span><strong>{item.label}</strong><small>{item.detail}</small></span><ArrowRight size={15}/></button>)}</div>
      </div>}
    </div>
    <div className="composer-area">
      {jump && <button className="jump-button icon-button" aria-label="Jump to latest message" onClick={() => scroll.current?.scrollTo({top: scroll.current.scrollHeight, behavior: 'smooth'})}><ArrowDown size={17}/></button>}
      {problem && <p className="notice error" role="alert">{problem}</p>}
      {saved ? <div className="saved-footer"><BookOpen size={16}/> This is a saved answer. <button className="text-button" onClick={onStart}>Start a conversation <ArrowRight size={14}/></button></div> : <>
        <form className="composer" onSubmit={send}>
          {selected.length > 0 && <div className="composer-files">{selected.map(doc => <button type="button" key={doc.doc_id} className="file-tag" onClick={() => setPicker(true)} disabled={Boolean(pending)} title={doc.filename}><FileText size={13}/><span>{doc.filename}</span></button>)}</div>}
          <div className="input-row"><textarea ref={input} aria-label="Ask about your documents" placeholder="Ask about your documents…" value={draft} onChange={event => setDraft(event.target.value)} maxLength={4000} rows={2} onKeyDown={event => {if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {event.preventDefault(); send();}}}/><button aria-label="Send question" className="send-button" disabled={!available || !draft.trim() || Boolean(pending)}><ArrowUp size={21}/></button></div>
        </form>
        <div className="composer-hint">{selected.length === 0 ? <button className="text-button" onClick={() => setPicker(true)}><Plus size={13}/> Select a document to start</button> : !available ? <button className="text-button" onClick={onLibrary}>Enable AI analysis for selected documents in the library <ArrowDownToLine size={13}/></button> : <span>Questions and relevant excerpts are sent to Composer.</span>}</div>
      </>}
    </div>
  </div>;
}
