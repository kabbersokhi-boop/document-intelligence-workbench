'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUpRight, BookOpen, FileStack, LibraryBig, Menu, MessageSquare, Plus, Settings2, Workflow, X } from 'lucide-react';
import { api, Answer, Citation, Details, Document, Job, message, Options, post, Saved, transfer } from './api';
import { Analyst, Conversation } from './analyst';
import { PdfViewer } from './evidence';
import { Library } from './library';
import { Extraction, Workflows } from './studio';
import { Reconciliation } from './reconciliation';
import { RFQ } from './rfq';

const tabs = [
  { key: 'analyst', name: 'Document Analyst', icon: MessageSquare },
  { key: 'library', name: 'Document Library', icon: LibraryBig },
  { key: 'extraction', name: 'Extraction Studio', icon: FileStack },
  { key: 'workflows', name: 'Workflows', icon: Workflow },
  { key: 'settings', name: 'Settings', icon: Settings2 },
] as const;

type View = typeof tabs[number]['key'];
const storageKey = 'document-workspace:conversations:v1';
const uploadKey = 'document-workspace:upload';

export default function Workspace() {
  const [view, setView] = useState<View>('analyst');
  const [documents, setDocuments] = useState<Document[]>([]);
  const [archive, setArchive] = useState<Saved[]>([]);
  const [options, setOptions] = useState<Options>();
  const [activeArchive, setActiveArchive] = useState('');
  const [details, setDetails] = useState<Details>();
  const [selectedId, setSelectedId] = useState('');
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeThread, setActiveThread] = useState('');
  const [scope, setScope] = useState<string[]>([]);
  const [pending, setPending] = useState('');
  const [problem, setProblem] = useState('');
  const [serverError, setServerError] = useState('');
  const [uploadError, setUploadError] = useState('');
  const [ready, setReady] = useState(false);
  const [source, setSource] = useState<Citation>();
  const [sourceRevision, setSourceRevision] = useState(0);
  const [mobileNav, setMobileNav] = useState(false);
  const [job, setJob] = useState<Job>();
  const [jobId, setJobId] = useState('');
  const [percent, setPercent] = useState<number>();
  const abortTransfer = useRef<() => void>(undefined);

  const refresh = useCallback(async () => {
    try {
      const [docs, saved, config] = await Promise.all([
        api<Document[]>('/documents'), api<Saved[]>('/workspace/saved'), api<Options>('/workspace/options'),
      ]);
      setDocuments(docs);
      setArchive(saved);
      setOptions(config);
      setServerError('');
    } catch (error) { setServerError(message(error)); }
  }, []);

  useEffect(() => {
    try { setConversations(JSON.parse(localStorage.getItem(storageKey) || '[]')); } catch {}
    try { setJobId(localStorage.getItem(uploadKey) || ''); } catch {}
    setReady(true);
    void refresh();
  }, [refresh]);

  useEffect(() => { if (ready) { try { localStorage.setItem(storageKey, JSON.stringify(conversations)); } catch {} } }, [conversations, ready]);

  const selected = documents.find(doc => doc.doc_id === selectedId)
    ?? documents.find(doc => doc.classification === 'invoice') ?? documents[0];
  const selectedDocumentId = selected?.doc_id;
  const classificationOverride = selected?.classification_override;

  useEffect(() => {
    if (!selectedDocumentId || view === 'analyst' || view === 'settings') return;
    const controller = new AbortController();
    setDetails(undefined);
    api<Details>(`/documents/${selectedDocumentId}/details`, {signal: controller.signal})
      .then(setDetails).catch(error => { if (!controller.signal.aborted) setServerError(message(error)); });
    return () => controller.abort();
  }, [selectedDocumentId, classificationOverride, view]);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    let timeout: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const current = await api<Job>(`/workspace/uploads/${jobId}`);
        if (!active) return;
        setJob(current);
        if (current.state === 'processing') timeout = setTimeout(poll, 500);
        else {
          setJobId('');
          localStorage.removeItem(uploadKey);
          if (current.doc_id) { setSelectedId(current.doc_id); void refresh(); }
        }
      } catch (error) {
        if (active) { setUploadError(message(error)); setJobId(''); localStorage.removeItem(uploadKey); }
      }
    }
    void poll();
    return () => { active = false; clearTimeout(timeout); };
  }, [jobId, refresh]);

  const activeSaved = archive.find(item => item.id === activeArchive);
  const thread = conversations.find(item => item.id === activeThread);
  const selectedScope = (thread?.scope ?? scope).filter(id => documents.some(doc => doc.doc_id === id));
  const usage = options ? Math.max(0, options.allowance - options.used) : undefined;

  function open(citation: Citation) {
    setSource(citation);
    setSourceRevision(revision => revision + 1);
  }

  function navigate(next: View) {
    setView(next); setSource(undefined); setMobileNav(false); setProblem('');
  }

  function start(initial: string[] = []) {
    setActiveArchive(''); setActiveThread(''); setScope(initial); navigate('analyst');
  }

  async function send(question: string) {
    if (!selectedScope.length || pending) return;
    const id = thread?.id ?? crypto.randomUUID();
    const before = thread?.turns ?? [];
    const scope = [...selectedScope];
    setPending(question); setProblem('');
    try {
      const answer = await api<Answer>('/query', post({
        doc_ids: scope, question, use_rerank: true,
        history: before.slice(-3).map(turn => ({ role: 'user', content: turn.question })),
        history_token: before.at(-1)?.answer.history_token ?? '',
      }));
      setConversations(items => [{ id, scope, turns: [...before, { question, answer }] }, ...items.filter(item => item.id !== id)]);
      setActiveThread(id);
      void refresh();
    } catch (error) { setProblem(message(error)); }
    finally { setPending(''); }
  }

  async function upload(file: File) {
    if (jobId || percent !== undefined) return;
    setUploadError('');
    if (!/\.pdf$/i.test(file.name)) { setUploadError('Choose a PDF file.'); return; }
    if (file.size > (options?.max_upload_mb ?? 100) * 1024 * 1024) { setUploadError(`Choose a PDF under ${options?.max_upload_mb ?? 100} MB.`); return; }
    setJob(undefined);
    setPercent(0);
    const sending = transfer(file, setPercent);
    abortTransfer.current = sending.cancel;
    try {
      const newJob = await sending.result;
      setJob(newJob);
      setJobId(newJob.id);
      localStorage.setItem(uploadKey, newJob.id);
    } catch (error) { setUploadError(message(error)); }
    finally { abortTransfer.current = undefined; setPercent(undefined); }
  }

  async function cancel() {
    if (abortTransfer.current) { abortTransfer.current(); return; }
    if (!jobId) return;
    try { setJob(await api<Job>(`/workspace/uploads/${jobId}`, { method: 'DELETE' })); }
    catch (error) { setUploadError(message(error)); }
  }

  return <div className="workspace">
    {mobileNav && <button className="nav-backdrop" aria-label="Close navigation" onClick={() => setMobileNav(false)}/>}
    <aside className={`sidebar ${mobileNav ? 'mobile-open' : ''}`} aria-label="Workspace navigation">
      <div className="brand"><div className="brand-icon"><span/><span/><span/></div><div><strong>Papertrail</strong><small>Document workspace</small></div><button className="icon-button mobile-only" aria-label="Close navigation" onClick={() => setMobileNav(false)}><X size={19}/></button></div>
      <button className="new-chat" onClick={() => start()} disabled={Boolean(pending)}><Plus size={19}/> New conversation</button>
      <nav className="primary-nav" aria-label="Workspace areas">{tabs.filter(tab => tab.key !== 'settings').map(tab => <button key={tab.key} type="button" className={view === tab.key ? 'active' : ''} aria-current={view === tab.key ? 'page' : undefined} onClick={() => navigate(tab.key)}><tab.icon size={17}/><span>{tab.name}</span></button>)}</nav>
      <div className="sidebar-history">
        {conversations.length > 0 && <div className="history-list"><div className="nav-label">Conversations</div>{conversations.map(item => <button key={item.id} className={view === 'analyst' && activeThread === item.id ? 'active' : ''} title={item.turns[0]?.question} disabled={Boolean(pending)} onClick={() => {setActiveArchive(''); setActiveThread(item.id); navigate('analyst');}}><MessageSquare size={15}/><span>{item.turns[0]?.question}</span></button>)}</div>}
        <div className="history-list"><div className="nav-label">Saved answers</div>{archive.length ? archive.map(item => <button key={item.id} className={view === 'analyst' && activeArchive === item.id ? 'active' : ''} title={item.question} disabled={Boolean(pending)} onClick={() => {setActiveThread(''); setActiveArchive(item.id); navigate('analyst');}}><BookOpen size={15}/><span>{item.question}</span></button>) : <small className="sidebar-empty">Saved answers will appear here.</small>}</div>
      </div>
      <div className="sidebar-bottom"><button className={view === 'settings' ? 'active' : ''} onClick={() => navigate('settings')}><Settings2 size={17}/> Settings</button><span className="workspace-status"><i/>{serverError ? 'Service unavailable' : 'Local workspace'}</span></div>
    </aside>
    <main className="main">
      <div className="mobile-header"><button className="icon-button" aria-label="Open navigation" onClick={() => setMobileNav(true)}><Menu size={21}/></button><strong>{tabs.find(tab => tab.key === view)?.name}</strong></div>
      {serverError && <div className="global-error notice error">{serverError} <button className="text-button" onClick={() => void refresh()}>Retry</button></div>}
      {view === 'library' && uploadError && <div className="global-error notice error" role="alert">{uploadError}</div>}
      <div className={`workspace-content ${source ? 'with-source' : ''}`}>
        <div className={`main-pane ${view === 'analyst' ? 'analyst-pane' : ''}`}>
          {view === 'analyst' && <Analyst key={activeArchive || activeThread || 'new'} saved={activeSaved} documents={documents} scope={selectedScope} thread={thread} pending={pending} problem={problem} onSource={open} onLibrary={() => {setSelectedId(selectedScope.find(id => !documents.find(doc => doc.doc_id === id)?.ai_analysis_enabled) ?? ''); navigate('library');}} onScope={newScope => {if (thread?.turns.length) start(newScope); else setScope(newScope);}} onStart={() => start(activeSaved?.citations.map(cite => cite.doc_id).filter((id, index, ids) => ids.indexOf(id) === index) ?? [])} onSend={send}/>}
          {view === 'library' && <Library documents={documents} selected={selected} details={details} options={options} job={job} percent={percent} onSelect={doc => setSelectedId(doc.doc_id)} onUpload={upload} onCancel={cancel} onChange={refresh} onSource={open}/>}
          {view === 'extraction' && <Extraction documents={documents} selected={selected} details={details} saved={archive} onSelect={setSelectedId} onSource={open} onRun={refresh}/>}
          {view === 'workflows' && <Workflows documents={documents} selected={selected} details={details} onSelect={setSelectedId} onSource={open} onRun={refresh} rfq={<RFQ documents={documents} onSource={open} onRun={refresh}/>} extra={<Reconciliation documents={documents} job={job} percent={percent} uploadError={uploadError} onUpload={upload} onCancel={cancel} onSource={open}/>}/>}
          {view === 'settings' && <div className="view-body"><header className="page-heading"><h1>Settings</h1><p>Review the local workspace, analysis access, and verification details.</p></header>
            <section className="settings-section"><h2>Workspace</h2><dl><div><dt>Analysis provider</dt><dd>{options?.provider === 'cursor_composer' ? 'Cursor Composer' : options?.provider ?? 'Unavailable'}</dd></div><div><dt>Local allowance</dt><dd>{usage === undefined ? 'Unavailable' : `${usage} remaining · ${options?.used} of ${options?.allowance} used`}</dd></div><div><dt>Documents</dt><dd>{documents.length} indexed</dd></div><div><dt>Upload limits</dt><dd>{options?.max_pages ?? '—'} pages · {options?.max_upload_mb ?? '—'} MB</dd></div></dl></section>
            <section className="settings-section"><h2>Evaluation and diagnostics</h2><p>Recorded retrieval evaluation on eight held-out questions from the synthetic sample corpus.</p>
            <div className="table-wrap"><table className="data-table"><thead><tr><th>Method</th><th>Recall @ 5</th><th>Mean reciprocal rank</th><th>Correct page</th></tr></thead><tbody><tr><td>Keyword</td><td>1.000</td><td>0.938</td><td>1.000</td></tr><tr><td>Semantic</td><td>1.000</td><td>1.000</td><td>1.000</td></tr><tr><td>Combined</td><td>1.000</td><td>1.000</td><td>1.000</td></tr></tbody></table></div>
            <p>Saved and live answers include run details. The recorded benchmark measured retrieval on source text.</p><a className="text-button" href="http://127.0.0.1:8501" target="_blank" rel="noreferrer">Streamlit fallback and evaluation <ArrowUpRight size={15}/></a></section>
          </div>}
        </div>
        {source && <PdfViewer key={sourceRevision} citation={source} document={documents.find(doc => doc.doc_id === source.doc_id)} onClose={() => setSource(undefined)}/>}
      </div>
    </main>
  </div>;
}
