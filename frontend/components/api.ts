export const prefix = '/api/workspace';

export type Geometry = { page: number; x0: number; x1: number; y0: number; y1: number };
export type Citation = {
  cite_id: string; chunk_id: string; doc_id: string; filename: string;
  page_start: number; page_end: number; section: string; kind: string; excerpt: string;
  table_columns?: string[] | null; table_rows?: string[][] | null; boxes?: Geometry[] | null;
};
export type Field = {
  name: string; value: string; quote?: string; citation_ids?: string[];
  support_status?: string; support_reason?: string; reason?: string;
  support_kind?: 'direct' | 'calculated';
  calculation?: { operation: string; operands: { name: string; value: string; quote: string; citation_id: string }[] };
};
export type Classification = {
  classification: string; classification_override: string | null; detected_classification: string;
  classification_reason: string; indexed_classification: string; indexed_classification_reason: string;
};
export type Document = Classification & {
  doc_id: string; filename: string; page_count: number; chunks: number;
  sha256: string; ai_analysis_enabled: boolean; truncated: boolean; page_outcomes: Record<string, number>;
};
export type Grid = { citation_id: string; page: number; section: string; columns: string[]; rows: string[][]; citation: Citation };
export type Details = Classification & {
  doc_id: string; document_types: Record<string, string>; created_at: string; warnings: string[]; page_status: Record<string, string>;
  page_methods: Record<string, string>; instruction: string; tables: Grid[];
};
export type Receipt = { run_id?: string; configured_model?: string; reported_model?: string; latency_ms?: number; duration_ms?: number };
export type Answer = { text: string; citations: Citation[]; warnings?: string[]; history_token?: string; receipt?: Receipt };
export type Saved = Answer & { id: string; question: string; document: string; created_at: string; fields: Field[] };
export type RecordResult = {
  summary: string; citations: Citation[]; fields: Field[]; warnings?: string[]; receipt?: Receipt;
  classification?: string; decision?: string; accepted_fields?: Field[]; rejected_fields?: Field[];
};
export type Options = { provider: string; max_pages: number; max_upload_mb: number; allowance: number; used: number; authorization_required: boolean };
export type Job = { id: string; filename: string; state: 'processing' | 'complete' | 'cancelled' | 'failed'; message: string; doc_id: string | null };
export type OpenSource = (citation: Citation) => void;

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(prefix + path, { cache: 'no-store', ...init });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === 'string' ? detail : 'The request could not be completed.');
  }
  return response.status === 204 ? undefined as T : response.json();
}

export function post(body: unknown, method = 'POST'): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}

export function transfer(file: File, progress: (percent: number) => void) {
  const xhr = new XMLHttpRequest();
  const result = new Promise<Job>((resolve, reject) => {
    xhr.open('POST', prefix + '/workspace/uploads');
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) progress(Math.round(event.loaded / event.total * 100));
    };
    xhr.onerror = () => reject(new Error('The upload connection was interrupted.'));
    xhr.onabort = () => reject(new Error('Upload cancelled.'));
    xhr.onload = () => {
      try {
        const result = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) resolve(result);
        else reject(new Error(result.detail || 'The PDF could not be uploaded.'));
      } catch { reject(new Error('The document service returned an unexpected response.')); }
    };
    const form = new FormData();
    form.append('file', file);
    xhr.send(form);
  });
  return { result, cancel: () => xhr.abort() };
}

export function download(name: string, body: string, mime: string) {
  const link = window.document.createElement('a');
  link.href = URL.createObjectURL(new Blob([body], { type: mime }));
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}

export function csv(rows: (string | number | null | undefined)[][]) {
  return rows.map(row => row.map(cell => {
    let value = String(cell ?? '');
    if (/^\s*[=+\-@]/.test(value) || /^[\t\r\n]/.test(value)) value = "'" + value;
    return '"' + value.replaceAll('"', '""') + '"';
  }).join(',')).join('\r\n');
}

export const message = (error: unknown) => error instanceof Error ? error.message : 'The request could not be completed.';
export const documentName = (name: string) => name.replace(/\.pdf$/i, '').replaceAll('_', ' ');
export const titleCase = (text: string) => text.replaceAll('_', ' ').replace(/^./, letter => letter.toUpperCase());

export const classificationLabel = (type: string, choices?: Record<string, string>) =>
  choices?.[type] ?? (type === 'technical' ? 'Technical specification' : type === 'contract' ? 'Contract or agreement' : titleCase(type));
