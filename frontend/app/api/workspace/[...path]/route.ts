import type { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const documentPath = /^documents\/[a-f0-9]{8,32}(?:\/(?:details|search|pdf|extract|workflow|classification|cloud-approval|pages\/\d{1,4}))?$/;
const workspacePath = /^workspace\/(?:options|saved|reconcile|rfq\/extract-email|(?:rfq|uploads)(?:\/[a-f0-9]{32})?)$/;

async function forward(request: NextRequest, context: RouteContext<'/api/workspace/[...path]'>) {
  const { path } = await context.params;
  const endpoint = path.join('/');
  if (!['health', 'documents', 'query'].includes(endpoint) && !documentPath.test(endpoint) && !workspacePath.test(endpoint)) {
    return Response.json({ detail: 'Unknown workspace endpoint.' }, { status: 404 });
  }

  const mutation = request.method !== 'GET';
  const origin = request.headers.get('origin');
  if (mutation && origin && new URL(origin).host !== request.headers.get('host')) {
    return Response.json({ detail: 'Open this request from the workspace.' }, { status: 403 });
  }

  const backend = process.env.DIW_BACKEND_URL || 'http://127.0.0.1:8101';
  const upstream = new URL('/' + endpoint, backend);
  upstream.search = request.nextUrl.search;
  const headers = new Headers();
  for (const name of ['content-type', 'content-length', 'range']) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  try {
    const init: RequestInit & { duplex?: 'half' } = { method: request.method, headers, cache: 'no-store', signal: request.signal };
    if (mutation && request.body) {
      init.body = request.body;
      init.duplex = 'half';
    }
    const res = await fetch(upstream, init);
    const out = new Headers({ 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' });
    for (const name of ['content-type', 'content-disposition', 'accept-ranges', 'content-range']) {
      const value = res.headers.get(name);
      if (value) out.set(name, value);
    }
    return new Response(res.body, { status: res.status, headers: out });
  } catch {
    return Response.json({ detail: 'The local document service is unavailable.' }, { status: 503 });
  }
}

export const GET = forward;
export const POST = forward;
export const PUT = forward;
export const DELETE = forward;
