const jobIdPattern = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

export const isPresentationJobId = (value: unknown): value is string =>
  typeof value === 'string' && jobIdPattern.test(value);

/** Recognize API links and storage keys found in older replies. Only the ID
 * crosses into the authenticated request, never a URL supplied by a message. */
export function presentationIdFromLink(href?: string, apiBase?: string): string | undefined {
  if (!href || href.startsWith('//')) return;
  try {
    const site = window.location.origin;
    const api = new URL(apiBase || '/', site);
    const link = new URL(href, site);
    if (link.username || link.password || (link.origin !== site && link.origin !== api.origin)) return;
    let path = link.pathname;
    const prefix = api.pathname.replace(/\/$/, '');
    if (prefix && link.origin === api.origin && path.startsWith(prefix + '/')) {
      path = path.slice(prefix.length);
    }
    const match = path.match(/^\/(?:api\/v1\/)?presentations\/([^/]+)\/(?:download\/?|[^/]+\.pptx)$/i);
    if (match && isPresentationJobId(match[1])) return match[1].toLowerCase();
  } catch {
    // A malformed link is never a reason to make an authenticated request.
  }
}

function downloadName(disposition: string, jobId: string): string {
  const encoded = disposition.match(/(?:^|;)\s*filename\*=utf-8'[^']*'([^;]+)/i);
  const fallback = disposition.match(/(?:^|;)\s*filename=(?:"([^"]+)"|([^;]+))/i);
  let name = fallback?.[1] || fallback?.[2] || '';
  if (encoded) {
    try {
      name = decodeURIComponent(encoded[1].trim());
    } catch {
      // Keep the server's ASCII fallback.
    }
  }
  name = name.replace(/[\\/:*?"<>|\r\n]/g, '_').trim();
  return /.+\.pptx$/i.test(name) ? name : `presentation_${jobId}.pptx`;
}

export function savePresentation(bytes: ArrayBuffer, disposition: string, jobId: string) {
  // A proxy can return a login page or JSON with HTTP 200. PowerPoint files
  // are ZIP packages and start with a local file header.
  const header = new Uint8Array(bytes, 0, Math.min(bytes.byteLength, 4));
  if (header[0] !== 0x50 || header[1] !== 0x4b || header[2] !== 3 || header[3] !== 4) {
    throw new Error('The server returned an invalid PowerPoint file. Please try again.');
  }
  const file = new Blob([bytes], {
    type: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  });
  const link = document.createElement('a');
  link.download = downloadName(disposition, jobId);
  link.href = URL.createObjectURL(file);
  document.body.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
    // Give the browser time to start reading the file before releasing it.
    window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
}
