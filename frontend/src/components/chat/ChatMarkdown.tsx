import React, { useMemo, useState } from 'react';
import { Download, Loader2, Presentation } from 'lucide-react';
import ReactMarkdown, { defaultUrlTransform, type Components, type UrlTransform } from 'react-markdown';
import { useQuery } from 'react-query';
import { useAuth } from '../../contexts/AuthContext';
import { API_BASE_URL, apiClient } from '../../services/api';
import type { PresentationJob } from '../../types';
import { isPresentationJobId, presentationIdFromLink } from '../../utils/presentationDownload';
import type { AgentToolCall } from '../agent/useAgentWebSocket';

export function PresentationDownloadButton({ jobId, children }: { jobId: string; children: React.ReactNode }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const download = async () => {
    setError('');
    setBusy(true);
    try {
      await apiClient.downloadPresentation(jobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not download the presentation.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={download}
        disabled={busy}
        aria-busy={busy}
        className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-primary-300 bg-primary-50 px-2.5 py-1.5 align-middle text-left text-sm font-medium text-primary-800 hover:bg-primary-100 disabled:cursor-wait"
      >
        {busy ? <Loader2 aria-hidden className="h-4 w-4 shrink-0 animate-spin" /> : <Download aria-hidden className="h-4 w-4 shrink-0" />}
        <span className="min-w-0 [overflow-wrap:anywhere]">{busy ? 'Downloading…' : children}</span>
      </button>
      {error && <span role="alert" className="mt-1 block text-sm text-red-700">{error}</span>}
    </>
  );
}

function presentationStatus(job: PresentationJob, jobId: string) {
  switch (job.status) {
    case 'completed':
      if (!job.file_path && !job.download_url) return 'No file was saved for this presentation.';
      return <PresentationDownloadButton jobId={jobId}>Download PowerPoint</PresentationDownloadButton>;
    case 'failed':
      return <span className="text-red-700">Presentation generation failed. Please try generating it again.</span>;
    case 'cancelled':
      return 'Presentation cancelled.';
    case 'pending':
      return 'Queued for generation';
    case 'generating':
      return `Generating slides · ${job.progress}%`;
  }
}

/** The tool finishes when the job is queued. Only the worker knows when the file is ready. */
function PresentationResult({ jobId }: { jobId: string }) {
  const { user } = useAuth();
  const { data: job, isError, isFetching, refetch } = useQuery(
    ['chatPresentation', user?.id, jobId],
    () => apiClient.getPresentationJob(jobId),
    {
      retry: false,
      refetchInterval: (data, query) =>
        query.state.status !== 'error' && (data?.status === 'pending' || data?.status === 'generating')
          ? 4000 : false,
    }
  );

  return (
    <div className="mt-2 space-y-2 rounded-lg border border-gray-200 bg-white p-3 text-sm text-gray-900">
      <div className="flex items-start gap-2">
        <Presentation aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-primary-700" />
        <span className="min-w-0 font-medium [overflow-wrap:anywhere]">{job?.title || 'PowerPoint presentation'}</span>
      </div>
      <div role="status">
        {isError ? (
          <span className="text-gray-700">
            Could not load this presentation.{' '}
            <button type="button" className="font-medium text-primary-700 underline" disabled={isFetching} onClick={() => refetch()}>
              Try again
            </button>
          </span>
        ) : job ? presentationStatus(job, jobId) : 'Checking progress…'}
      </div>
    </div>
  );
}

function presentationJobs(calls?: AgentToolCall[], jobId?: string) {
  const ids = new Set<string>();
  if (isPresentationJobId(jobId)) ids.add(jobId.toLowerCase());
  for (const call of calls || []) {
    if (call.status !== 'completed') continue;
    const output = call.tool_output;
    const id = output?.presentation_job_id ?? output?.data?.presentation_job_id ??
      (output?.job_type === 'presentation' ? output.job_id : undefined);
    if (isPresentationJobId(id)) ids.add(id.toLowerCase());
  }
  return Array.from(ids);
}

// Some saved replies point to a model's temporary filesystem. Mark those
// links before Markdown removes the unsupported protocol.
const chatUrl: UrlTransform = (url, key, node) => {
  if (key === 'href' && /^(?:sandbox:|attachment:|\/mnt\/data\/)[^?#]+\.pptx(?:[?#]|$)/i.test(url)) {
    node.properties.dataMissingPresentation = true;
    return '/presentations';
  }
  return defaultUrlTransform(url);
};

type ChatMarkdownProps = React.ComponentProps<typeof ReactMarkdown> & {
  toolCalls?: AgentToolCall[];
  presentationJobId?: string;
};

/** Support saved replies with Markdown links as well as structured tool results. */
export default function ChatMarkdown({ toolCalls, presentationJobId, ...props }: ChatMarkdownProps) {
  const jobs = useMemo(() => presentationJobs(toolCalls, presentationJobId), [toolCalls, presentationJobId]);
  const components = useMemo<Components>(() => ({
    a({ href, children, node, ...rest }) {
      if (node?.properties.dataMissingPresentation) {
        if (jobs.length) return <>{children}</>;
        return <span>No PowerPoint file was attached. <a href="/presentations">Open Presentations</a></span>;
      }
      const jobId = presentationIdFromLink(href, API_BASE_URL);
      if (!jobId) return <a href={href} {...rest}>{children}</a>;
      if (jobs.includes(jobId)) return <>{children}</>;
      return <PresentationDownloadButton jobId={jobId}>{children || 'Download PowerPoint'}</PresentationDownloadButton>;
    },
  }), [jobs]);

  return (
    <>
      <ReactMarkdown {...props} components={components} urlTransform={chatUrl} />
      {jobs.map(jobId => <PresentationResult key={jobId} jobId={jobId} />)}
    </>
  );
}
