import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from 'react-query';
import { apiClient } from '../../../services/api';
import { presentationIdFromLink } from '../../../utils/presentationDownload';
import ChatMarkdown from '../ChatMarkdown';

jest.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'owner' } }),
}));

jest.mock('../../../services/api', () => ({
  API_BASE_URL: 'https://api.example.test',
  apiClient: { getPresentationJob: jest.fn(), downloadPresentation: jest.fn() },
}));

// The global Jest stub renders Markdown as text. Exercise the actual renderer
// supplied for a link by passing it the href as the message.
jest.mock('react-markdown', () => ({
  __esModule: true,
  defaultUrlTransform: (href: string) => href,
  default: ({ components, children, urlTransform }: any) => {
    const React = require('react');
    const node = { tagName: 'a', properties: {} };
    return children ? React.createElement(components.a, { href: urlTransform(children, 'href', node), node }, 'Download slides') : null;
  },
}));

const id = '11d5b273-0606-44ec-ba9a-580c7b7e8444';
const path = `/api/v1/presentations/${id}/download`;
const call = {
  id: 'job', tool_name: 'generate_slides_for_source', tool_input: {},
  status: 'completed' as const, tool_output: { presentation_job_id: id },
};
const getJob = apiClient.getPresentationJob as jest.Mock;
const download = apiClient.downloadPresentation as jest.Mock;

function showJob(message = '') {
  const client = new QueryClient({ defaultOptions: { queries: { cacheTime: 0 } } });
  render(
    <QueryClientProvider client={client}>
      <ChatMarkdown toolCalls={[call, { ...call, id: 'duplicate' }]}>{message}</ChatMarkdown>
    </QueryClientProvider>
  );
  return client;
}

beforeEach(() => {
  getJob.mockReset();
  download.mockReset().mockResolvedValue(undefined);
});

it.each([
  path, path + '/?token=ignore#download', 'https://api.example.test' + path,
  window.location.origin + path, `presentations/${id}/Team%20notes.pptx`, path.toUpperCase(),
])('uses only the job ID from a saved chat link (%s)', async href => {
  render(<ChatMarkdown>{href}</ChatMarkdown>);
  expect(getJob).not.toHaveBeenCalled();
  expect(download).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Download slides' }));
  await screen.findByRole('button', { name: 'Download slides' });
  expect(download).toHaveBeenCalledWith(id);
  expect(download).toHaveBeenCalledTimes(1);
});

it.each([
  '/papers', '/api/v1/presentations/invalid/download', '/other' + path,
  `/api/v1/documents/${id}/download`, path + '/other', 'https://elsewhere.test' + path,
  'https://elsewhere.test/mnt/data/real.pptx', '/presentations',
])('preserves unrelated links (%s)', href => {
  render(<ChatMarkdown>{href}</ChatMarkdown>);
  expect(screen.getByRole('link')).toHaveAttribute('href', href);
  expect(getJob).not.toHaveBeenCalled();
  expect(download).not.toHaveBeenCalled();
});

it.each(['sandbox:/mnt/data/slides.pptx', '/mnt/data/slides.pptx', 'attachment:slides.pptx'])(
  'explains a missing attachment instead of navigating to %s', href => {
    render(<ChatMarkdown>{href}</ChatMarkdown>);
    expect(screen.getByText(/No PowerPoint file was attached/)).toBeVisible();
    expect(screen.getByRole('link', { name: 'Open Presentations' })).toHaveAttribute('href', '/presentations');
    expect(download).not.toHaveBeenCalled();
    expect(getJob).not.toHaveBeenCalled();
  }
);

it('uses the actual job when the reply also mentions a temporary file', async () => {
  getJob.mockResolvedValueOnce({ title: 'Team notes', status: 'completed', file_path: 'notes.pptx' });
  showJob('sandbox:/mnt/data/slides.pptx');
  expect(await screen.findByRole('button', { name: 'Download PowerPoint' })).toBeVisible();
  expect(screen.queryByRole('link')).toBeNull();
  expect(screen.queryByText(/No PowerPoint file/)).toBeNull();
});

it('offers another status check after a lookup fails and never downloads a missing file', async () => {
  getJob.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ title: 'Team notes', status: 'completed' });
  showJob();
  fireEvent.click(await screen.findByRole('button', { name: 'Try again' }));
  expect(await screen.findByText(/No file was saved/)).toBeVisible();
  expect(screen.queryByRole('button')).toBeNull();
  expect(download).not.toHaveBeenCalled();
});

it('never resolves untrusted origins or credentials as local jobs', () => {
  const api = 'https://api.example.test';
  for (const source of ['https://api.example.test.example.org', 'https://user@api.example.test', '//api.example.test', 'javascript:']) {
    expect(presentationIdFromLink(source + path, api)).toBeUndefined();
  }
});

it('blocks duplicate clicks, shows the error in chat and lets the user retry', async () => {
  let reject: (err: Error) => void;
  download.mockReturnValueOnce(new Promise((_, fail) => { reject = fail; }));
  render(<ChatMarkdown>{path}</ChatMarkdown>);
  fireEvent.click(screen.getByRole('button'));
  expect(screen.getByRole('button')).toBeDisabled();
  fireEvent.click(screen.getByRole('button'));
  expect(download).toHaveBeenCalledTimes(1);
  await act(async () => reject(new Error('Presentation unavailable')));
  expect(screen.getByRole('alert')).toHaveTextContent('Presentation unavailable');
  fireEvent.click(screen.getByRole('button'));
  await screen.findByRole('button', { name: 'Download slides' });
  expect(screen.queryByRole('alert')).toBeNull();
  expect(download).toHaveBeenCalledTimes(2);
});

it('shows a single action for the finished job even if the reply already contains its link', async () => {
  getJob.mockResolvedValueOnce({ title: 'Team notes', status: 'generating', progress: 65 })
    .mockResolvedValueOnce({ title: 'Team notes', status: 'completed', download_url: path });
  const client = showJob(path);
  expect(await screen.findByText(/Generating slides.*65%/)).toBeVisible();
  expect(getJob).toHaveBeenCalledWith(id);
  expect(screen.queryByRole('button')).toBeNull();
  expect(download).not.toHaveBeenCalled();
  await act(async () => { await client.invalidateQueries('chatPresentation'); });
  fireEvent.click(await screen.findByRole('button', { name: 'Download PowerPoint' }));
  await screen.findByRole('button', { name: 'Download PowerPoint' });
  expect(download).toHaveBeenCalledWith(id);
  expect(screen.getAllByRole('button')).toHaveLength(1);
});

it.each(['pending', 'failed', 'cancelled'])('never offers a %s job as a file', async status => {
  getJob.mockResolvedValue({ title: 'Team notes', status });
  showJob();
  expect(await screen.findByText('Team notes')).toBeVisible();
  expect(screen.queryByRole('button')).toBeNull();
  expect(download).not.toHaveBeenCalled();
});
