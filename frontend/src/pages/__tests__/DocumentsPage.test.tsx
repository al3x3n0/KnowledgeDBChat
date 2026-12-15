/**
 * Tests for DocumentsPage component
 */

import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from 'react-query';
import DocumentsPage from '../DocumentsPage';
import { AuthProvider } from '../../contexts/AuthContext';
import { apiClient } from '../../services/api';
import type { Document, DocumentSource } from '../../types';

// Mock the auth context
jest.mock('../../contexts/AuthContext', () => ({
  ...jest.requireActual('../../contexts/AuthContext'),
  useAuth: () => ({
    user: { id: '1', username: 'testuser', role: 'user' },
    loading: false,
  }),
}));

// Mock the API client
jest.mock('../../services/api', () => ({
  apiClient: {
    getDocuments: jest.fn().mockResolvedValue([]),
    // The folder tree loads alongside the list. Unmocked it rejects, which
    // react-query swallows into a console error rather than a failure — the
    // test would pass while the page logged noise on every run.
    getDocumentFolderTree: jest.fn().mockResolvedValue({ system: [], folders: [] }),
    createDocumentFolder: jest.fn(),
    updateDocumentFolder: jest.fn(),
    deleteDocumentFolder: jest.fn(),
    addDocumentsToFolder: jest.fn(),
    getDocumentSources: jest.fn().mockResolvedValue([]),
    getActiveGitSources: jest.fn().mockResolvedValue([]),
    getGitComparisonJobs: jest.fn().mockResolvedValue([]),
    listPersonas: jest.fn().mockResolvedValue({ items: [], total: 0 }),
    deleteDocument: jest.fn().mockResolvedValue({}),
    deleteRepoDocuments: jest.fn().mockResolvedValue({ deleted: 1 }),
    reprocessDocument: jest.fn().mockResolvedValue({}),
  },
}));

const uploads: DocumentSource = {
  id: 'uploads', name: 'Uploads', source_type: 'file', config: {},
  is_active: true, created_at: '', updated_at: '',
};

const libraryDocument = (id: string, canDelete?: boolean, source = uploads): Document => ({
  id, title: id, source, source_identifier: id, content_hash: id,
  is_processed: true, created_at: '2026-01-01', updated_at: '2026-01-01',
  can_delete: canDelete,
});

const renderWithProviders = (component: React.ReactElement) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          {component}
        </AuthProvider>
      </QueryClientProvider>
    </BrowserRouter>
  );
};

describe('DocumentsPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (apiClient.getDocuments as jest.Mock).mockResolvedValue([]);
    (apiClient.getDocumentSources as jest.Mock).mockResolvedValue([]);
    (apiClient.getActiveGitSources as jest.Mock).mockResolvedValue([]);
    (apiClient.getGitComparisonJobs as jest.Mock).mockResolvedValue([]);
    (apiClient.listPersonas as jest.Mock).mockResolvedValue({ items: [], total: 0 });
  });

  it('renders documents page', async () => {
    renderWithProviders(<DocumentsPage />);
    
    expect(await screen.findByRole('button', { name: /documents/i })).toBeInTheDocument();
  });

  it('displays document list', async () => {
    renderWithProviders(<DocumentsPage />);
    
    // Should show document list or empty state
    expect(await screen.findByRole('button', { name: /upload/i })).toBeInTheDocument();
  });

  it('keeps shared documents readable and offers Delete only for an authorized document', async () => {
    jest.mocked(apiClient.getDocuments).mockResolvedValue([
      { ...libraryDocument('Shared plan', false), author: 'testuser' },
      libraryDocument('Old import'),
      {
        ...libraryDocument('my-id', true), title: 'Meeting notes',
        extra_metadata: { original_filename: 'My plan.pdf' },
      },
    ]);
    renderWithProviders(<DocumentsPage />);

    await screen.findByText('Shared plan');
    expect(screen.getByText('Old import')).toBeInTheDocument();
    const deleteButton = screen.getByRole('button', { name: 'Delete' });
    expect(deleteButton).toHaveAccessibleDescription('My plan');
    fireEvent.click(deleteButton);
    const dialog = await screen.findByRole('dialog');
    expect(dialog).toHaveTextContent('My plan.pdf');
    expect(dialog).toHaveTextContent('shared library');
    expect(apiClient.deleteDocument).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(apiClient.deleteDocument).toHaveBeenCalledWith('my-id'));
    expect(apiClient.deleteDocument).toHaveBeenCalledTimes(1);
  });

  it('refreshes a stale delete permission after ownership changes', async () => {
    const document = libraryDocument('Transferred', true);
    jest.mocked(apiClient.getDocuments).mockResolvedValue([document]);
    renderWithProviders(<DocumentsPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Delete' }));
    const dialog = await screen.findByRole('dialog');

    jest.mocked(apiClient.getDocuments).mockResolvedValue([{ ...document, can_delete: false }]);
    const denied = { response: { status: 403, data: { detail: 'Permission denied' } } };
    jest.mocked(apiClient.deleteDocument).mockRejectedValueOnce(denied);
    const errorLog = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Delete' }));
      await waitFor(() => {
        expect(screen.getByText('Transferred')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Delete' })).not.toBeInTheDocument();
      });
      expect(apiClient.deleteDocument).toHaveBeenCalledTimes(1);
    } finally {
      errorLog.mockRestore();
    }
  });

  it('requires both repository and document permissions to delete a group of files', async () => {
    const repo: DocumentSource = {
      ...uploads, id: 'mine', name: 'Owned repository', source_type: 'github',
      can_delete_documents: true,
    };
    const shared = {
      ...repo, id: 'shared', name: 'Shared repository', can_delete_documents: false,
      config: { requested_by: 'testuser' },
    };
    const mixed = { ...repo, id: 'mixed', name: 'Mixed repository' };
    jest.mocked(apiClient.getDocuments).mockResolvedValue([
      libraryDocument('First', true, repo),
      libraryDocument('Second', true, shared),
      libraryDocument('Third', true, mixed),
      libraryDocument('Fourth', false, mixed),
    ]);
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
    try {
      renderWithProviders(<DocumentsPage />);
      await screen.findByText('Shared repository');
      expect(screen.getByText('Mixed repository')).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Delete files' }));
      expect(confirm).toHaveBeenCalledWith(expect.stringContaining('Owned repository'));
      await waitFor(() => expect(apiClient.deleteRepoDocuments).toHaveBeenCalledWith('mine'));
      expect(apiClient.deleteRepoDocuments).toHaveBeenCalledTimes(1);
    } finally {
      confirm.mockRestore();
    }
  });

  it('links only the active source selected in the source filter to the MCP builder', async () => {
    jest.mocked(apiClient.getDocumentSources).mockResolvedValue([
      { id: 'source-1', name: 'Lab corpus', is_active: true, source_type: 'file', config: {}, created_at: '', updated_at: '' },
      { id: 'source-2', name: 'Archived corpus', is_active: false, source_type: 'file', config: {}, created_at: '', updated_at: '' },
    ]);
    renderWithProviders(<DocumentsPage />);
    await screen.findByRole('option', { name: 'Archived corpus' });
    const sourceFilter = screen.getByRole('combobox', { name: 'Document source' });
    expect(screen.queryByRole('link', { name: 'Create MCP from source' })).toBeNull();
    await act(async () => {
      fireEvent.change(sourceFilter, { target: { value: 'source-2' } });
    });
    expect(screen.queryByRole('link', { name: 'Create MCP from source' })).toBeNull();
    await act(async () => {
      fireEvent.change(sourceFilter, { target: { value: 'source-1' } });
    });
    expect(screen.getByRole('link', { name: 'Create MCP from source' })).toHaveAttribute(
      'href', '/mcp-config?source=source-1'
    );
  });
});
