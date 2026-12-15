/**
 * Tests for ChatPage component
 */

import React from 'react';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from 'react-query';
import ChatPage from '../ChatPage';
import { AuthProvider } from '../../contexts/AuthContext';
import { apiClient } from '../../services/api';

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
    getChatSessions: jest.fn().mockResolvedValue([]),
    createWebSocket: jest.fn(),
    getChatSession: jest.fn().mockResolvedValue(null),
    downloadPresentation: jest.fn().mockResolvedValue(undefined),
    downloadDocument: jest.fn(),
    createChatSession: jest.fn().mockResolvedValue({ id: '1', title: 'New Session' }),
    updateChatSession: jest.fn().mockResolvedValue({ id: '1', title: 'New Session' }),
    deleteChatSession: jest.fn().mockResolvedValue({}),
    sendMessage: jest.fn().mockResolvedValue({ id: '1', content: 'Response', role: 'assistant' }),
  },
}));

const renderWithProviders = (component: React.ReactElement) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, cacheTime: 0 },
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

describe('ChatPage', () => {
  beforeEach(() => {
    window.history.replaceState({}, '', '/chat');
    (apiClient.getChatSessions as jest.Mock).mockResolvedValue([]);
    (apiClient.getChatSession as jest.Mock).mockResolvedValue(null);
    (apiClient.createChatSession as jest.Mock).mockResolvedValue({ id: '1', title: 'New Session' });
    (apiClient.updateChatSession as jest.Mock).mockResolvedValue({ id: '1', title: 'New Session' });
    (apiClient.deleteChatSession as jest.Mock).mockResolvedValue({});
    (apiClient.sendMessage as jest.Mock).mockResolvedValue({ id: '1', content: 'Response', role: 'assistant' });
  });

  it.each(['url', 'download_url'])('uses the presentation job ID for a generated source in %s', async field => {
    const jobId = '11d5b273-0606-44ec-ba9a-580c7b7e8444';
    const scrollIntoView = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = jest.fn();
    try {
      (apiClient.createWebSocket as jest.Mock).mockReturnValue({ close: jest.fn(), send: jest.fn() });
      (apiClient.getChatSession as jest.Mock).mockResolvedValue({
        id: '1', title: 'Session', messages: [{
          id: '2', role: 'assistant', content: 'Your slides', created_at: new Date().toISOString(),
          source_documents: [
            { id: 'source', title: 'Slides', [field]: `/api/v1/presentations/${jobId}/download` },
            { id: 'notes', title: 'Notes', url: 'https://example.org/notes' },
          ],
        }],
      });
      window.history.replaceState({}, '', '/chat/1');
      renderWithProviders(<Routes><Route path="/chat/:sessionId" element={<ChatPage />} /></Routes>);
      fireEvent.click(await screen.findByRole('button', { name: 'Download PowerPoint' }));
      await waitFor(() => expect(apiClient.downloadPresentation).toHaveBeenCalledWith(jobId));
      expect(apiClient.downloadDocument).not.toHaveBeenCalled();
      expect(screen.getAllByTitle('Open source')).toHaveLength(1);
      expect(screen.getAllByTitle('Download document')).toHaveLength(1);
    } finally {
      Element.prototype.scrollIntoView = scrollIntoView;
    }
  });

  it('keeps the conversation list closed on mobile without overwriting the desktop preference', async () => {
    const width = window.innerWidth;
    const key = 'chat_sessions_collapsed';
    try {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: 390 });
      localStorage.setItem(key, '0');
      renderWithProviders(<ChatPage />);
      fireEvent.click(await screen.findByRole('button', { name: 'Show conversations' }));
      fireEvent.click(screen.getByRole('button', { name: 'Hide conversations' }));
      expect(screen.getByRole('button', { name: 'Show conversations' })).toBeVisible();
      expect(localStorage.getItem(key)).toBe('0');
    } finally {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: width });
      localStorage.removeItem(key);
    }
  });

  it('renders chat interface', async () => {
    renderWithProviders(<ChatPage />);

    const newChatButton = await screen.findByRole('button', { name: /^new chat$/i });
    fireEvent.click(newChatButton);

    await waitFor(() => {
      expect(apiClient.createChatSession).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(window.location.pathname).toBe('/chat/1');
    });
  });

  it('displays session list', async () => {
    renderWithProviders(<ChatPage />);
    
    // Should show session list or empty state
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /start new chat/i })).toBeInTheDocument();
    });
  });
});
