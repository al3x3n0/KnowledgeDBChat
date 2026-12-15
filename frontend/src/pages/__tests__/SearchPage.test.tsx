import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from 'react-query';
import { MemoryRouter } from 'react-router-dom';
import { apiClient } from '../../services/api';
import SearchPage from '../SearchPage';

jest.mock('../../services/api', () => ({
  apiClient: { searchDocuments: jest.fn() },
}));

it('waits for the user to finish composing text before submitting a search', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, cacheTime: 0 } } });
  (apiClient.searchDocuments as jest.Mock).mockResolvedValue({ total: 0, results: [], took_ms: 1 });
  render(
    <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <QueryClientProvider client={client}>
        <SearchPage />
      </QueryClientProvider>
    </MemoryRouter>
  );
  const field = screen.getByRole('textbox', { name: 'Search documents' });
  expect(screen.getByRole('button', { name: 'Search' })).toBeDisabled();
  fireEvent.change(field, { target: { value: '资料' } });
  fireEvent.keyDown(field, { key: 'Enter', isComposing: true });
  expect(field).toHaveValue('资料');
  expect(apiClient.searchDocuments).not.toHaveBeenCalled();

  fireEvent.change(field, { target: { value: '资料库' } });
  fireEvent.keyDown(field, { key: 'Enter' });
  expect(await screen.findByText('No results found')).toBeVisible();
  expect(apiClient.searchDocuments).toHaveBeenCalledTimes(1);
  expect(apiClient.searchDocuments).toHaveBeenCalledWith(expect.objectContaining({ q: '资料库' }));
});
