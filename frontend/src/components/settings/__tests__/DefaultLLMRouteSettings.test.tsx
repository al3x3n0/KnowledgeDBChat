import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from 'react-query';
import DefaultLLMRouteSettings from '../DefaultLLMRouteSettings';
import { apiClient } from '../../../services/api';

jest.mock('../../../services/api', () => ({
  apiClient: { getDefaultLLMRoute: jest.fn(), setDefaultLLMRoute: jest.fn() },
}));

it('loads, updates, and clears the deployment fallback', async () => {
  const get = apiClient.getDefaultLLMRoute as jest.Mock;
  const save = apiClient.setDefaultLLMRoute as jest.Mock;
  let route: { provider: string; model: string } | null = { provider: 'openai', model: 'old-model' };
  get.mockImplementation(async () => ({
    default_route: route,
    configured_default_route: { provider: 'qwen', model: 'file-model' },
    default_route_providers: [{ id: 'openai', label: 'OpenAI' }],
  }));
  save.mockImplementation(async (next) => {
    route = next;
  });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <DefaultLLMRouteSettings />
    </QueryClientProvider>,
  );
  const model = await screen.findByDisplayValue('old-model');
  fireEvent.change(model, { target: { value: 'new-model' } });
  const saveButton = screen.getByRole('button', { name: 'Save fallback' });
  fireEvent.click(saveButton);
  await waitFor(() => expect(save).toHaveBeenCalledWith({ provider: 'openai', model: 'new-model' }));
  await waitFor(() => expect(saveButton).toBeDisabled());
  fireEvent.change(screen.getByLabelText('Provider'), { target: { value: '' } });
  expect(model).toBeDisabled();
  fireEvent.click(saveButton);
  await waitFor(() => expect(save).toHaveBeenCalledWith(null));
  await waitFor(() => expect(saveButton).toBeDisabled());
  expect(screen.getByLabelText('Provider')).toHaveValue('');
  expect(screen.getByRole('option', { name: 'Use settings file (qwen · file-model)' })).toBeInTheDocument();
});
