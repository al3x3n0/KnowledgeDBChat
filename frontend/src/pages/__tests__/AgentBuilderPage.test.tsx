import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from 'react-query';
import AgentBuilderPage from '../AgentBuilderPage';
import { apiClient } from '../../services/api';

jest.mock('../../services/api', () => ({
  apiClient: {
    listAgentDefinitions: jest.fn(),
    listAgentCapabilities: jest.fn(),
    listAgentTools: jest.fn(),
    getAgentDefinition: jest.fn(),
    updateAgentDefinition: jest.fn(),
    getLLMRoutingExperimentRecommendation: jest.fn(),
    post: jest.fn(),
  },
}));

it('accepts incremental JSON for a routing variant and preserves the other defaults on save', async () => {
  const agent = {
    id: 'one', name: 'test', display_name: 'Notes helper', priority: 50, capabilities: [],
    is_active: true, is_system: false, routing_defaults: { llm_tier: 'fast', llm_timeout_seconds: 60 },
  };
  (apiClient.listAgentDefinitions as jest.Mock).mockResolvedValue({ agents: [agent] });
  (apiClient.getAgentDefinition as jest.Mock).mockResolvedValue(agent);
  (apiClient.listAgentCapabilities as jest.Mock).mockResolvedValue({ capabilities: [] });
  (apiClient.listAgentTools as jest.Mock).mockResolvedValue({ tools: [] });
  (apiClient.post as jest.Mock).mockResolvedValue({ data: {} });
  (apiClient.getLLMRoutingExperimentRecommendation as jest.Mock).mockResolvedValue({});
  (apiClient.updateAgentDefinition as jest.Mock).mockResolvedValue(agent);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, cacheTime: 0 } } });
  render(<QueryClientProvider client={client}><AgentBuilderPage /></QueryClientProvider>);

  fireEvent.click(await screen.findByText('Notes helper'));
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  fireEvent.click(screen.getByText('Experiments'));
  fireEvent.click(screen.getByRole('button', { name: 'Start A/B' }));
  const routing = screen.getByRole('textbox', { name: 'Routing JSON for variant A' });
  const save = screen.getByRole('button', { name: 'Save Changes' });
  fireEvent.change(routing, { target: { value: '{"tier": ' } });
  expect(routing).toHaveValue('{"tier": ');
  fireEvent.click(save);
  expect(apiClient.updateAgentDefinition).not.toHaveBeenCalled();

  fireEvent.change(routing, { target: { value: '{"tier": "balanced"}' } });
  fireEvent.click(save);
  await waitFor(() => expect(apiClient.updateAgentDefinition).toHaveBeenCalledWith('one', expect.objectContaining({
    routing_defaults: expect.objectContaining({
      tier: 'fast',
      timeout_seconds: 60,
      experiment: expect.objectContaining({
        variants: expect.arrayContaining([expect.objectContaining({ id: 'A', routing: { tier: 'balanced' } })]),
      }),
    }),
  })));
});
