import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import ToolsPage from '../ToolsPage';
import api from '../../services/api';

jest.mock('../../components/tools/PluginsPanel', () => ({ PluginsPanel: () => null }));
jest.mock('../../components/tools/SandboxSkillsPanel', () => ({ SandboxSkillsPanel: () => null }));
jest.mock('../../components/tools/CompOpsConnectionsPanel', () => ({ CompOpsConnectionsPanel: () => null }));
jest.mock('../../components/tools/MLflowConnectionsPanel', () => ({ MLflowConnectionsPanel: () => null }));
jest.mock('../../contexts/AuthContext', () => ({ useAuth: () => ({ user: { role: 'user' } }) }));
jest.mock('../../services/api', () => ({ get: jest.fn(), post: jest.fn() }));

it('keeps incomplete webhook headers editable and only saves a JSON object', async () => {
  (api.get as jest.Mock).mockResolvedValue({ data: { tools: [] } });
  (api.post as jest.Mock).mockResolvedValue({ data: {} });
  render(
    <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <ToolsPage />
    </MemoryRouter>
  );
  expect(screen.getByRole('combobox', { name: 'Filter by tool type' })).toBeEnabled();
  fireEvent.click(await screen.findByRole('button', { name: 'New Tool' }));
  fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'Notes' } });
  expect(screen.getByLabelText('Type')).toHaveValue('webhook');
  expect(screen.getByLabelText('Method')).toHaveValue('POST');
  const field = screen.getByRole('textbox', { name: 'Headers (JSON)' });
  const save = screen.getByRole('button', { name: 'Create' });
  const timeout = screen.getByRole('spinbutton', { name: 'Timeout (seconds)' });
  fireEvent.change(timeout, { target: { value: '' } });
  expect(timeout).toHaveValue(null);
  fireEvent.change(timeout, { target: { value: '45' } });
  for (const value of ['null', '[]', '{"Accept": ']) {
    fireEvent.change(field, { target: { value } });
    fireEvent.blur(field);
    expect(field).toHaveValue(value);
    expect(field).toHaveAttribute('aria-invalid', 'true');
    expect(save).toBeDisabled();
  }
  fireEvent.change(field, { target: { value: '{"Accept": "text/plain"}' } });
  expect(save).toBeEnabled();
  fireEvent.click(save);
  await waitFor(() => expect(api.post).toHaveBeenCalledWith('/user-tools', expect.objectContaining({
    config: expect.objectContaining({ headers: { Accept: 'text/plain' }, timeout_seconds: 45 }),
  })));
});
