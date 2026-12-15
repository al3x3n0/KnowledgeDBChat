import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import CreateJobModal from '../CreateJobModal';
import CreateFromTemplateModal from '../CreateFromTemplateModal';

it('preserves separators and empty number fields while editing job options', () => {
  const mutate = jest.fn();
  render(<CreateJobModal onClose={jest.fn()} createMutation={{ mutate }} />);
  fireEvent.change(screen.getByPlaceholderText('My Research Job'), { target: { value: 'Job' } });
  fireEvent.change(screen.getByPlaceholderText('Research the latest developments in transformer architectures...'), { target: { value: 'Find notes' } });
  const iterations = screen.getByRole('spinbutton', { name: 'Max Iterations' });
  fireEvent.change(iterations, { target: { value: '' } });
  expect(iterations).toHaveValue(null);
  fireEvent.change(iterations, { target: { value: '12' } });
  const tiers = screen.getByRole('textbox', { name: /fallback tiers/i });
  for (const value of ['balanced,', 'balanced, ', 'balanced, fast']) {
    fireEvent.change(tiers, { target: { value } });
    expect(tiers).toHaveValue(value);
  }
  fireEvent.blur(tiers);
  fireEvent.click(screen.getByRole('button', { name: 'Create Job' }));
  expect(mutate).toHaveBeenCalledWith(expect.objectContaining({
    max_iterations: 12,
    config: { llm_fallback_tiers: ['balanced', 'fast'] },
  }));
});

it('protects an unfinished template config and merges routing edits without losing other values', () => {
  const mutate = jest.fn();
  render(
    <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CreateFromTemplateModal
        template={{
          id: 'one', name: 'test', display_name: 'Test', job_type: 'research',
          default_max_iterations: 10, default_max_tool_calls: 10, default_max_llm_calls: 5,
          default_max_runtime_minutes: 10, is_active: true, is_system: false,
          created_at: '2026-01-01', updated_at: '2026-01-01',
        }}
        createFromTemplateMutation={{ mutate }}
        codeSources={[]}
        onClose={jest.fn()}
      />
    </MemoryRouter>
  );
  const config = screen.getByLabelText('Config (JSON)');
  const tiers = screen.getByRole('textbox', { name: /fallback tiers/i });
  const create = screen.getByRole('button', { name: 'Create Job' });
  fireEvent.change(config, { target: { value: '{"size": ' } });
  expect(tiers).toBeDisabled();
  expect(create).toBeDisabled();
  expect(config).toHaveValue('{"size": ');
  fireEvent.change(config, { target: { value: '{"size": 7}' } });
  fireEvent.change(tiers, { target: { value: 'deep, ' } });
  expect(tiers).toHaveValue('deep, ');
  fireEvent.change(tiers, { target: { value: 'deep, fast' } });
  fireEvent.click(create);
  expect(mutate).toHaveBeenCalledWith(expect.objectContaining({
    config: { size: 7, llm_fallback_tiers: ['deep', 'fast'] },
  }));
});
