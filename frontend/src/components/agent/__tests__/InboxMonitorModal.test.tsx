import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import InboxMonitorModal from '../InboxMonitorModal';

it('explains when topics can leave the deployment and keeps customer details separate', () => {
  const mutate = jest.fn();
  render(<InboxMonitorModal onClose={jest.fn()} createInboxMonitorMutation={{ mutate }} />);
  const arxiv = screen.getByRole('checkbox', { name: 'Search arXiv' });
  const queries = screen.getByRole('textbox', { name: /monitor queries/i });
  expect(queries).toHaveAccessibleDescription(/public topics for arXiv/i);
  expect(queries).toHaveAccessibleDescription(/private model can rewrite sensitive topics/i);
  expect(queries).toHaveAccessibleDescription(/only verified public queries are sent/i);

  fireEvent.click(arxiv);
  expect(queries).toHaveAccessibleDescription(/local searches/i);
  fireEvent.click(arxiv);
  fireEvent.change(screen.getByPlaceholderText('Acme Corp'), { target: { value: 'Marigold' } });
  fireEvent.change(screen.getByPlaceholderText(/What we care about/), {
    target: { value: 'Quarterly forecast' },
  });
  fireEvent.change(queries, { target: { value: 'Graph learning\nSolar power' } });
  fireEvent.click(screen.getByRole('button', { name: 'Create Monitor' }));

  expect(mutate).toHaveBeenCalledWith(expect.objectContaining({
    config: expect.objectContaining({
      customer: 'Marigold',
      customer_context: 'Quarterly forecast',
      monitor_queries: ['Graph learning', 'Solar power'],
    }),
  }));
});
