import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import WorkflowEditor from '../WorkflowEditor';
import { useWorkflowStore } from '../useWorkflowStore';

jest.mock('react-hot-toast', () => ({ error: jest.fn() }));

it('keeps partial mappings and editing keys local to the field until a mapping is valid', () => {
  const onSave = jest.fn().mockResolvedValue(undefined);
  useWorkflowStore.setState({
    nodes: [{
      id: 'read', type: 'toolNode', position: { x: 0, y: 0 },
      data: { label: 'Read', nodeType: 'tool', config: {} },
    }],
    edges: [],
    selectedNodeId: 'read',
    loadToolSchemas: jest.fn(),
  });
  render(<WorkflowEditor onSave={onSave} />);
  expect(screen.getByLabelText('Label')).toHaveValue('Read');
  expect(screen.getByLabelText('Output Key')).toBeEnabled();
  const mapping = () => screen.getByRole('textbox', { name: 'Input Mapping' });
  fireEvent.change(mapping(), { target: { value: '{"query": ' } });
  fireEvent.keyDown(mapping(), { key: 'Backspace' });
  fireEvent.keyDown(mapping(), { key: 'Delete' });
  expect(useWorkflowStore.getState().nodes).toHaveLength(1);
  expect(mapping()).toHaveValue('{"query": ');
  expect(mapping()).toHaveAttribute('aria-invalid', 'true');
  fireEvent.keyDown(mapping(), { key: 's', ctrlKey: true });
  expect(onSave).not.toHaveBeenCalled();

  act(() => useWorkflowStore.getState().selectNode(null));
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(onSave).not.toHaveBeenCalled();
  expect(mapping()).toHaveValue('{"query": ');
  const complete = '{"query":  "notes"}';
  fireEvent.change(mapping(), { target: { value: complete } });
  expect(mapping()).toHaveValue(complete);
  expect(mapping()).not.toHaveAttribute('aria-invalid');
  expect(useWorkflowStore.getState().nodes[0].data.config.inputMapping).toEqual({ query: 'notes' });
  fireEvent.keyDown(mapping(), { key: 's', metaKey: true });
  expect(onSave).toHaveBeenCalledTimes(1);
});
