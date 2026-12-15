import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import NumberInput from '../NumberInput';

it('lets a user clear and retype a bounded number without sending an empty or invalid value', () => {
  const change = jest.fn();
  function Form() {
    const [value, setValue] = React.useState(30);
    return (
      <NumberInput
        aria-label="Timeout"
        min={10}
        max={120}
        value={value}
        onChange={event => {
          change(event.target.valueAsNumber);
          setValue(Math.max(10, Math.min(120, event.target.valueAsNumber)));
        }}
      />
    );
  }
  render(<Form />);
  const field = screen.getByRole('spinbutton', { name: 'Timeout' });
  fireEvent.change(field, { target: { value: '' } });
  expect(field).toHaveValue(null);
  expect(change).not.toHaveBeenCalled();
  fireEvent.change(field, { target: { value: '4' } });
  expect(field).toHaveValue(4);
  fireEvent.change(field, { target: { value: '45' } });
  fireEvent.blur(field);
  expect(field).toHaveValue(45);
  fireEvent.change(field, { target: { value: '' } });
  fireEvent.blur(field);
  expect(field).toHaveValue(45);
  expect(change.mock.calls).toEqual([[4], [45]]);
});
