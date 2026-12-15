import React, { useState } from 'react';

type NumberInputProps = Omit<React.InputHTMLAttributes<HTMLInputElement>, 'type' | 'defaultValue' | 'value' | 'onChange'> & {
  value: number | string;
  onChange: React.ChangeEventHandler<HTMLInputElement>;
};

/**
 * For settings that always have a number. Keep the user's exact draft while
 * editing so deleting a digit doesn't insert a default or move the caret.
 * On blur the form's last numeric value (including its bounds) is shown.
 */
export default function NumberInput({ value, onChange, onBlur, ...props }: NumberInputProps) {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <input
      {...props}
      type="number"
      value={draft ?? value}
      onChange={event => {
        setDraft(event.currentTarget.value);
        if (Number.isFinite(event.currentTarget.valueAsNumber)) onChange(event);
      }}
      onBlur={event => {
        setDraft(null);
        onBlur?.(event);
      }}
    />
  );
}
