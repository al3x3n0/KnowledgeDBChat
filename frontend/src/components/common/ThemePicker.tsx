import React, { useId } from 'react';
import { Monitor, Moon, Sun } from 'lucide-react';
import { useTheme } from '../../contexts/ThemeContext';

const options = [
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
  { value: 'system', label: 'System', icon: Monitor },
] as const;

export default function ThemePicker({ compact = false }: { compact?: boolean }) {
  const { preference, setPreference } = useTheme();
  const name = useId();

  return (
    <fieldset className="min-w-0">
      <legend className={compact ? 'sr-only' : 'mb-3 text-sm font-medium text-gray-800'}>
        Color theme
      </legend>
      <div className={compact
        ? 'inline-flex items-center rounded-lg border border-gray-200 bg-gray-50 p-0.5'
        : 'grid gap-3 sm:grid-cols-3'}
      >
        {options.map(({ value, label, icon: Icon }) => (
          <label
            key={value}
            title={value === 'system' ? 'Use device theme' : `${label} theme`}
            className={compact ? 'cursor-pointer' :
              `flex cursor-pointer items-center gap-3 rounded-lg border p-4 text-sm font-medium ${
                preference === value
                  ? 'border-primary-500 bg-primary-50 text-primary-700'
                  : 'border-gray-300 text-gray-700 hover:bg-gray-50'
              }`}
          >
            <input
              type="radio"
              name={name}
              value={value}
              checked={preference === value}
              onChange={() => setPreference(value)}
              className={compact ? 'peer sr-only' : 'order-last ml-auto'}
            />
            <span className={compact
              ? 'flex h-8 w-8 items-center justify-center rounded-md text-gray-500 hover:text-gray-900 peer-checked:bg-primary-100 peer-checked:text-primary-700 peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-primary-600'
              : 'flex items-center gap-2'}
            >
              <Icon aria-hidden="true" className={compact ? 'h-4 w-4' : 'h-5 w-5'} />
              <span className={compact ? 'sr-only' : undefined}>{label}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
