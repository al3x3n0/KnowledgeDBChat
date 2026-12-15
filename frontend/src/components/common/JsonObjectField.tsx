import React, { useId, useState } from 'react';

type Draft = { text: string; invalid: boolean };

export function parseJsonObject(text: string): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(text.trim() || '{}');
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

// Keep the raw text in the owning form so changing nodes or variants does
// not discard an unfinished edit. Only complete objects reach the model.
export function useJsonDrafts() {
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const invalidKeys = Object.keys(drafts).filter(key => drafts[key].invalid);
  return { drafts, setDrafts, invalidKeys };
}

export type JsonDrafts = ReturnType<typeof useJsonDrafts>;

interface JsonObjectFieldProps {
  id?: string;
  editor: JsonDrafts;
  field: string;
  label: string;
  value?: Record<string, unknown>;
  onChange: (object: Record<string, unknown>) => void;
  placeholder?: string;
  rows?: number;
}

export default function JsonObjectField({
  id, editor, field, label, value, onChange, placeholder, rows = 4,
}: JsonObjectFieldProps) {
  const errorId = useId();
  const draft = editor.drafts[field];
  const edit = (text: string) => {
    const parsed = parseJsonObject(text);
    editor.setDrafts(previous => ({ ...previous, [field]: { text, invalid: !parsed } }));
    if (parsed) onChange(parsed);
  };

  return (
    <>
      <textarea
        id={id}
        aria-label={label}
        aria-invalid={draft?.invalid || undefined}
        aria-describedby={draft?.invalid ? errorId : undefined}
        spellCheck={false}
        rows={rows}
        className="w-full rounded-md border px-3 py-2 font-mono text-sm"
        placeholder={placeholder}
        value={draft?.text ?? JSON.stringify(value ?? {}, null, 2)}
        onChange={event => edit(event.target.value)}
        onBlur={() => {
          if (!draft || draft.invalid) return;
          editor.setDrafts(previous => {
            const next = { ...previous };
            delete next[field];
            return next;
          });
        }}
      />
      {draft?.invalid && (
        <p id={errorId} className="mt-1 text-xs text-red-700">Enter a valid JSON object before saving.</p>
      )}
    </>
  );
}
