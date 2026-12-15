import React, { useState } from 'react';

interface Props {
  tiers: string[];
  onChange: (tiers: string[]) => void;
}

export default function FallbackTiersInput({ tiers, onChange }: Props) {
  // The parsed array cannot represent a trailing comma or space.
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <input
      type="text"
      aria-label="Fallback tiers (comma)"
      className="w-full rounded-lg border px-3 py-2 text-sm"
      value={draft ?? tiers.join(', ')}
      onChange={event => {
        const text = event.target.value;
        setDraft(text);
        onChange(text.split(',').map(tier => tier.trim()).filter(Boolean));
      }}
      onBlur={() => setDraft(null)}
      placeholder="balanced, fast"
    />
  );
}
