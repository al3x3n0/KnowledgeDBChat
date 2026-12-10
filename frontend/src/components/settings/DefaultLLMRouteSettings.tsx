import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from 'react-query';
import toast from 'react-hot-toast';
import { apiClient } from '../../services/api';
import Button from '../common/Button';

export default function DefaultLLMRouteSettings() {
  const [draft, setDraft] = useState<{ provider: string; model: string }>();
  const queryClient = useQueryClient();
  const defaults = useQuery('deploymentDefaultLLMRoute', () => apiClient.getDefaultLLMRoute());
  const provider = draft?.provider ?? defaults.data?.default_route?.provider ?? '';
  const model = draft?.model ?? defaults.data?.default_route?.model ?? '';
  const configured = defaults.data?.configured_default_route;
  const fileRoute = configured && [configured.provider, configured.model].filter(Boolean).join(' · ');
  const save = useMutation(
    () => apiClient.setDefaultLLMRoute(provider ? { provider, model: model.trim() || null } : null),
    {
      onSuccess: async () => {
        await defaults.refetch();
        setDraft(undefined);
        void queryClient.invalidateQueries('llmProviderCatalog');
        void queryClient.invalidateQueries('myLLMModels');
        toast.success('LLM fallback saved');
      },
      onError: () => {
        toast.error('Could not save the LLM fallback');
      },
    },
  );

  return (
    <fieldset className="space-y-3" disabled={defaults.isLoading || defaults.isError || save.isLoading}>
      <legend className="text-md font-medium text-gray-900">Default LLM fallback</legend>
      {defaults.isLoading && <p className="text-sm text-gray-600">Loading…</p>}
      {defaults.isError && <p role="alert" className="text-sm text-red-700">Could not load the LLM fallback.</p>}
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-sm">
          Provider
          <select
            className="rounded border px-2 py-1"
            value={provider}
            onChange={(event) => setDraft({ provider: event.target.value, model: '' })}
          >
            <option value="">
              {fileRoute ? `Use settings file (${fileRoute})` : 'Use deployment configuration'}
            </option>
            {defaults.data?.default_route_providers.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-sm">
          Model
          <input
            className="rounded border px-2 py-1"
            value={model}
            disabled={!provider}
            placeholder="Provider default"
            onChange={(event) => setDraft({ provider, model: event.target.value })}
          />
        </label>
        <Button onClick={() => save.mutate()} disabled={!draft} loading={save.isLoading}>
          Save fallback
        </Button>
      </div>
    </fieldset>
  );
}
