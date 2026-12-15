/**
 * Create a job from a saved template.
 *
 * At module scope for the same reason as its siblings: declared inside the
 * page's render body it was a new component type on every render, so React
 * remounted it and the form state below reset — including on the page's
 * ten-second poll.
 */

import React, { useState } from 'react';
import toast from 'react-hot-toast';
import { useNavigate } from 'react-router-dom';

import type { AgentJobTemplate } from '../../types';
import Button from '../common/Button';
import { parseJsonObject } from '../common/JsonObjectField';
import FallbackTiersInput from './FallbackTiersInput';

interface CreateFromTemplateModalProps {
  template: AgentJobTemplate;
  onClose: () => void;
  createFromTemplateMutation: any;
  /** The github/gitlab document sources a coding template can be pointed at. */
  codeSources: any[];
}

export const CreateFromTemplateModal: React.FC<CreateFromTemplateModalProps> = ({
  template,
  onClose,
  createFromTemplateMutation,
  codeSources,
}) => {
  const navigate = useNavigate();

  const [name, setName] = useState(`${template.display_name} - ${new Date().toLocaleDateString()}`);
  const [goal, setGoal] = useState(template.default_goal || '');
  const [configText, setConfigText] = useState(
    template.default_config ? JSON.stringify(template.default_config, null, 2) : ''
  );
  const templateRunner = String((template.default_config as any)?.deterministic_runner || '').toLowerCase();
  const isClaudeBackendTemplate = template.name === 'claude_code_backend';
  const isCodePatchTemplate =
    template.name === 'code_patch_proposer' ||
    isClaudeBackendTemplate ||
    (String(template.category || '').toLowerCase() === 'code' && templateRunner === 'code_patch_proposer');
  const config = React.useMemo(() => parseJsonObject(configText), [configText]);

  const updateConfig = (patch: Record<string, unknown>) => {
    if (config) setConfigText(JSON.stringify({ ...config, ...patch }, null, 2));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name) {
      toast.error('Name is required');
      return;
    }
    if (!config) return;
    createFromTemplateMutation.mutate({
      template_id: template.id,
      name,
      goal: goal !== template.default_goal ? goal : undefined,
      config: configText.trim() ? config : undefined,
    });
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-lg shadow-xl w-full max-w-2xl max-h-[90vh] overflow-y-auto">
        <div className="p-6">
          <h2 className="text-lg font-semibold mb-1">Create from Template</h2>
          <p className="text-sm text-gray-500 mb-4">{template.display_name}</p>
          <form onSubmit={handleSubmit} className="space-y-4">
            {codeSources.length === 0 && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3">
                <div className="text-sm font-medium text-amber-800">No Git code sources found</div>
                <p className="mt-1 text-xs text-amber-700">
                  Ingest a GitHub/GitLab repository first, then return to Quick Start.
                </p>
                <div className="mt-2">
                  <Button
                    type="button"
                    size="sm"
                    variant="secondary"
                    onClick={() => navigate('/documents')}
                  >
                    Open Documents
                  </Button>
                </div>
              </div>
            )}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Job Name</label>
              <input
                type="text"
                className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Goal</label>
              <textarea
                className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                rows={4}
                value={goal}
                onChange={(e) => setGoal(e.target.value)}
              />
            </div>

            {isCodePatchTemplate && (
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Target code source</label>
                <select
                  className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                  disabled={!config}
                  value={String(config?.source_id || '')}
                  onChange={(e) => {
                    const next: Record<string, unknown> = { source_id: e.target.value };
                    if (isClaudeBackendTemplate && config) {
                      if (!config.search_query) next.search_query = 'backend';
                      if (!Array.isArray(config.file_paths)) next.file_paths = [];
                      if (!Array.isArray(config.commands)) next.commands = [];
                      if (config.auto_commands_from_project_profile === undefined) {
                        next.auto_commands_from_project_profile = true;
                      }
                      if (config.auto_commands_profile_max_files === undefined) {
                        next.auto_commands_profile_max_files = 300;
                      }
                    }
                    updateConfig(next);
                  }}
                >
                  <option value="">Select a git source…</option>
                  {codeSources.map((s: any) => (
                    <option key={String(s.id)} value={String(s.id)}>
                      {String(s.name || s.id)}
                    </option>
                  ))}
                </select>
                <div className="mt-1 text-xs text-gray-500">
                  This should be a GitHub/GitLab document source (code ingested into the KB).
                </div>
              </div>
            )}

            <div className="bg-gray-50 rounded-lg p-3">
              <p className="text-xs text-gray-500 mb-2">Template Configuration</p>
              <div className="flex gap-4 text-sm text-gray-600">
                <span>Max {template.default_max_iterations} iterations</span>
                <span>{template.default_max_runtime_minutes} min runtime</span>
              </div>
            </div>

            <fieldset className="bg-gray-50 rounded-lg p-3" disabled={!config}>
              <div className="text-sm font-medium text-gray-700 mb-2">LLM Routing (applies to config JSON)</div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-gray-600 mb-1">Tier</label>
                  <select
                    className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                    value={String(config?.llm_tier || '')}
                    onChange={e => updateConfig({ llm_tier: e.target.value || undefined })}
                  >
                    <option value="">(default)</option>
                    <option value="fast">fast</option>
                    <option value="balanced">balanced</option>
                    <option value="deep">deep</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-gray-600 mb-1">Fallback tiers (comma)</label>
                  <FallbackTiersInput
                    tiers={Array.isArray(config?.llm_fallback_tiers) ? config.llm_fallback_tiers : []}
                    onChange={tiers => updateConfig({ llm_fallback_tiers: tiers.length ? tiers : undefined })}
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-gray-600 mb-1">Timeout (sec)</label>
                  <input
                    type="number"
                    className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                    value={String(config?.llm_timeout_seconds ?? '')}
                    onChange={e => updateConfig({ llm_timeout_seconds: e.target.value ? e.target.valueAsNumber : undefined })}
                    min={2}
                    max={600}
                    placeholder="120"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-gray-600 mb-1">Max tokens cap</label>
                  <input
                    type="number"
                    className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm"
                    value={String(config?.llm_max_tokens_cap ?? '')}
                    onChange={e => updateConfig({ llm_max_tokens_cap: e.target.value ? e.target.valueAsNumber : undefined })}
                    min={64}
                    max={20000}
                    placeholder="2000"
                  />
                </div>
              </div>
            </fieldset>

            <div>
              <label htmlFor="template-config" className="block text-sm font-medium text-gray-700 mb-1">Config (JSON)</label>
              <textarea
                id="template-config"
                aria-invalid={!config}
                aria-describedby={config ? undefined : 'template-config-error'}
                className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm font-mono"
                rows={6}
                value={configText}
                onChange={(e) => setConfigText(e.target.value)}
                placeholder='{"key":"value"}'
              />
              {!config && (
                <p id="template-config-error" className="mt-1 text-xs text-red-700">
                  Finish the JSON object to edit routing or create the job.
                </p>
              )}
              {template.name === 'code_patch_proposer' && (
                <div className="mt-1 text-xs text-gray-500">
                  Required: <span className="font-mono">source_id</span> (UUID of a git document source).
                </div>
              )}
            </div>

            <div className="flex justify-end gap-3 pt-4 border-t">
              <Button type="button" variant="secondary" onClick={() => onClose()}>
                Cancel
              </Button>
              <Button type="submit" disabled={!config || createFromTemplateMutation.isLoading}>
                {createFromTemplateMutation.isLoading ? 'Creating...' : 'Create Job'}
              </Button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
};

export default CreateFromTemplateModal;
