/**
 * Workflow Editor Page.
 *
 * Full-page visual workflow editor with React Flow.
 */

import React, { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  Settings,
  Loader2,
  Sparkles,
  X,
  AlertTriangle,
  AlertCircle,
  CheckCircle,
} from 'lucide-react';
import toast from 'react-hot-toast';

import api from '../services/api';
import ThemePicker from '../components/common/ThemePicker';
import WorkflowEditor from '../components/workflows/WorkflowEditor';
import WorkflowRunButton from '../components/workflows/WorkflowRunButton';
import { useWorkflowStore } from '../components/workflows/useWorkflowStore';

interface ValidationIssue {
  severity: 'error' | 'warning' | 'info';
  node_id?: string;
  field?: string;
  message: string;
}

const WorkflowEditorPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [isLoading, setIsLoading] = useState(true);
  const [showSettings, setShowSettings] = useState(false);
  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);
  const [showValidation, setShowValidation] = useState(false);
  const [showSynthesis, setShowSynthesis] = useState(false);
  const [synthesisDescription, setSynthesisDescription] = useState('');
  const [synthesisName, setSynthesisName] = useState('');
  const [synthesizeCustomTools, setSynthesizeCustomTools] = useState(false);
  const [preferredSynthesisToolType, setPreferredSynthesisToolType] = useState<'webhook' | 'transform' | 'python' | 'llm_prompt' | 'docker_container'>('docker_container');
  const [exposeWorkflowAsTool, setExposeWorkflowAsTool] = useState(false);
  const [workflowToolName, setWorkflowToolName] = useState('');
  const [isSynthesizing, setIsSynthesizing] = useState(false);

  // Store state and actions
  const metadata = useWorkflowStore((state) => state.metadata);
  const isDirty = useWorkflowStore((state) => state.isDirty);
  const setMetadata = useWorkflowStore((state) => state.setMetadata);
  const loadWorkflow = useWorkflowStore((state) => state.loadWorkflow);
  const applyWorkflowDraft = useWorkflowStore((state) => state.applyWorkflowDraft);
  const resetWorkflow = useWorkflowStore((state) => state.resetWorkflow);
  const getWorkflowData = useWorkflowStore((state) => state.getWorkflowData);
  const setIsSaving = useWorkflowStore((state) => state.setIsSaving);
  const setIsDirty = useWorkflowStore((state) => state.setIsDirty);

  // Load workflow on mount
  useEffect(() => {
    const loadData = async () => {
      if (!id) {
        resetWorkflow();
        // Load a draft workflow passed from the agent (or other UI) via localStorage.
        // This enables: chat prompt → proposed workflow → user approves → saved in editor.
        try {
          const rawDraft = localStorage.getItem('workflow_draft_pending');
          if (rawDraft) {
            const draft = JSON.parse(rawDraft);
            applyWorkflowDraft(draft);
            localStorage.removeItem('workflow_draft_pending');
            toast.success('Loaded workflow draft');
          }
        } catch {
          // Ignore invalid drafts
          localStorage.removeItem('workflow_draft_pending');
        }
        setIsLoading(false);
        return;
      }

      try {
        const response = await api.get(`/workflows/${id}`);
        loadWorkflow(response.data);
      } catch (error: any) {
        toast.error('Failed to load workflow');
        navigate('/workflows');
      } finally {
        setIsLoading(false);
      }
    };

    loadData();

    // Cleanup on unmount
    return () => {
      resetWorkflow();
    };
  }, [applyWorkflowDraft, id, loadWorkflow, navigate, resetWorkflow]);

  // Warn before leaving with unsaved changes
  useEffect(() => {
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      if (isDirty) {
        e.preventDefault();
        e.returnValue = '';
      }
    };

    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, [isDirty]);

  // Save workflow
  const handleSave = async () => {
    setIsSaving(true);
    setValidationIssues([]);

    try {
      const { nodes, edges } = getWorkflowData();

      const payload = {
        name: metadata.name,
        description: metadata.description,
        is_active: metadata.isActive,
        trigger_config: metadata.triggerConfig,
        nodes,
        edges,
      };

      let workflowId = metadata.id;

      // Save first to get an ID for validation
      if (workflowId) {
        await api.put(`/workflows/${workflowId}`, payload);
      } else {
        const response = await api.post('/workflows', payload);
        workflowId = response.data.id;
        setMetadata({ id: workflowId });
        navigate(`/workflows/${workflowId}/edit`, { replace: true });
      }

      // Validate the workflow after saving
      try {
        const validation = await api.validateWorkflow(workflowId!);
        setValidationIssues(validation.issues);

        if (!validation.valid) {
          setShowValidation(true);
          toast.error('Workflow saved but has validation errors');
        } else if (validation.issues.length > 0) {
          setShowValidation(true);
          toast('Workflow saved with warnings', { icon: '⚠️' });
        } else {
          toast.success('Workflow saved');
        }
      } catch (validationError) {
        // Validation failed but save succeeded
        toast.success('Workflow saved');
        console.warn('Validation check failed:', validationError);
      }

      setIsDirty(false);
    } catch (error: any) {
      toast.error(error.response?.data?.detail || 'Failed to save workflow');
      throw error;
    } finally {
      setIsSaving(false);
    }
  };

  // Go back with confirmation
  const handleBack = () => {
    if (isDirty) {
      if (window.confirm('You have unsaved changes. Are you sure you want to leave?')) {
        navigate('/workflows');
      }
    } else {
      navigate('/workflows');
    }
  };

  const openSynthesisModal = () => {
    setSynthesisName(metadata.name || '');
    setSynthesisDescription(metadata.description || '');
    setShowSynthesis(true);
  };

  const handleSynthesize = async () => {
    const description = synthesisDescription.trim();
    if (!description) {
      toast.error('Provide a description to generate a workflow');
      return;
    }

    if (isDirty && !window.confirm('Replace the current workflow with a new draft?')) {
      return;
    }

    setIsSynthesizing(true);
    try {
      const response = await api.synthesizeWorkflow({
        description,
        name: synthesisName.trim() || undefined,
        is_active: metadata.isActive,
        trigger_config: metadata.triggerConfig,
        synthesize_custom_tools: synthesizeCustomTools,
        preferred_tool_type: synthesizeCustomTools ? preferredSynthesisToolType : undefined,
        expose_workflow_as_tool: exposeWorkflowAsTool,
        workflow_tool_name: exposeWorkflowAsTool ? workflowToolName.trim() || undefined : undefined,
      });
      applyWorkflowDraft(response.workflow as any);
      setShowSynthesis(false);
      toast.success('Workflow draft generated');
      if (response.warnings?.length) {
        toast(`${response.warnings.length} warning${response.warnings.length === 1 ? '' : 's'} generated`, {
          icon: '⚠️',
        });
      }
      if (response.custom_tools?.length) {
        toast.success(`Synthesized ${response.custom_tools.length} custom tool draft(s)`);
      }
      if (response.workflow_tool) {
        toast.success('Prepared workflow_runner tool draft');
      }
    } catch (error: any) {
      toast.error(error.response?.data?.detail || 'Failed to generate workflow');
    } finally {
      setIsSynthesizing(false);
    }
  };

  if (isLoading) {
    return (
      <div className="h-screen flex items-center justify-center bg-gray-100">
        <Loader2 className="w-8 h-8 animate-spin text-primary-600" />
      </div>
    );
  }

  return (
    <div className="flex h-screen min-h-[26rem] flex-col bg-gray-100 supports-[height:100dvh]:h-[100dvh]">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b bg-surface px-3 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <button
            aria-label="Back to workflows"
            onClick={handleBack}
            className="p-2 text-gray-600 hover:bg-gray-100 rounded"
          >
            <ArrowLeft className="w-5 h-5" />
          </button>

          <div className="flex min-w-0 flex-wrap items-center gap-x-2">
            <input
              type="text"
              aria-label="Workflow name"
              value={metadata.name}
              onChange={(e) => setMetadata({ name: e.target.value })}
              className="rounded-md border-transparent bg-transparent px-2 py-1 text-lg font-medium hover:border-field-border focus:bg-field focus:ring-1"
              placeholder="Workflow name"
            />
            {isDirty && (
              <span className="text-xs text-amber-600 ml-2">Unsaved changes</span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <ThemePicker compact />
          <button
            onClick={openSynthesisModal}
            title="Generate workflow"
            className="flex items-center space-x-1 px-3 py-1.5 text-gray-600 hover:bg-gray-100 rounded"
          >
            <Sparkles className="w-4 h-4" />
            <span className="sr-only sm:not-sr-only">Generate</span>
          </button>

          <button
            onClick={() => setShowSettings(true)}
            title="Workflow settings"
            className="flex items-center space-x-1 px-3 py-1.5 text-gray-600 hover:bg-gray-100 rounded"
          >
            <Settings className="w-4 h-4" />
            <span className="sr-only sm:not-sr-only">Settings</span>
          </button>

          {/* Validation status button */}
          {validationIssues.length > 0 && (
            <button
              onClick={() => setShowValidation(!showValidation)}
              className={`flex items-center space-x-1 px-3 py-1.5 rounded ${
                validationIssues.some(i => i.severity === 'error')
                  ? 'bg-red-100 text-red-700 hover:bg-red-200'
                  : 'bg-amber-100 text-amber-700 hover:bg-amber-200'
              }`}
            >
              {validationIssues.some(i => i.severity === 'error') ? (
                <AlertCircle className="w-4 h-4" />
              ) : (
                <AlertTriangle className="w-4 h-4" />
              )}
              <span>{validationIssues.length} issue{validationIssues.length !== 1 ? 's' : ''}</span>
            </button>
          )}

          {metadata.id && metadata.isActive && (
            <WorkflowRunButton
              key={metadata.id}
              workflowId={metadata.id}
              inEditor
              hasUnsavedChanges={isDirty}
            />
          )}
        </div>
      </header>

      {/* Editor */}
      <div className="flex-1 overflow-hidden">
        <WorkflowEditor onSave={handleSave} />
      </div>

      {/* Validation Panel */}
      {showValidation && validationIssues.length > 0 && (
        <div className="absolute bottom-4 right-4 w-96 bg-white rounded-lg shadow-xl border z-40 max-h-80 overflow-hidden flex flex-col">
          <div className="flex items-center justify-between px-4 py-2 border-b bg-gray-50">
            <div className="flex items-center space-x-2">
              {validationIssues.some(i => i.severity === 'error') ? (
                <AlertCircle className="w-4 h-4 text-red-500" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-500" />
              )}
              <h3 className="font-medium text-sm">Validation Issues</h3>
            </div>
            <button
              aria-label="Close validation issues"
              onClick={() => setShowValidation(false)}
              className="p-1 text-gray-400 hover:text-gray-600"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-2 space-y-2">
            {validationIssues.map((issue, index) => (
              <div
                key={index}
                className={`p-2 rounded text-sm flex items-start space-x-2 ${
                  issue.severity === 'error'
                    ? 'bg-red-50 text-red-700'
                    : issue.severity === 'warning'
                    ? 'bg-amber-50 text-amber-700'
                    : 'bg-blue-50 text-blue-700'
                }`}
              >
                {issue.severity === 'error' ? (
                  <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                ) : issue.severity === 'warning' ? (
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                ) : (
                  <CheckCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                )}
                <div>
                  <p>{issue.message}</p>
                  {issue.node_id && (
                    <p className="text-xs opacity-75 mt-0.5">
                      Node: <code className="bg-gray-100/50 px-1 rounded">{issue.node_id}</code>
                    </p>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Settings Modal */}
      {showSettings && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
          <div className="max-h-[90vh] w-full max-w-md overflow-y-auto rounded-lg bg-surface shadow-xl supports-[height:100dvh]:max-h-[90dvh]">
            <div className="flex items-center justify-between px-4 py-3 border-b">
              <h3 className="font-medium">Workflow Settings</h3>
              <button
                aria-label="Close workflow settings"
                onClick={() => setShowSettings(false)}
                className="p-1 text-gray-500 hover:text-gray-700"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-4 space-y-4">
              {/* Name */}
              <div>
                <label htmlFor="workflow-name" className="block text-sm font-medium text-gray-700 mb-1">
                  Name
                </label>
                <input
                  id="workflow-name"
                  type="text"
                  value={metadata.name}
                  onChange={(e) => setMetadata({ name: e.target.value })}
                  className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                />
              </div>

              {/* Description */}
              <div>
                <label htmlFor="workflow-description" className="block text-sm font-medium text-gray-700 mb-1">
                  Description
                </label>
                <textarea
                  id="workflow-description"
                  value={metadata.description}
                  onChange={(e) => setMetadata({ description: e.target.value })}
                  rows={3}
                  className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                  placeholder="What does this workflow do?"
                />
              </div>

              {/* Active toggle */}
              <div className="flex items-center justify-between">
                <div>
                  <label htmlFor="workflow-active" className="block text-sm font-medium text-gray-700">
                    Active
                  </label>
                  <p className="text-xs text-gray-500">
                    Enable workflow for execution
                  </p>
                </div>
                <button
                  id="workflow-active"
                  role="switch"
                  aria-checked={metadata.isActive}
                  onClick={() => setMetadata({ isActive: !metadata.isActive })}
                  className={`relative w-12 h-6 rounded-full transition-colors ${
                    metadata.isActive ? 'bg-primary-600' : 'bg-gray-300'
                  }`}
                >
                  <span
                    className={`absolute top-1 w-4 h-4 bg-[#fff] rounded-full transition-transform ${
                      metadata.isActive ? 'left-7' : 'left-1'
                    }`}
                  />
                </button>
              </div>

              {/* Trigger type */}
              <div>
                <label htmlFor="workflow-trigger" className="block text-sm font-medium text-gray-700 mb-1">
                  Trigger
                </label>
                <select
                  id="workflow-trigger"
                  value={metadata.triggerConfig.type}
                  onChange={(e) =>
                    setMetadata({
                      triggerConfig: { ...metadata.triggerConfig, type: e.target.value as any },
                    })
                  }
                  className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                >
                  <option value="manual">Manual</option>
                  <option value="schedule">Scheduled</option>
                  <option value="event">Event</option>
                  <option value="webhook">Webhook</option>
                </select>
              </div>

              {/* Schedule input */}
              {metadata.triggerConfig.type === 'schedule' && (
                <div>
                  <label htmlFor="workflow-cron-schedule" className="block text-sm font-medium text-gray-700 mb-1">
                    Cron Schedule
                  </label>
                  <input
                    id="workflow-cron-schedule"
                    type="text"
                    value={metadata.triggerConfig.schedule || ''}
                    onChange={(e) =>
                      setMetadata({
                        triggerConfig: { ...metadata.triggerConfig, schedule: e.target.value },
                      })
                    }
                    placeholder="0 9 * * *"
                    className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500 font-mono"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    e.g., "0 9 * * *" = every day at 9 AM
                  </p>
                </div>
              )}

              {/* Event input */}
              {metadata.triggerConfig.type === 'event' && (
                <div>
                  <label htmlFor="workflow-event-name" className="block text-sm font-medium text-gray-700 mb-1">
                    Event Name
                  </label>
                  <select
                    id="workflow-event-name"
                    value={metadata.triggerConfig.event || ''}
                    onChange={(e) =>
                      setMetadata({
                        triggerConfig: { ...metadata.triggerConfig, event: e.target.value },
                      })
                    }
                    className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                  >
                    <option value="">Select event...</option>
                    <option value="document.uploaded">Document Uploaded</option>
                    <option value="document.processed">Document Processed</option>
                    <option value="document.deleted">Document Deleted</option>
                  </select>
                </div>
              )}
            </div>

            <div className="flex justify-end space-x-2 px-4 py-3 border-t bg-gray-50 rounded-b-lg">
              <button
                onClick={() => setShowSettings(false)}
                className="px-4 py-2 text-gray-700 hover:bg-gray-200 rounded"
              >
                Cancel
              </button>
              <button
                onClick={() => setShowSettings(false)}
                className="px-4 py-2 bg-primary-600 text-white rounded hover:bg-primary-700"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Workflow Synthesis Modal */}
      {showSynthesis && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
          <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-lg bg-surface shadow-xl supports-[height:100dvh]:max-h-[90dvh]">
            <div className="flex items-center justify-between px-4 py-3 border-b">
              <h3 className="font-medium">Generate Workflow</h3>
              <button
                aria-label="Close workflow generator"
                onClick={() => setShowSynthesis(false)}
                className="p-1 text-gray-500 hover:text-gray-700"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-4 space-y-4">
              <div>
                <label htmlFor="generate-workflow-name" className="block text-sm font-medium text-gray-700 mb-1">
                  Name (optional)
                </label>
                <input
                  id="generate-workflow-name"
                  type="text"
                  value={synthesisName}
                  onChange={(e) => setSynthesisName(e.target.value)}
                  className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                  placeholder="Let the AI choose a name"
                />
              </div>

              <div>
                <label htmlFor="generate-workflow-description" className="block text-sm font-medium text-gray-700 mb-1">
                  Description
                </label>
                <textarea
                  id="generate-workflow-description"
                  value={synthesisDescription}
                  onChange={(e) => setSynthesisDescription(e.target.value)}
                  rows={5}
                  className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-primary-500"
                  placeholder="Describe the workflow you want to build..."
                />
                <p className="text-xs text-gray-500 mt-1">
                  This replaces the current workflow draft in the editor.
                </p>
              </div>

              <div className="border rounded-lg p-3 space-y-3 bg-gray-50">
                <label className="flex items-center gap-2 text-sm text-gray-700">
                  <input
                    type="checkbox"
                    checked={synthesizeCustomTools}
                    onChange={(e) => setSynthesizeCustomTools(e.target.checked)}
                  />
                  Synthesize custom tools with the workflow
                </label>
                {synthesizeCustomTools && (
                  <div>
                    <label htmlFor="workflow-preferred-custom-tool-type" className="block text-xs font-medium text-gray-700 mb-1">
                      Preferred custom tool type
                    </label>
                    <select
                      id="workflow-preferred-custom-tool-type"
                      value={preferredSynthesisToolType}
                      onChange={(e) => setPreferredSynthesisToolType(e.target.value as any)}
                      className="w-full px-3 py-2 border rounded-lg text-sm"
                    >
                      <option value="docker_container">docker_container (recommended)</option>
                      <option value="python">python</option>
                      <option value="llm_prompt">llm_prompt</option>
                      <option value="webhook">webhook</option>
                      <option value="transform">transform</option>
                    </select>
                  </div>
                )}

                <label className="flex items-center gap-2 text-sm text-gray-700">
                  <input
                    type="checkbox"
                    checked={exposeWorkflowAsTool}
                    onChange={(e) => setExposeWorkflowAsTool(e.target.checked)}
                  />
                  Include workflow_runner tool draft
                </label>
                {exposeWorkflowAsTool && (
                  <input
                    type="text"
                    aria-label="Workflow tool name"
                    value={workflowToolName}
                    onChange={(e) => setWorkflowToolName(e.target.value)}
                    className="w-full px-3 py-2 border rounded-lg text-sm"
                    placeholder="Workflow tool name (optional)"
                  />
                )}
              </div>
            </div>

            <div className="flex justify-end space-x-2 px-4 py-3 border-t bg-gray-50 rounded-b-lg">
              <button
                onClick={() => setShowSynthesis(false)}
                className="px-4 py-2 text-gray-700 hover:bg-gray-200 rounded"
                disabled={isSynthesizing}
              >
                Cancel
              </button>
              <button
                onClick={handleSynthesize}
                className="px-4 py-2 bg-primary-600 text-white rounded hover:bg-primary-700 disabled:opacity-60"
                disabled={isSynthesizing}
              >
                {isSynthesizing ? (
                  <span className="flex items-center space-x-2">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Generating</span>
                  </span>
                ) : (
                  'Generate'
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default WorkflowEditorPage;
