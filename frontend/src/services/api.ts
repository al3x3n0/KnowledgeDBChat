/**
 * API client for Knowledge Database backend
 */

import type { components } from '../api/schema';
import axios, { AxiosInstance, AxiosError } from 'axios';
import toast from 'react-hot-toast';
import {
  ReviewInbox,
  User,
  ChatSession,
  ChatMessage,
  Document,
  DocumentSource,
  ActiveGitSource,
  GitBranch,
  GitCompareJob,
  SystemHealth,
  SystemStats,
  AdminIngestionStatus,
  UnsafeExecStatusResponse,
  Memory,
  MemoryStats,
  MemorySummary,
  Persona,
  TemplateJob,
  TemplateJobListResponse,
  PresentationJob,
  PresentationTemplate,
  ThemeConfig,
  PresentationStyle,
  AgentDefinition,
  AgentDefinitionCreate,
  AgentDefinitionUpdate,
  AgentDefinitionSummary,
  CapabilityInfo,
  KGRelationshipDetail,
  KGRelationshipCreate,
  KGRelationshipUpdate,
  SearchParams,
  SearchResponse,
  NotificationListResponse,
  NotificationPreferences,
  NotificationPreferencesUpdate,
  SynthesisJob,
  ResearchNote,
  ResearchNoteListResponse,
  ExperimentPlan,
  ExperimentPlanListResponse,
  ExperimentPlanGenerateRequest,
  ExperimentPlanUpdateRequest,
  ExperimentRun,
  ExperimentRunListResponse,
  ExperimentRunCreateRequest,
  ExperimentRunActionRequest,
  ExperimentRunActionResponse,
  ExperimentRunUpdateRequest,
  ExperimentRunStartRequest,
  ExperimentRunStartResponse,
  BenchmarkSuite,
  BenchmarkSuiteListResponse,
  ArxivSearchResponse,
  ResearchPaper,
  ResearchPaperListResponse,
  PaperExtractionJob,
  ToolAudit,
  LLMUsageSummaryResponse,
  LLMRoutingSummaryResponse,
  LLMRoutingExperimentRecommendationResponse,
  LLMRoutingExperimentListResponse,
  LLMUsageEvent,
  APIKey,
  APIKeyCreate,
  APIKeyCreateResponse,
  APIKeyUpdate,
  APIKeyListResponse,
  APIKeyUsageStats,
  RepoReportJob,
  RepoReportJobCreate,
  RepoReportJobListResponse,
  AvailableSectionsResponse,
  MCPToolInfo,
  MCPKeyConfigResponse,
  MCPKeyConfigUpdate,
  MCPToolConfigResponse,
  MCPToolConfigUpdate,
  MCPSourceAccessResponse,
  MCPSourceAccessUpdate,
  AgentJob,
  AgentJobDetail,
  AutonomousRndJobOutcomeResponse,
  AutonomousRndVerificationAuditEnvelope,
  AutonomousRndVerificationLaunchRequest,
  AutonomousRndVerificationLaunchResponse,
  ExternalAgentConnection,
  ExternalAgentConnectionList,
  ExternalAgentInvokeResult,
  CompOpsEvidenceSubscription,
  CompOpsEvidenceSubscriptionList,
  CompOpsEvidenceSyncResult,
  CompOpsWebhookSetup,
  SecretSummary,
  AgentJobCreate,
  AgentJobFromTemplate,
  AgentJobUpdate,
  AgentJobListResponse,
  AgentJobTemplateListResponse,
  AgentJobQuickStartBugTriageSwarmRequest,
  AgentJobQuickStartBuildBreakSwarmRequest,
  AgentJobQuickStartClaudeBackendRequest,
  AgentJobQuickStartDomainResearchRequest,
  AgentJobPromoteDomainResearchRequest,
  AgentJobPromoteDomainResearchResponse,
  AgentJobQuickStartFrontendRegressionSwarmRequest,
  AgentJobQuickStartRepoBugTriageRequest,
  AgentJobQuickStartRoleWorkflowRequest,
  AgentJobRelaunchLineage,
  AgentJobStats,
  AgentJobSwarmAnalytics,
  AgentJobSwarmOutcomeAnalytics,
  AgentJobCheckpoint,
  AgentDecisionTraceActionRequest,
  AgentDecisionTraceActionResponse,
  AgentDecisionTraceAnalyticsResponse,
  AgentDecisionTraceResponse,
  AgentDecisionTraceView,
  AgentDecisionTraceViewCreateRequest,
  AgentDecisionTraceViewListResponse,
  AgentDecisionTraceViewUpdateRequest,
  AgentCheckpointQueueResponse,
  AgentCheckpointQueueBulkActionRequest,
  AgentCheckpointQueueBulkActionResponse,
  AgentCheckpointQueueBulkFollowUpActionRequest,
  AgentCheckpointQueueBulkFollowUpActionResponse,
  AgentCheckpointQueueFollowUpActionRequest,
  AgentCheckpointQueueFollowUpActionResponse,
  // Chain types
  AgentJobChainDefinition,
  AgentJobChainDefinitionCreate,
  AgentJobChainDefinitionUpdate,
  AgentJobChainDefinitionListResponse,
  AgentJobFromChainCreate,
  AgentJobChainStatus,
  AgentJobFeedback,
  AgentJobFeedbackCreate,
  AgentJobFeedbackListResponse,
  AgentJobMemory,
  CodingBacklogItem,
  CodingBacklogActionRequest,
  CodingBacklogItemCreate,
  CodingBacklogItemUpdate,
  CodingBacklogItemListResponse,
  CodingSwarmProfile,
  CodingSwarmProfileCreate,
  CodingSwarmProfileListResponse,
  CodingSwarmProfileUpdate,
  DomainResearchProfile,
  DomainResearchProfileActionRequest,
  DomainResearchProfileCreate,
  DomainResearchProfileListResponse,
  DomainResearchProfileUpdate,
  ResearchOpportunityActionRequest,
  ResearchPortfolio,
  ResearchPortfolioActionRequest,
  ResearchPortfolioCreate,
  ResearchPortfolioListResponse,
  ResearchPortfolioUpdate,
  ScientificSandboxProfile,
  ScientificSandboxProfileCreate,
  ScientificSandboxProfileListResponse,
  ScientificSandboxProfileUpdate,
  AgentJobMemoryListResponse,
  AgentJobMemoryDeleteResponse,
  AgentJobMemoryStatsResponse,
  AgentJobMemorySearchResponse,
  AgentJobMemoryExtractResponse,
  AgentTaskMemoryGraph,
  AgentControlRunDetail,
  AgentControlRunListResponse,
  AgentControlRunBulkReviewActionRequest,
  AgentControlRunBulkReviewActionResponse,
  AgentControlRunReviewActionRequest,
  AgentControlRunReviewActionResponse,
  AgentControlRunView,
  AgentControlRunViewCreateRequest,
  AgentControlRunReviewListResponse,
  AgentControlRunViewListResponse,
  AgentControlRunViewUpdateRequest,
  // Research Inbox
  ResearchInboxItem,
  ResearchInboxBulkFollowUpRelaunchRequest,
  ResearchInboxBulkFollowUpRelaunchResponse,
  ResearchInboxListResponse,
  ResearchInboxItemUpdateRequest,
  ResearchInboxRejectionReason,
  ResearchInboxStats,
  ResearchMonitorAnalyticsResponse,
  ResearchMonitorCustomerBudgetUpdateRequest,
  ResearchMonitorCustomerBudgetUpdateResponse,
  ResearchMonitorCustomerRebalanceApplyRequest,
  ResearchMonitorCustomerRebalanceApplyResponse,
  ResearchMonitorCustomerRebalanceEvaluationDetail,
  ResearchMonitorCustomerRebalancePreview,
  ResearchMonitorCustomerRebalancePreviewRequest,
  ResearchMonitorBudgetUpdateRequest,
  ResearchMonitorBudgetUpdateResponse,
  ResearchMonitorPolicyRollbackRequest,
  ResearchMonitorPolicyEvaluationDetail,
  ResearchMonitorPolicySimulationRequest,
  ResearchMonitorPolicySimulationResponse,
  ResearchMonitorPolicyUpdateRequest,
  ResearchMonitorPolicyUpdateResponse,
  ResearchMonitorProfile,
  CodePatchProposal,
  PatchPR,
  PatchPRListResponse,
  PatchPRCreateRequest,
  PatchPRFromChainRequest,
  PatchPRUpdateRequest,
  PatchPRApproveRequest,
  PatchPRMergeRequest,
  PatchPRMergeResponse,
  ArtifactDraft,
  ArtifactDraftListResponse,
  RetrievalTrace,
  InstantArxivIngestResponse,
  // Training types
  TrainingDataset,
  TrainingDatasetCreate,
  TrainingDatasetListResponse,
  DatasetType,
  DatasetSampleCreate,
  DatasetSamplesResponse,
  AddSamplesResponse,
  DatasetValidationResult,
  DatasetStats,
  GenerateDatasetRequest,
  TrainingJob,
  TrainingJobCreate,
  TrainingJobListResponse,
  TrainingJobDetail,
  TrainingCheckpoint,
  TrainingStatsResponse,
  BaseModelInfo,
  ModelAdapter,
  ModelAdapterListResponse,
  ModelAdapterStats,
  DeploymentStatusResponse,
  TestAdapterResponse,
  TrainingEvalTemplatesResponse,
  TrainingEvalRunResponse,
  LatexStatusResponse,
  LatexCompileRequest,
  LatexCompileResponse,
  LatexCopilotRequest,
  LatexCopilotResponse,
  LatexCopilotFixRequest,
  LatexCopilotFixResponse,
  LatexMathCopilotRequest,
  LatexMathCopilotResponse,
  LatexCitationsRequest,
  LatexCitationsResponse,
  LatexApplyUnifiedDiffRequest,
  LatexApplyUnifiedDiffResponse,
  LatexProjectListResponse,
  LatexProjectResponse,
  LatexProjectCreateRequest,
  LatexProjectUpdateRequest,
  LatexProjectCompileRequest,
  LatexProjectCompileResponse,
  LatexProjectPublishRequest,
  LatexProjectPublishResponse,
  LatexProjectFileListResponse,
  LatexProjectFileUploadResponse,
  LatexCompileJobCreateRequest,
  LatexCompileJobResponse,
  DocumentFolder,
  AgentJobEvidence,
  AgentJobWorkspace,
  AgentJobWorkspaceFile,
  PipelineBinding,
  PipelineCheck,
  PipelineDraft,
  PipelineLaunch,
  PipelineRun,
  PipelineBindingPreview,
  PipelineStageInsertion,
  PipelineStageRestart,
  PipelineVocabulary,
  ContractSuggestions,
  ChainImportSurvey,
  SavedPipeline,
  DocumentFolderItemsResult,
  DocumentFolderRef,
  DocumentFolderTree,
  Plugin,
  PluginListResponse,
  SandboxSkill,
  SandboxSkillDraftStatus,
  SandboxSkillDryRunResponse,
  SandboxSkillImage,
  SandboxSkillImageListResponse,
  SandboxSkillListResponse,
  SandboxSkillManifest,
  ContributedToolsResponse,
  PluginUiResponse,
  ResearchCampaign,
  ResearchCampaignAction,
} from '../types';

// CRA substitutes the *bare identifier* `process.env.REACT_APP_X` at build
// time. Reading it through `globalThis.process` defeats that substitution:
// webpack 5 ships no process shim, so the lookup was undefined in every
// browser and every build silently fell back to the defaults below --
// REACT_APP_API_URL, REACT_APP_VIDEO_STREAM_URL and the build args that set
// them in frontend/Dockerfile did nothing at all. Symptom: an app served from
// any origin still called http://localhost:28000, cross-origin, instead of the
// same-origin path its reverse proxy provides.
//
// Each name has to be written out; `process.env[name]` is a dynamic lookup and
// is not substituted either.
const runtimeEnv: Record<string, string | undefined> = {
  REACT_APP_API_URL: process.env.REACT_APP_API_URL,
  REACT_APP_WS_URL: process.env.REACT_APP_WS_URL,
  REACT_APP_VIDEO_STREAM_URL: process.env.REACT_APP_VIDEO_STREAM_URL,
};

const API_BASE_URL = runtimeEnv.REACT_APP_API_URL || 'http://localhost:28000';

// API error response structure from backend
interface ApiErrorResponse {
  detail?: string;
  message?: string;
}

// Helper to extract error message from axios error
function getErrorMessage(error: AxiosError<ApiErrorResponse>): string {
  return error.response?.data?.detail || error.response?.data?.message || error.message || 'An error occurred';
}

// LLM provider selection: the backend's own schemas, not restatements.
export type LLMSettings = components['schemas']['LLMSettingsResponse'];
export type LLMProviderCatalog = components['schemas']['LLMProviderCatalogResponse'];
export type ProviderTemplate = components['schemas']['ProviderTemplateOut'];
export type SavedLLMProvider = components['schemas']['CustomProviderOut'];
// `clear_api_key` has a server-side default, so it is optional to send.
export type SavedLLMProviderInput = Omit<components['schemas']['CustomProviderIn'], 'clear_api_key'> & {
  clear_api_key?: boolean;
};

export interface GitRepoRequestPayload {
  provider: 'github' | 'gitlab';
  name?: string;
  token?: string;
  repositories: string[];
  include_files?: boolean;
  include_issues?: boolean;
  include_pull_requests?: boolean;
  include_wiki?: boolean;
  incremental_files?: boolean;
  use_gitignore?: boolean;
  max_pages?: number;
  gitlab_url?: string;
  auto_sync?: boolean;
}

export interface ArxivRequestPayload {
  name?: string;
  search_queries?: string[];
  paper_ids?: string[];
  categories?: string[];
  max_results?: number;
  start?: number;
  sort_by?: 'relevance' | 'lastUpdatedDate' | 'submittedDate';
  sort_order?: 'ascending' | 'descending';
  auto_sync?: boolean;
}

// API-specific types
export interface LoginResponse {
  access_token: string;
  token_type: string;
  user: User;
}

class ApiClient {
  private client: AxiosInstance;
  private token: string | null = null;

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      timeout: 30000,
      headers: {
        'Content-Type': 'application/json',
      },
    });

    // Request interceptor to add auth token
    this.client.interceptors.request.use(
      (config) => {
        if (this.token) {
          config.headers.Authorization = `Bearer ${this.token}`;
        }
        return config;
      },
      (error) => Promise.reject(error)
    );

    // Response interceptor for error handling
    this.client.interceptors.response.use(
      (response) => response,
      (error: AxiosError<ApiErrorResponse>) => {
        const suppressToast = Boolean((error.config as any)?.suppressToast);
        const status = error.response?.status;
        if (status === 401) {
          this.clearToken();
          toast.error('Session expired. Please login again.');
          window.location.href = '/login';
        } else if (status && status >= 500) {
          if (!suppressToast) toast.error('Server error. Please try again later.');
        } else if (error.response?.data) {
          if (!suppressToast) toast.error(getErrorMessage(error));
        }
        return Promise.reject(error);
      }
    );

    // Load token from localStorage
    this.loadToken();
  }

  private loadToken() {
    const savedToken = localStorage.getItem('access_token');
    if (savedToken) {
      this.token = savedToken;
    }
  }

  setToken(token: string) {
    this.token = token;
    localStorage.setItem('access_token', token);
  }

  clearToken() {
    this.token = null;
    localStorage.removeItem('access_token');
  }

  // Generic HTTP methods for workflows and other dynamic endpoints
  async get<T = any>(url: string, config?: any): Promise<{ data: T }> {
    return this.client.get(`/api/v1${url}`, config);
  }

  async post<T = any>(url: string, data?: any, config?: any): Promise<{ data: T }> {
    return this.client.post(`/api/v1${url}`, data, config);
  }

  async put<T = any>(url: string, data?: any, config?: any): Promise<{ data: T }> {
    return this.client.put(`/api/v1${url}`, data, config);
  }

  async delete<T = any>(url: string, config?: any): Promise<{ data: T }> {
    return this.client.delete(`/api/v1${url}`, config);
  }

  // Authentication endpoints
  /** What the sign-in page offers; null when it cannot be read. */
  async getSignInOptions(): Promise<components['schemas']['SignInOptions'] | null> {
    try {
      const response = await this.client.get('/api/v1/auth/options');
      return response.data;
    } catch {
      return null;
    }
  }

  async login(username: string, password: string): Promise<LoginResponse> {
    try {
      const response = await this.client.post('/api/v1/auth/login', {
        username,
        password,
      });
      return response.data;
    } catch (error) {
      const axiosError = error as AxiosError<ApiErrorResponse>;
      console.error('API: Login error:', getErrorMessage(axiosError));
      throw error;
    }
  }

  async register(userData: {
    username: string;
    email: string;
    password: string;
    full_name?: string;
  }): Promise<User> {
    const response = await this.client.post('/api/v1/auth/register', userData);
    return response.data;
  }

  async getCurrentUser(): Promise<User> {
    const response = await this.client.get('/api/v1/auth/me');
    return response.data;
  }

  async logout(): Promise<void> {
    await this.client.post('/api/v1/auth/logout');
  }

  // Chat endpoints
  async getChatSessions(): Promise<ChatSession[]> {
    try {
      console.log('API: Fetching chat sessions from /api/v1/chat/sessions');
      const response = await this.client.get('/api/v1/chat/sessions');
      console.log('API: Chat sessions response:', response.data);
      // Backend returns PaginatedResponse with items array
      const sessions = response.data?.items || response.data || [];
      console.log('API: Returning sessions:', sessions.length);
      return sessions;
    } catch (error: any) {
      console.error('API: Error fetching chat sessions:', error);
      console.error('API: Error response:', error.response?.data);
      throw error;
    }
  }

  async createChatSession(title?: string, extra_metadata?: Record<string, any>): Promise<ChatSession> {
    const response = await this.client.post('/api/v1/chat/sessions', {
      title,
      extra_metadata,
    });
    return response.data;
  }

  async getChatSession(sessionId: string): Promise<ChatSession> {
    const response = await this.client.get(`/api/v1/chat/sessions/${sessionId}`);
    return response.data;
  }

  async updateChatSession(
    sessionId: string,
    payload: { title?: string | null; extra_metadata?: Record<string, any> | null }
  ): Promise<ChatSession> {
    const response = await this.client.patch(`/api/v1/chat/sessions/${sessionId}`, payload);
    return response.data;
  }

  // ==================== AI Hub Plugin (Admin) ====================
  async createAIHubPlugin(payload: {
    plugin_type: 'dataset_preset' | 'eval_template';
    plugin: Record<string, any>;
    overwrite?: boolean;
  }): Promise<{ ok: boolean; plugin_type: string; plugin_id: string; path: string; overwritten: boolean; warnings?: string[] }> {
    const response = await this.client.post('/api/v1/admin/ai-hub/plugins/create', payload);
    return response.data;
  }

  async getAIHubCustomerProfile(): Promise<{ profile: any | null; raw?: string | null }> {
    const response = await this.client.get('/api/v1/admin/ai-hub/customer-profile');
    return response.data;
  }

  async setAIHubCustomerProfile(payload: { profile: { name: string; keywords: string[]; preferred_workflows: string[]; notes?: string | null } }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/ai-hub/customer-profile', payload);
    return response.data;
  }

  async clearAIHubRecommendationFeedback(profileId: string): Promise<{ ok: boolean; deleted: number }> {
    const response = await this.client.delete('/api/v1/admin/ai-hub/recommendation-feedback', {
      params: { profile_id: profileId },
    });
    return response.data;
  }

  async getAIHubRecommendationFeedbackStats(profileId: string, limit: number = 50): Promise<{ profile_id: string; rows: any[] }> {
    const response = await this.client.get('/api/v1/admin/ai-hub/recommendation-feedback/stats', {
      params: { profile_id: profileId, limit },
    });
    return response.data;
  }

  async backfillAIHubRecommendationFeedbackProfileId(payload: { profile_id: string; profile_name: string }): Promise<{ ok: boolean; profile_id: string; updated: number }> {
    const response = await this.client.post('/api/v1/admin/ai-hub/recommendation-feedback/backfill-profile-id', null, {
      params: payload,
    });
    return response.data;
  }

  // ==================== AI Scientist learning loop ====================
  async listAIHubRecommendationFeedback(jobId: string): Promise<{ items: any[]; total: number }> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/ai-hub/recommendation-feedback`);
    return response.data;
  }

  async submitAIHubRecommendationFeedback(
    jobId: string,
    payload: { workflow: 'triage' | 'extraction' | 'literature'; item_type: 'dataset_preset' | 'eval_template'; item_id: string; decision: 'accept' | 'reject'; reason?: string | null }
  ): Promise<any> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/ai-hub/recommendation-feedback`, payload);
    return response.data;
  }

  async sendMessage(sessionId: string, content: string): Promise<ChatMessage> {
    const response = await this.client.post(
      `/api/v1/chat/sessions/${sessionId}/messages`,
      { content }
    );
    return response.data;
  }

  async deleteChatSession(sessionId: string): Promise<void> {
    try {
      console.log('API: Deleting chat session:', sessionId);
      const response = await this.client.delete(`/api/v1/chat/sessions/${sessionId}`);
      console.log('API: Chat session deleted successfully:', response.data);
      return response.data;
    } catch (error: any) {
      console.error('API: Error deleting chat session:', error);
      console.error('API: Error status:', error.response?.status);
      console.error('API: Error response:', error.response?.data);
      console.error('API: Error message:', error.message);
      throw error;
    }
  }

  async submitMessageFeedback(
    messageId: string,
    rating: number,
    feedback?: string
  ): Promise<void> {
    await this.client.put(`/api/v1/chat/messages/${messageId}/feedback`, {
      rating,
      feedback,
    });
  }

  // Document endpoints
  async getDocuments(params?: {
    skip?: number;
    limit?: number;
    source_id?: string;
    search?: string;
    /** A folder key from getDocumentFolderTree(): the server resolves it, so
     *  the tree and this list can never disagree about a folder's contents. */
    folder?: string;
    owner_persona_id?: string;
    persona_id?: string;
    persona_role?: string;
  }): Promise<Document[]> {
    const response = await this.client.get('/api/v1/documents/', { params });
    // Backend returns PaginatedResponse with items array
    return response.data?.items || response.data || [];
  }

  // ------------------------------------------------------------- Pipelines

  /** Everything wrong with a pipeline spec, before anything expensive runs.
   *  Read-only: this launches nothing. */
  async checkPipeline(
    spec: Record<string, any>,
    budgetSeconds?: number
  ): Promise<PipelineCheck> {
    const response = await this.client.post('/api/v1/agent-pipelines/check', {
      spec,
      budget_seconds: budgetSeconds,
    });
    return response.data;
  }

  /** Start a pipeline. Every check from checkPipeline runs again server-side
   *  and refuses rather than advises — pass `acknowledgedSeconds` so a spec
   *  edited since it was priced is rejected instead of quietly costing more. */
  async launchPipeline(
    spec: Record<string, any>,
    options?: {
      budgetSeconds?: number;
      acknowledgedSeconds?: number;
      /** The saved pipeline this run comes from, recorded on both sides. */
      pipelineId?: string;
    }
  ): Promise<PipelineLaunch> {
    const response = await this.client.post('/api/v1/agent-pipelines/launch', {
      spec,
      budget_seconds: options?.budgetSeconds,
      acknowledged_seconds: options?.acknowledgedSeconds,
      pipeline_id: options?.pipelineId,
    });
    return response.data;
  }

  /** This user's saved pipelines, most recently touched first. */
  async listSavedPipelines(): Promise<SavedPipeline[]> {
    const response = await this.client.get('/api/v1/agent-pipelines');
    return response.data;
  }

  /** Evidence types each contract-less stage is probably asking for.
   *
   *  Suggestions only: each carries the tool behind it and the words that
   *  matched, because a goal sharing one generic word with the vocabulary
   *  produces suggestions worth dismissing. */
  async suggestContracts(spec: unknown): Promise<ContractSuggestions> {
    const response = await this.client.post(
      '/api/v1/agent-pipelines/suggest-contracts',
      { spec },
      // A spec mid-edit is often not a pipeline yet; that is not worth a toast
      // on every keystroke.
      { suppressToast: true } as any
    );
    return response.data;
  }

  /** Saved chains, and whether each can become a pipeline.
   *
   *  A survey rather than a conversion: a chain that converts still arrives
   *  with empty contracts, and one that does not needs a decision. */
  async surveyChainsForImport(): Promise<ChainImportSurvey> {
    const response = await this.client.get('/api/v1/agent-pipelines/import/chains');
    return response.data;
  }

  /** Save one chain as a pipeline. The chain is left where it is. */
  async importChainAsPipeline(
    chainId: string,
    name?: string,
    variables?: Record<string, string>
  ): Promise<SavedPipeline> {
    const response = await this.client.post(
      '/api/v1/agent-pipelines/import/chains',
      { chain_id: chainId, name, variables },
      // A chain that cannot be expressed as a pipeline answers 422 with the
      // blocking step. The panel shows that in place; a toast would be a
      // second, worse telling of it.
      { suppressToast: true } as any
    );
    return response.data;
  }

  /** Save a pipeline. A spec that does not check is still saved — work in
   *  progress is worth keeping — with the verdict recorded alongside it. */
  async saveSavedPipeline(payload: {
    name: string;
    spec: Record<string, any>;
    description?: string;
  }): Promise<SavedPipeline> {
    const response = await this.client.post('/api/v1/agent-pipelines', payload);
    return response.data;
  }

  async updateSavedPipeline(
    id: string,
    payload: { name?: string; spec?: Record<string, any>; description?: string }
  ): Promise<SavedPipeline> {
    const response = await this.client.patch(`/api/v1/agent-pipelines/${id}`, payload);
    return response.data;
  }

  async deleteSavedPipeline(id: string): Promise<{ deleted: string; name: string }> {
    const response = await this.client.delete(`/api/v1/agent-pipelines/${id}`);
    return response.data;
  }

  /** The job chain a pipeline compiles to, returned rather than launched. */
  async bindPipeline(spec: Record<string, any>): Promise<PipelineBinding> {
    const response = await this.client.post('/api/v1/agent-pipelines/bind', { spec });
    return response.data;
  }

  /** What a run found, and whether it is what was asked for.
   *
   *  Separate from the job record because evidence is large: a list of forty
   *  runs should not carry forty sets of findings to show a count. */
  async getJobEvidence(jobId: string): Promise<AgentJobEvidence> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/evidence`);
    return response.data;
  }

  /** Reject one result, with the reason that makes the rejection useful.
   *
   *  Advisory by design: no verdict changes and nothing downstream is
   *  invalidated. What it does is travel — a restart of the stage begins with
   *  this as an operator correction. */
  async disputeJobEvidence(
    jobId: string,
    index: number,
    reason: string
  ): Promise<{ job_id: string; index: number; reason: string; advisory: boolean }> {
    const response = await this.client.post(
      `/api/v1/agent-jobs/${jobId}/evidence/${index}/dispute`,
      { reason }
    );
    return response.data;
  }

  /** Take a rejection back — a measurement re-taken and found good. */
  async withdrawJobEvidenceDispute(
    jobId: string,
    index: number
  ): Promise<{ job_id: string; index: number; withdrawn: number }> {
    const response = await this.client.delete(
      `/api/v1/agent-jobs/${jobId}/evidence/${index}/dispute`
    );
    return response.data;
  }

  /** The environment a run worked in, and what it changed.
   *
   *  Addressed through the job rather than by workspace id: this is "how did
   *  this stage produce this result", not a repository browser. */
  async getJobWorkspace(jobId: string, path = '.'): Promise<AgentJobWorkspace> {
    const response = await this.client.get(
      `/api/v1/agent-jobs/${jobId}/workspace`,
      // Both non-2xx answers here are answers, not failures: 404 means this run
      // never made a workspace (most runs do not), and 410 means its files were
      // swept after the retention window. The panel renders each deliberately --
      // nothing for the first, an explanation for the second -- so a toast on
      // top of that shouts an error at someone opening an ordinary research job.
      { params: { path }, suppressToast: true } as any
    );
    return response.data;
  }

  /** One file from that workspace, as it stands now. Read-only. */
  async getJobWorkspaceFile(
    jobId: string,
    path: string
  ): Promise<AgentJobWorkspaceFile> {
    const response = await this.client.get(
      `/api/v1/agent-jobs/${jobId}/workspace/file`,
      { params: { path }, suppressToast: true } as any
    );
    return response.data;
  }

  /** The finding types a contract may require, and the job types available.
   *  Fetched rather than hardcoded: it is derived from the tool specs, so a
   *  list kept here would drift the first time a tool is added. */
  async getPipelineVocabulary(): Promise<PipelineVocabulary> {
    const response = await this.client.get('/api/v1/agent-pipelines/vocabulary');
    return response.data;
  }

  /** Draft a pipeline from a description of what you want done. Spends one
   *  LLM call and launches nothing — the draft lands in the editor and is
   *  checked there like anything else. */
  async draftPipeline(
    description: string,
    budgetSeconds?: number
  ): Promise<PipelineDraft> {
    const response = await this.client.post('/api/v1/agent-pipelines/draft', {
      description,
      budget_seconds: budgetSeconds,
    });
    return response.data;
  }

  /** How far a run got, stage by stage — including the stages it has not
   *  reached yet, which is what makes it a progress view rather than a list of
   *  what already happened. */
  async getPipelineRun(rootJobId: string): Promise<PipelineRun> {
    const response = await this.client.get(
      `/api/v1/agent-pipelines/runs/${rootJobId}/stages`
    );
    return response.data;
  }

  async previewPipelineBindings(rootJobId: string, spec: Record<string, unknown>, stage: string): Promise<PipelineBindingPreview> {
    const response = await this.client.post<PipelineBindingPreview>(
      `/api/v1/agent-pipelines/runs/${rootJobId}/bindings/preview`, { spec, stage }
    );
    return response.data;
  }

  /** Run one stage again on the evidence the stages before it established,
   *  rather than paying for the whole pipeline to reach the same point in a
   *  different run. `note` reaches the restarted stage as an operator
   *  correction it actually reads — without one it usually repeats itself. */
  async restartPipelineStage(
    rootJobId: string,
    stage: string,
    note?: string
  ): Promise<PipelineStageRestart> {
    const response = await this.client.post(
      `/api/v1/agent-pipelines/runs/${rootJobId}/restart`,
      { stage, note }
    );
    return response.data;
  }

  /** Add a stage the plan did not have, between one that worked and one that
   *  could not. Everything downstream re-derives beneath it. */
  async insertPipelineStage(
    rootJobId: string,
    payload: { after: string; stage: Record<string, any>; note?: string }
  ): Promise<PipelineStageInsertion> {
    const response = await this.client.post(
      `/api/v1/agent-pipelines/runs/${rootJobId}/insert-stage`,
      payload
    );
    return response.data;
  }

  // -------------------------------------------------------- Document folders

  /** The whole tree: computed system folders, then this user's own. */
  async getDocumentFolderTree(includeSystem = true): Promise<DocumentFolderTree> {
    const response = await this.client.get('/api/v1/document-folders/tree', {
      params: { include_system: includeSystem },
    });
    return response.data;
  }

  async createDocumentFolder(payload: {
    name: string;
    parent_id?: string | null;
    description?: string | null;
    color?: string | null;
    position?: number;
  }): Promise<DocumentFolder> {
    const response = await this.client.post('/api/v1/document-folders', payload);
    return response.data;
  }

  /** Rename, recolour or reorder. A move needs `reparent: true` as well,
   *  because `parent_id: null` cannot otherwise be told from "unchanged". */
  async updateDocumentFolder(
    folderId: string,
    payload: {
      name?: string;
      description?: string | null;
      color?: string | null;
      position?: number;
      parent_id?: string | null;
      reparent?: boolean;
    }
  ): Promise<DocumentFolder> {
    const response = await this.client.patch(
      `/api/v1/document-folders/${folderId}`,
      payload
    );
    return response.data;
  }

  async deleteDocumentFolder(folderId: string, recursive = false): Promise<{
    deleted: string;
    name: string;
    subfolders_deleted: number;
  }> {
    const response = await this.client.delete(`/api/v1/document-folders/${folderId}`, {
      params: { recursive },
    });
    return response.data;
  }

  async addDocumentsToFolder(
    folderId: string,
    documentIds: string[]
  ): Promise<DocumentFolderItemsResult> {
    const response = await this.client.post(
      `/api/v1/document-folders/${folderId}/documents`,
      { document_ids: documentIds }
    );
    return response.data;
  }

  async removeDocumentsFromFolder(
    folderId: string,
    documentIds: string[]
  ): Promise<DocumentFolderItemsResult> {
    // A body on DELETE, which axios needs told explicitly.
    const response = await this.client.delete(
      `/api/v1/document-folders/${folderId}/documents`,
      { data: { document_ids: documentIds } }
    );
    return response.data;
  }

  /** Which of this user's folders hold a document. */
  async getFoldersForDocument(documentId: string): Promise<DocumentFolderRef[]> {
    const response = await this.client.get(
      `/api/v1/document-folders/for-document/${documentId}`
    );
    return response.data;
  }

  async searchDocuments(params: SearchParams): Promise<SearchResponse> {
    const response = await this.client.get('/api/v1/documents/search', { params });
    return response.data;
  }

  async getDocument(documentId: string): Promise<Document> {
    const response = await this.client.get(`/api/v1/documents/${documentId}`);
    return response.data;
  }

  async ingestUrl(payload: {
    url: string;
    title?: string;
    tags?: string[];
    ingest_mode?: "auto" | "web" | "youtube";
    youtube_audio_only?: boolean;
    follow_links?: boolean;
    max_pages?: number;
    max_depth?: number;
    same_domain_only?: boolean;
    one_document_per_page?: boolean;
    allow_private_networks?: boolean;
    max_content_chars?: number;
  }): Promise<{
    action: string;
    root_url?: string;
    total_pages_scraped?: number;
    created?: Array<{ document_id: string; url: string; title?: string }>;
    updated?: Array<{ document_id: string; url: string; title?: string }>;
    skipped?: Array<any>;
    errors?: Array<any>;
  }> {
    const response = await this.client.post('/api/v1/documents/ingest-url', payload);
    return response.data;
  }

  async ingestUrlAsync(payload: {
    url: string;
    title?: string;
    tags?: string[];
    ingest_mode?: "auto" | "web" | "youtube";
    youtube_audio_only?: boolean;
    follow_links?: boolean;
    max_pages?: number;
    max_depth?: number;
    same_domain_only?: boolean;
    one_document_per_page?: boolean;
    allow_private_networks?: boolean;
    max_content_chars?: number;
  }): Promise<{ job_id: string; progress_key: string }> {
    const response = await this.client.post('/api/v1/documents/ingest-url/async', payload);
    return response.data;
  }

  // Knowledge Graph endpoints
  async getKGStats(): Promise<{ entities: number; relationships: number; mentions: number }> {
    const response = await this.client.get('/api/v1/kg/stats');
    return response.data;
  }

  // Vector store / embedding model
  async getVectorStoreStats(): Promise<{ total_chunks?: number; collection_name?: string; embedding_model?: string; available_models?: string[]; error?: string }>{
    const response = await this.client.get('/api/v1/admin/vector-store/stats');
    return response.data;
  }

  async switchEmbeddingModel(modelName: string): Promise<{ message: string }>{
    const response = await this.client.post('/api/v1/admin/vector-store/switch-model', null, { params: { model_name: modelName } });
    return response.data;
  }

  // LLM models
  async getDefaultLLMRoute(): Promise<{
    default_route: { provider: string; model: string | null } | null;
    configured_default_route: { provider: string; model: string | null } | null;
    default_route_providers: Array<{ id: string; label: string }>;
  }> {
    const response = await this.client.get('/api/v1/admin/llm/routing');
    return response.data;
  }

  async setDefaultLLMRoute(route: { provider: string; model: string | null } | null): Promise<void> {
    const response = await this.client.post('/api/v1/admin/llm/routing', { default_route: route });
    if (!response.data.updated?.default_route) throw new Error('Could not save the LLM default');
  }

  async listLLMModels(): Promise<{ models: string[]; default_model?: string }>{
    const response = await this.client.get('/api/v1/admin/llm/models');
    return response.data;
  }

  async switchLLMModel(modelName: string): Promise<{ message: string; model: string }>{
    const response = await this.client.post('/api/v1/admin/llm/switch-model', null, { params: { model_name: modelName } });
    return response.data;
  }

  // User LLM Settings
  async getUserLLMSettings(): Promise<LLMSettings> {
    const response = await this.client.get('/api/v1/users/me/llm-settings');
    return response.data;
  }

  async updateUserLLMSettings(
    settings: Omit<components['schemas']['LLMSettingsUpdate'], 'llm_providers'> & {
      llm_providers?: SavedLLMProviderInput[] | null;
    },
  ): Promise<LLMSettings> {
    const response = await this.client.put('/api/v1/users/me/llm-settings', settings);
    return response.data;
  }

  async clearUserLLMSettings(): Promise<{ message: string }> {
    const response = await this.client.delete('/api/v1/users/me/llm-settings');
    return response.data;
  }

  async listMyLLMModels(params?: { provider?: string }): Promise<components['schemas']['LLMModelsResponse']> {
    const response = await this.client.get('/api/v1/users/me/llm-models', { params });
    return response.data;
  }

  async getLLMProviderCatalog(): Promise<LLMProviderCatalog> {
    const response = await this.client.get('/api/v1/users/me/llm-providers');
    return response.data;
  }

  async testLLMProvider(
    body: components['schemas']['ProviderTestRequest'],
  ): Promise<components['schemas']['ProviderTestResponse']> {
    const response = await this.client.post('/api/v1/users/me/llm-providers/test', body);
    return response.data;
  }

  // Agent Chat API
  async agentChat(request: {
    message: string;
    agent_id?: string;
    conversation_history?: Array<{
      id: string;
      role: string;
      content: string;
      tool_calls?: any[];
      created_at: string;
    }>;
  }): Promise<{
    message: {
      id: string;
      role: string;
      content: string;
      tool_calls?: any[];
      created_at: string;
    };
    tool_results?: Array<{
      id: string;
      tool_name: string;
      tool_input: Record<string, any>;
      tool_output?: any;
      status: string;
      error?: string;
      execution_time_ms?: number;
    }>;
    requires_user_action: boolean;
    action_type?: string;
    routing_info?: {
      agent_id: string;
      agent_name: string;
      agent_display_name: string;
      routing_reason: string;
      handoff_from?: string | null;
    };
  }> {
    const response = await this.client.post('/api/v1/agent/chat', request);
    return response.data;
  }

  async agentGetTools(): Promise<{
    tools: Array<{
      name: string;
      description: string;
      parameters: any;
    }>;
  }> {
    const response = await this.client.get('/api/v1/agent/tools');
    return response.data;
  }

  async agentConfirmDelete(documentId: string): Promise<{
    action: string;
    document_id: string;
    title?: string;
    message?: string;
  }> {
    const response = await this.client.post(`/api/v1/agent/confirm-delete/${documentId}`);
    return response.data;
  }

  async searchArxiv(params: {
    q: string;
    start?: number;
    max_results?: number;
    sort_by?: 'relevance' | 'lastUpdatedDate' | 'submittedDate';
    sort_order?: 'ascending' | 'descending';
  }): Promise<ArxivSearchResponse> {
    const response = await this.client.get('/api/v1/research/arxiv/search', { params });
    return response.data;
  }

  async translateArxivQuery(payload: {
    text: string;
    categories?: string[];
  }): Promise<{ query: string }>{
    const response = await this.client.post('/api/v1/research/arxiv/translate-query', payload);
    return response.data;
  }

  async listArxivImports(params?: {
    limit?: number;
    offset?: number;
  }): Promise<{ items: Array<any>; total: number; limit: number; offset: number }>{
    const response = await this.client.get('/api/v1/research/arxiv/imports', { params });
    return response.data;
  }

  async ingestArxivPapers(payload: {
    name?: string;
    search_queries?: string[];
    paper_ids?: string[];
    categories?: string[];
    max_results?: number;
    start?: number;
    sort_by?: 'relevance' | 'lastUpdatedDate' | 'submittedDate';
    sort_order?: 'ascending' | 'descending';
    auto_sync?: boolean;
    auto_summarize?: boolean;
    auto_literature_review?: boolean;
    topic?: string;
  }): Promise<DocumentSource> {
    const response = await this.client.post('/api/v1/documents/sources/arxiv', payload);
    return response.data;
  }

  async ingestArxivInstant(payload: {
    arxiv_input: string;
    auto_summarize?: boolean;
    auto_enrich?: boolean;
  }): Promise<InstantArxivIngestResponse> {
    const response = await this.client.post('/api/v1/documents/ingest-arxiv-instant', {
      arxiv_input: payload.arxiv_input,
      auto_summarize: payload.auto_summarize ?? true,
      auto_enrich: payload.auto_enrich ?? true,
    });
    return response.data;
  }

  async summarizeArxivImport(
    sourceId: string,
    payload?: { force?: boolean; limit?: number; only_missing?: boolean }
  ): Promise<{ message: string; source_id: string; queued: number; considered: number }>{
    const response = await this.client.post(`/api/v1/research/arxiv/imports/${sourceId}/summarize`, {
      force: payload?.force ?? false,
      limit: payload?.limit ?? 200,
      only_missing: payload?.only_missing ?? true,
    });
    return response.data;
  }

  async generateReviewForArxivImport(
    sourceId: string,
    payload?: { topic?: string | null }
  ): Promise<{ message: string; source_id: string; task_id: string }>{
    const response = await this.client.post(`/api/v1/research/arxiv/imports/${sourceId}/generate-review`, {
      topic: payload?.topic ?? null,
    });
    return response.data;
  }

  async generateSlidesForArxivImport(
    sourceId: string,
    payload?: {
      title?: string;
      topic?: string | null;
      slide_count?: number;
      style?: string;
      include_diagrams?: boolean;
      prefer_review_document?: boolean;
    }
  ): Promise<{ message: string; source_id: string; presentation_job_id: string }>{
    const response = await this.client.post(`/api/v1/research/arxiv/imports/${sourceId}/generate-slides`, payload || {});
    return response.data;
  }

  async enrichMetadataForArxivImport(
    sourceId: string,
    payload?: { force?: boolean; limit?: number }
  ): Promise<{ message: string; source_id: string; task_id: string }>{
    const response = await this.client.post(`/api/v1/research/arxiv/imports/${sourceId}/enrich-metadata`, {
      force: payload?.force ?? false,
      limit: payload?.limit ?? 500,
    });
    return response.data;
  }

  async listResearchPapers(params?: {
    source_id?: string;
    arxiv_id?: string;
    arxiv_ids?: string;
    limit?: number;
    offset?: number;
  }): Promise<ResearchPaperListResponse> {
    const response = await this.client.get('/api/v1/research/papers', { params });
    return response.data;
  }

  async getResearchPaper(paperId: string): Promise<ResearchPaper> {
    const response = await this.client.get(`/api/v1/research/papers/${paperId}`);
    return response.data;
  }

  async listPaperExtractionJobs(params?: { source_id?: string }): Promise<PaperExtractionJob[]> {
    const response = await this.client.get('/api/v1/research/papers/jobs', { params });
    return response.data;
  }

  async extractResearchPapers(data: {
    document_ids?: string[];
    source_id?: string;
    force?: boolean;
    limit?: number;
  }): Promise<PaperExtractionJob[]> {
    const response = await this.client.post('/api/v1/research/papers/extract', data);
    return response.data;
  }

  async reextractResearchPaper(paperId: string): Promise<PaperExtractionJob> {
    const response = await this.client.post(`/api/v1/research/papers/${paperId}/reextract`);
    return response.data;
  }

  async saveResearchPaperAsNote(paperId: string, data?: { title?: string; tags?: string[] }): Promise<{ id: string; title: string }> {
    const response = await this.client.post(`/api/v1/research/papers/${paperId}/save-as-note`, data || {});
    return response.data;
  }

  async listReadingLists(params?: { limit?: number; offset?: number }): Promise<{ items: any[]; total: number; limit: number; offset: number }>{
    const response = await this.client.get('/api/v1/reading-lists', { params });
    return response.data;
  }

  async getReadingList(readingListId: string): Promise<any> {
    const response = await this.client.get(`/api/v1/reading-lists/${readingListId}`);
    return response.data;
  }

  async createReadingList(payload: {
    name: string;
    description?: string | null;
    source_id?: string | null;
    auto_populate_from_source?: boolean;
  }): Promise<any> {
    const response = await this.client.post('/api/v1/reading-lists', payload);
    return response.data;
  }

  async updateReadingListItem(
    readingListId: string,
    itemId: string,
    payload: { status?: 'to-read' | 'reading' | 'done'; priority?: number; position?: number; notes?: string | null }
  ): Promise<any> {
    const response = await this.client.put(`/api/v1/reading-lists/${readingListId}/items/${itemId}`, payload);
    return response.data;
  }

  async createWorkflow(payload: any): Promise<any> {
    const response = await this.client.post('/api/v1/workflows', payload);
    return response.data;
  }

  async searchKGEntities(
    q?: string,
    limit: number = 50,
    offset: number = 0
  ): Promise<{ items: Array<{ id: string; canonical_name: string; entity_type: string }>; total: number; limit: number; offset: number }> {
    const response = await this.client.get('/api/v1/kg/entities', { params: { q, limit, offset } });
    return response.data;
  }

  async getKGDocumentGraph(documentId: string): Promise<{ nodes: Array<{ id: string; name: string; type: string }>; edges: Array<{ id: string; type: string; source: string; target: string; confidence?: number; evidence?: string | null; chunk_id?: string | null }> }> {
    const response = await this.client.get(`/api/v1/kg/document/${documentId}/graph`);
    return response.data;
  }

  async rebuildKGForDocument(documentId: string): Promise<{ message: string; mentions: number; relationships: number }> {
    const response = await this.client.post(`/api/v1/kg/document/${documentId}/rebuild`);
    return response.data;
  }

  async summarizeDocument(documentId: string, force: boolean = false): Promise<{ message: string; task_id: string }>{
    const response = await this.client.post(`/api/v1/documents/${documentId}/summarize`, null, { params: { force } });
    return response.data;
  }

  async getRelatedDocuments(documentId: string, limit: number = 8): Promise<{ items: any[]; limit: number }>{
    const response = await this.client.get(`/api/v1/documents/${documentId}/related`, { params: { limit } });
    return response.data;
  }

  async summarizeMissingDocuments(limit: number = 500): Promise<{ queued: number }>{
    const response = await this.client.post(`/api/v1/documents/summarize-missing`, null, { params: { limit } });
    return response.data;
  }

  async listPersonas(params?: {
    search?: string;
    page?: number;
    page_size?: number;
    include_inactive?: boolean;
  }): Promise<{ items: Persona[]; total: number; page: number; page_size: number }> {
    const response = await this.client.get('/api/v1/personas/', { params });
    return response.data;
  }

  async getPersona(personaId: string): Promise<Persona> {
    const response = await this.client.get(`/api/v1/personas/${personaId}`);
    return response.data;
  }

  async createPersona(data: {
    name: string;
    platform_id?: string | null;
    user_id?: string | null;
    description?: string | null;
    avatar_url?: string | null;
    is_active?: boolean;
    is_system?: boolean;
  }): Promise<Persona> {
    const response = await this.client.post('/api/v1/personas/', data);
    return response.data;
  }

  async updatePersona(
    personaId: string,
    data: {
      name?: string;
      platform_id?: string | null;
      user_id?: string | null;
      description?: string | null;
      avatar_url?: string | null;
      is_active?: boolean;
      is_system?: boolean;
    }
  ): Promise<Persona> {
    const response = await this.client.put(`/api/v1/personas/${personaId}`, data);
    return response.data;
  }

  async deletePersona(personaId: string): Promise<void> {
    await this.client.delete(`/api/v1/personas/${personaId}`);
  }

  async requestPersonaEdit(
    personaId: string,
    data: { message: string; document_id?: string | null }
  ): Promise<{ id: string }> {
    const response = await this.client.post(`/api/v1/personas/${personaId}/edit-request`, data);
    return response.data;
  }

  // Agent Definition Admin API
  async listAgentDefinitions(params?: {
    search?: string;
    active_only?: boolean;
  }): Promise<{ agents: AgentDefinitionSummary[]; total: number }> {
    const response = await this.client.get('/api/v1/agent/agents', { params });
    return response.data;
  }

  async getAgentDefinition(agentId: string): Promise<AgentDefinition> {
    const response = await this.client.get(`/api/v1/agent/agents/${agentId}`);
    return {
      ...response.data,
      system_prompt: response.data?.system_prompt ?? null,
    };
  }

  /** Draft an agent definition from a description. Creates nothing: the reply
   *  is for review, and `notes` says what had to be repaired. */
  async draftAgentDefinition(
    description: string,
    current?: Partial<AgentDefinitionCreate> | null
  ): Promise<{ definition: AgentDefinitionCreate | null; notes: string[] }> {
    const response = await this.client.post('/api/v1/agent/agents/draft', {
      description,
      // What is on the form, not the last draft: a hand edit between passes
      // would otherwise be discarded.
      ...(current ? { current } : {}),
    });
    return response.data;
  }

  async createAgentDefinition(data: AgentDefinitionCreate): Promise<AgentDefinition> {
    const response = await this.client.post('/api/v1/agent/agents', data);
    return response.data;
  }

  async updateAgentDefinition(
    agentId: string,
    data: AgentDefinitionUpdate
  ): Promise<AgentDefinition> {
    const response = await this.client.put(`/api/v1/agent/agents/${agentId}`, data);
    return response.data;
  }

  async deleteAgentDefinition(agentId: string): Promise<{ status: string; deleted: string; name: string }> {
    const response = await this.client.delete(`/api/v1/agent/agents/${agentId}`);
    return response.data;
  }

  async duplicateAgentDefinition(agentId: string): Promise<AgentDefinition> {
    const response = await this.client.post(`/api/v1/agent/agents/${agentId}/duplicate`);
    return response.data;
  }

  async listAgentCapabilities(): Promise<{ capabilities: CapabilityInfo[] }> {
    const response = await this.client.get('/api/v1/agent/capabilities');
    return response.data;
  }

  async listAgentTools(): Promise<{ tools: Array<{ name: string; description: string; parameters: any }> }> {
    const response = await this.client.get('/api/v1/agent/tools');
    return response.data;
  }

  // Agent Builder - Templates
  async listAgentTemplates(category?: string): Promise<{
    templates: Array<{
      template_id: string;
      name: string;
      display_name: string;
      description: string;
      category: string;
      capabilities: string[];
      tool_count: number;
      use_cases: string[];
    }>;
    categories: string[];
    total: number;
  }> {
    const response = await this.client.get('/api/v1/agent/templates', {
      params: category ? { category } : undefined,
    });
    return response.data;
  }

  async getAgentTemplate(templateId: string): Promise<{
    template_id: string;
    name: string;
    display_name: string;
    description: string;
    category: string;
    system_prompt: string;
    capabilities: string[];
    tool_whitelist?: string[];
    priority: number;
    use_cases: string[];
  }> {
    const response = await this.client.get(`/api/v1/agent/templates/${templateId}`);
    return response.data;
  }

  async createAgentFromTemplate(
    templateId: string,
    name?: string,
    displayName?: string
  ): Promise<{
    message: string;
    agent: AgentDefinition;
    template_id: string;
  }> {
    const response = await this.client.post(`/api/v1/agent/templates/${templateId}/create`, null, {
      params: { name, display_name: displayName },
    });
    return response.data;
  }

  // Agent Builder - Lifecycle
  async publishAgent(agentId: string): Promise<{
    message: string;
    agent_id: string;
    is_active: boolean;
    lifecycle_status: string;
  }> {
    const response = await this.client.post(`/api/v1/agent/agents/${agentId}/publish`);
    return response.data;
  }

  async archiveAgent(agentId: string): Promise<{
    message: string;
    agent_id: string;
    lifecycle_status: string;
  }> {
    const response = await this.client.post(`/api/v1/agent/agents/${agentId}/archive`);
    return response.data;
  }

  // Agent Builder - Testing
  async testAgentRouting(
    agentId: string,
    message: string
  ): Promise<{
    agent: { id: string; name: string; display_name: string };
    test_message: string;
    intent_analysis: {
      detected_capabilities: string[];
      intent_keywords: string[];
      score: number;
    };
    routing_result: {
      would_route: boolean;
      selected_agent: string | null;
      routing_reason: string;
    };
    available_tools: string[];
    total_tools_available: number;
  }> {
    const response = await this.client.post(`/api/v1/agent/agents/${agentId}/test`, null, {
      params: { message },
    });
    return response.data;
  }

  // Agent Builder - Analytics
  async getAgentAnalytics(
    agentId: string,
    days: number = 30
  ): Promise<{
    agent: {
      id: string;
      name: string;
      display_name: string;
      is_active: boolean;
    };
    period_days: number;
    summary: {
      total_turns: number;
      unique_conversations: number;
      handoffs_received: number;
      total_tool_calls: number;
    };
    tool_usage: Array<{
      tool_name: string;
      call_count: number;
      avg_execution_time_ms: number | null;
    }>;
    status_distribution: Record<string, number>;
    daily_trend: Array<{ date: string; turns: number }>;
  }> {
    const response = await this.client.get(`/api/v1/agent/agents/${agentId}/analytics`, {
      params: { days },
    });
    return response.data;
  }

  async mergeKGEntities(sourceId: string, targetId: string): Promise<{ message: string }> {
    const response = await this.client.post('/api/v1/kg/entities/merge', { source_id: sourceId, target_id: targetId });
    return response.data;
  }

  async getKGEntity(entityId: string): Promise<{ id: string; canonical_name: string; entity_type: string; description?: string | null; properties?: string | null }> {
    const response = await this.client.get(`/api/v1/kg/entity/${entityId}`);
    return response.data;
  }

  async inferKGEntityType(entityId: string): Promise<{ entity_type: string; confidence?: number | null }> {
    const response = await this.client.post(`/api/v1/kg/entity/${entityId}/infer-type`);
    return response.data;
  }

  async updateKGEntity(
    entityId: string,
    data: Partial<{ canonical_name: string; entity_type: string; description: string | null; properties: string | null }>
  ): Promise<{ id: string; canonical_name: string; entity_type: string; description?: string | null; properties?: string | null }> {
    const response = await this.client.patch(`/api/v1/kg/entity/${entityId}`, data);
    return response.data;
  }

  async deleteKGEntity(entityId: string, confirmName: string): Promise<{ message: string }> {
    const response = await this.client.delete(`/api/v1/kg/entity/${entityId}`, { params: { confirm_name: confirmName } });
    return response.data;
  }

  async getKGAuditLogs(params: {
    action?: string;
    user_id?: string;
    date_from?: string;
    date_to?: string;
    limit?: number;
    offset?: number;
  }): Promise<{ items: Array<{ id: string; user_id: string; user_name?: string; action: string; details?: string; created_at: string }>; total: number; limit: number; offset: number }>{
    const response = await this.client.get('/api/v1/kg/audit', { params });
    return response.data;
  }

  async getGlobalKGGraph(params?: {
    entity_types?: string;
    relation_types?: string;
    min_confidence?: number;
    min_mentions?: number;
    limit_nodes?: number;
    limit_edges?: number;
    search?: string;
  }): Promise<{
    nodes: Array<{
      id: string;
      name: string;
      type: string;
      mention_count?: number;
      description?: string;
    }>;
    edges: Array<{
      id: string;
      type: string;
      source: string;
      target: string;
      confidence?: number;
      evidence?: string | null;
      chunk_id?: string | null;
    }>;
    metadata: {
      total_entities: number;
      total_relationships: number;
      filtered_nodes: number;
      filtered_edges: number;
      entity_types: string[];
      relation_types: string[];
    };
  }> {
    const response = await this.client.get('/api/v1/kg/global/graph', { params });
    return response.data;
  }

  // Users (admin)
  async searchUsers(search: string, page: number = 1, page_size: number = 10): Promise<{ items: Array<User>; total: number; page: number; page_size: number }>{
    const response = await this.client.get('/api/v1/users/', { params: { search, page, page_size } });
    return response.data;
  }

  async listCollaborationUsers(search: string = '', page: number = 1, page_size: number = 50): Promise<{ items: Array<User>; total: number; page: number; page_size: number }>{
    const response = await this.client.get('/api/v1/users/collaboration', { params: { search, page, page_size } });
    return response.data;
  }

  async getResearchPrograms(): Promise<components['schemas']['ResearchProgramsStatus']> {
    const response = await this.client.get('/api/v1/admin/research-programs');
    return response.data;
  }

  // Directory (LDAP) integration (admin). Types come from the generated
  // schema: these responses are not mirrored by hand in types/index.ts.
  async getLdapStatus(): Promise<components['schemas']['LdapStatusResponse']> {
    const response = await this.client.get('/api/v1/admin/ldap/status');
    return response.data;
  }

  async testLdap(username?: string): Promise<components['schemas']['LdapTestResponse']> {
    const response = await this.client.post('/api/v1/admin/ldap/test', {
      username: username || null,
    });
    return response.data;
  }

  async syncLdapAccounts(
    dryRun: boolean
  ): Promise<components['schemas']['LdapSyncResponse']> {
    const response = await this.client.post('/api/v1/admin/ldap/sync', { dry_run: dryRun });
    return response.data;
  }

  async importLdapUsers(
    request: components['schemas']['LdapImportRequest']
  ): Promise<components['schemas']['LdapImportResponse']> {
    const response = await this.client.post('/api/v1/admin/ldap/import', request);
    return response.data;
  }

  async vouchForAccount(
    username: string,
    verified: boolean
  ): Promise<components['schemas']['LdapVouchResponse']> {
    const response = await this.client.post('/api/v1/admin/ldap/vouch', { username, verified });
    return response.data;
  }

  // Everything waiting on the signed-in person, across the doors.
  async getReviewInbox(): Promise<ReviewInbox> {
    const response = await this.client.get('/api/v1/review');
    return response.data;
  }

  // Tool audit & approvals (admin)
  async listToolAudits(params?: { status?: string; limit?: number }): Promise<ToolAudit[]> {
    const response = await this.client.get('/api/v1/audit/tools', { params });
    return response.data;
  }

  async approveToolAudit(auditId: string, note?: string, expectedFinalApproval?: boolean): Promise<ToolAudit> {
    const response = await this.client.post(`/api/v1/audit/tools/${auditId}/approve`, {
      note,
      expected_final_approval: expectedFinalApproval,
    });
    return response.data;
  }

  async rejectToolAudit(auditId: string, note?: string): Promise<ToolAudit> {
    const response = await this.client.post(`/api/v1/audit/tools/${auditId}/reject`, { note });
    return response.data;
  }

  async runToolAudit(auditId: string): Promise<ToolAudit> {
    const response = await this.client.post(`/api/v1/audit/tools/${auditId}/run`);
    return response.data;
  }

  // LLM usage (tokens/latency)
  async getLLMUsageSummary(params?: {
    provider?: string;
    model?: string;
    task_type?: string;
    user_id?: string;
    date_from?: string;
    date_to?: string;
  }): Promise<LLMUsageSummaryResponse> {
    const response = await this.client.get('/api/v1/usage/llm/summary', { params });
    return response.data;
  }

  async listLLMUsageEvents(params?: {
    provider?: string;
    model?: string;
    task_type?: string;
    user_id?: string;
    date_from?: string;
    date_to?: string;
    page?: number;
    page_size?: number;
  }): Promise<{ items: LLMUsageEvent[]; total: number; page: number; page_size: number; total_pages: number }>{
    const response = await this.client.get('/api/v1/usage/llm/events', { params });
    return response.data;
  }

  async getLLMRoutingSummary(params?: {
    provider?: string;
    model?: string;
    task_type?: string;
    user_id?: string;
    date_from?: string;
    date_to?: string;
    limit?: number;
    include_unrouted?: boolean;
  }): Promise<LLMRoutingSummaryResponse> {
    const response = await this.client.get('/api/v1/usage/llm/routing/summary', { params });
    return response.data;
  }


  async getLLMRoutingExperimentRecommendation(params: {
    experiment_id: string;
    agent_id?: string;
    user_id?: string;
    date_from?: string;
    date_to?: string;
    limit?: number;
  }): Promise<LLMRoutingExperimentRecommendationResponse> {
    const response = await this.client.get('/api/v1/usage/llm/routing/experiments/recommendation', { params });
    return response.data;
  }


  async listLLMRoutingExperiments(params?: {
    enabled_only?: boolean;
    include_system?: boolean;
    search?: string;
  }): Promise<LLMRoutingExperimentListResponse> {
    const response = await this.client.get('/api/v1/usage/llm/routing/experiments', { params });
    return response.data;
  }


  async getKGChunk(
    chunkId: string,
    evidence?: string
  ): Promise<{ id: string; document_id: string; document_title?: string; chunk_index: number; content: string; match_start?: number | null; match_end?: number | null }> {
    const response = await this.client.get(`/api/v1/kg/chunk/${chunkId}`, { params: evidence ? { evidence } : undefined });
    return response.data;
  }

  async getKGMentions(
    entityId: string,
    limit: number = 25,
    offset: number = 0
  ): Promise<{ items: Array<{ id: string; entity_id: string; document_id: string; document_title?: string; chunk_id?: string | null; text: string; sentence?: string | null; start_pos?: number | null; end_pos?: number | null; created_at?: string | null }>; total: number; limit: number; offset: number }> {
    const response = await this.client.get(`/api/v1/kg/entity/${entityId}/mentions`, { params: { limit, offset } });
    return response.data;
  }

  // Knowledge Graph Relationship CRUD
  async listKGRelationTypes(): Promise<{ types: string[] }> {
    const response = await this.client.get('/api/v1/kg/relation-types');
    return response.data;
  }

  async getKGTypes(): Promise<{ entity_types: string[]; relation_types: string[] }> {
    const response = await this.client.get('/api/v1/kg/types');
    return response.data;
  }

  async resolveKGTypes(payload: {
    query: string;
    entity_types: string[];
    relation_types: string[];
  }): Promise<{ entity_types: string[] | null; relation_types: string[] | null }> {
    const response = await this.client.post('/api/v1/kg/resolve-types', payload);
    return response.data;
  }

  async getKGRelationship(relId: string): Promise<KGRelationshipDetail> {
    const response = await this.client.get(`/api/v1/kg/relationship/${relId}`);
    return response.data;
  }

  async createKGRelationship(data: KGRelationshipCreate): Promise<KGRelationshipDetail> {
    const response = await this.client.post('/api/v1/kg/relationship', data);
    return response.data;
  }

  async updateKGRelationship(relId: string, data: KGRelationshipUpdate): Promise<KGRelationshipDetail> {
    const response = await this.client.patch(`/api/v1/kg/relationship/${relId}`, data);
    return response.data;
  }

  async deleteKGRelationship(relId: string, confirm: boolean = false): Promise<{ message: string; deleted?: any; relationship?: any }> {
    const response = await this.client.delete(`/api/v1/kg/relationship/${relId}`, { params: { confirm } });
    return response.data;
  }

  async getDocumentDownloadUrl(documentId: string, useProxy: boolean = true, useVideoStreamer: boolean = false): Promise<string> {
    // Use video streamer for video/audio files
    if (useVideoStreamer) {
      // 1) Prefer explicit env override
      const envVideoBase = (runtimeEnv.REACT_APP_VIDEO_STREAM_URL || '').replace(/\/$/, '');
      if (envVideoBase) {
        const url = envVideoBase.match(/\/stream$/)
          ? `${envVideoBase}/${documentId}`
          : envVideoBase.match(/\/video$/)
            ? `${envVideoBase}/${documentId}`
            : `${envVideoBase}/video/${documentId}`;
        console.log('Video streamer URL (env):', url, 'for document:', documentId);
        return url;
      }

      // 2) Derive from known base URLs
      let baseUrl = this.client.defaults.baseURL || API_BASE_URL;
      baseUrl = baseUrl.replace(/\/$/, '');
      if (baseUrl.endsWith('/api')) baseUrl = baseUrl.slice(0, -4);

      // If the API and the page share an origin, one reverse proxy serves both
      // and its /video route is there to be used. This used to test the URL for
      // port 3000, which tied video routing to one particular host port -- it
      // stopped matching the moment the stack moved to :23000 (the "3000" in
      // "23000" has no ":" or "/" before it), and it never told nginx apart
      // from the CRA dev server, which listens on 3000 and proxies nothing.
      const pageOrigin =
        typeof window !== 'undefined' && window.location?.origin
          ? window.location.origin.replace(/\/$/, '')
          : '';
      if (pageOrigin && (baseUrl === '' || baseUrl === pageOrigin)) {
        const url = `${pageOrigin}/video/${documentId}`;
        console.log('Video streamer URL (same-origin proxy):', url, 'for document:', documentId);
        return url;
      }

      // 4) Fallback to direct video-streamer (dev without nginx)
      const fallback = `http://localhost:28080/stream/${documentId}`;
      console.log('Video streamer URL (fallback direct):', fallback, 'for document:', documentId);
      return fallback;
    }
    
    if (useProxy) {
      // Return the direct download URL (backend will stream the file)
      // The URL will be used with an anchor tag, and auth token will be added via Authorization header
      // or query parameter if needed
      const baseUrl = this.client.defaults.baseURL || API_BASE_URL;
      return `${baseUrl}/api/v1/documents/${documentId}/download?use_proxy=true`;
    } else {
      // Legacy mode: get presigned URL
      const response = await this.client.get(`/api/v1/documents/${documentId}/download?use_proxy=false`);
      return response.data.download_url;
    }
  }

  async downloadDocument(documentId: string, useProxy: boolean = true): Promise<{ blob: Blob; filename: string }> {
    // Download document as blob with authentication
    const response = await this.client.get(
      `/api/v1/documents/${documentId}/download?use_proxy=${useProxy}`,
      {
        responseType: 'blob', // Important: tell axios to handle as blob
      }
    );

    // Get filename from Content-Disposition header
    const contentDisposition = response.headers['content-disposition'] || response.headers['Content-Disposition'];
    let filename = `document_${documentId}`;
    if (contentDisposition) {
      const filenameMatch = contentDisposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
      if (filenameMatch && filenameMatch[1]) {
        filename = filenameMatch[1].replace(/['"]/g, '');
      }
    }

    return {
      blob: response.data,
      filename,
    };
  }

  async uploadDocument(
    file: File,
    title?: string,
    tags?: string[]
  ): Promise<{ message: string; document_id: string }> {
    const formData = new FormData();
    formData.append('file', file);
    if (title) formData.append('title', title);
    if (tags) formData.append('tags', tags.join(','));

    const response = await this.client.post('/api/v1/documents/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  }

  async uploadDocumentWithProgress(
    file: File,
    title?: string,
    tags?: string[],
    onProgress?: (progress: number) => void,
    onStatusChange?: (status: string) => void,
    onBytesProgress?: (uploaded: number, total: number) => void
  ): Promise<{ message: string; document_id: string }> {
    // For large files (especially videos), use chunked upload
    const LARGE_FILE_THRESHOLD = 50 * 1024 * 1024; // 50MB
    if (file.size > LARGE_FILE_THRESHOLD) {
      return this.uploadDocumentChunked(file, title, tags, onProgress, onStatusChange);
    }
    
    // For smaller files, use regular upload with progress
    const formData = new FormData();
    formData.append('file', file);
    if (title) formData.append('title', title);
    if (tags) formData.append('tags', tags.join(','));

    const response = await this.client.post('/api/v1/documents/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (progressEvent) => {
        if (progressEvent.total && onProgress) {
          const percentCompleted = Math.round(
            (progressEvent.loaded * 100) / progressEvent.total
          );
          onProgress(percentCompleted);
        }
        if (progressEvent.total && onBytesProgress) {
          onBytesProgress(progressEvent.loaded, progressEvent.total);
        }
      },
    });
    return response.data;
  }

  /**
   * Chunked upload for large files with resume capability
   */
  async uploadDocumentChunked(
    file: File,
    title?: string,
    tags?: string[],
    onProgress?: (progress: number) => void,
    onStatusChange?: (status: string) => void,
    onBytesProgress?: (uploaded: number, total: number) => void
  ): Promise<{ message: string; document_id: string }> {
    const CHUNK_SIZE = 5 * 1024 * 1024; // 5MB chunks
    const totalChunks = Math.ceil(file.size / CHUNK_SIZE);
    
    // Check for existing upload session
    let sessionId: string | null = null;
    let uploadedChunks: number[] = [];
    
    try {
      // Initialize upload session
      onStatusChange?.('Initializing upload...');
      const initFormData = new FormData();
      
      // Ensure filename is not empty
      const filename = file.name || `upload_${Date.now()}`;
      initFormData.append('filename', filename);
      initFormData.append('file_size', file.size.toString());
      initFormData.append('file_type', file.type || '');
      initFormData.append('content_type', file.type || '');
      if (title) initFormData.append('title', title);
      if (tags) initFormData.append('tags', tags.join(','));
      
      const initResponse = await this.client.post('/api/v1/upload/init', initFormData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      sessionId = initResponse.data.session_id;
      uploadedChunks = initResponse.data.uploaded_chunks || [];

      // Bytes already uploaded (resume)
      const sizeForIndex = (index: number) => index < totalChunks - 1
        ? CHUNK_SIZE
        : file.size - (totalChunks - 1) * CHUNK_SIZE;
      let uploadedSoFar = uploadedChunks.reduce((sum: number, idx: number) => sum + sizeForIndex(idx), 0);
      onBytesProgress?.(uploadedSoFar, file.size);
      
      onStatusChange?.('Uploading chunks...');
      
      // Upload each chunk
      for (let chunkIndex = 0; chunkIndex < totalChunks; chunkIndex++) {
        // Skip if already uploaded
        if (uploadedChunks.includes(chunkIndex)) {
          const progress = ((chunkIndex + 1) / totalChunks) * 100;
          onProgress?.(Math.round(progress));
          uploadedSoFar += sizeForIndex(chunkIndex);
          onBytesProgress?.(uploadedSoFar, file.size);
          continue;
        }
        
        const start = chunkIndex * CHUNK_SIZE;
        const end = Math.min(start + CHUNK_SIZE, file.size);
        const chunk = file.slice(start, end);
        
        const chunkFormData = new FormData();
        chunkFormData.append('chunk_number', chunkIndex.toString());
        chunkFormData.append('chunk', chunk, file.name);
        const uploadedBeforeChunk = uploadedSoFar;
        
        try {
          await this.client.post(`/api/v1/upload/${sessionId}/chunk`, chunkFormData, {
            headers: {
              'Content-Type': 'multipart/form-data',
            },
            onUploadProgress: (progressEvent) => {
              if (progressEvent.total) {
                // Progress for this chunk
                const chunkProgress = (progressEvent.loaded / progressEvent.total) * 100;
                // Overall progress
                const overallProgress = ((chunkIndex + chunkProgress / 100) / totalChunks) * 100;
                onProgress?.(Math.round(overallProgress));
                onBytesProgress?.(uploadedBeforeChunk + progressEvent.loaded, file.size);
              }
            },
          });
          
          uploadedChunks.push(chunkIndex);
          uploadedSoFar += (end - start);
          onBytesProgress?.(uploadedSoFar, file.size);
        } catch (error: any) {
          // If chunk upload fails, we can resume later
          console.error(`Failed to upload chunk ${chunkIndex}:`, error);
          throw new Error(`Failed to upload chunk ${chunkIndex}: ${error.message}`);
        }
      }
      
      // Complete upload
      onStatusChange?.('Finalizing upload...');
      const completeResponse = await this.client.post(`/api/v1/upload/${sessionId}/complete`);
      
      onStatusChange?.('Upload complete!');
      onProgress?.(100);
      onBytesProgress?.(file.size, file.size);
      
      return {
        message: completeResponse.data.message,
        document_id: completeResponse.data.document_id,
      };
    } catch (error: any) {
      console.error('Chunked upload error:', error);
      throw error;
    }
  }

  /**
   * Get upload session status (for resume)
   */
  async getUploadStatus(sessionId: string): Promise<{
    session_id: string;
    filename: string;
    file_size: number;
    total_chunks: number;
    uploaded_chunks: number[];
    uploaded_bytes: number;
    progress: number;
    status: string;
    can_resume: boolean;
  }> {
    const response = await this.client.get(`/api/v1/upload/${sessionId}/status`);
    return response.data;
  }

  async deleteDocument(documentId: string): Promise<void> {
    await this.client.delete(`/api/v1/documents/${documentId}`);
  }

  async reprocessDocument(documentId: string): Promise<void> {
    await this.client.post(`/api/v1/documents/reprocess/${documentId}`);
  }

  async transcribeDocument(documentId: string): Promise<{ message: string }> {
    const response = await this.client.post(`/api/v1/documents/${documentId}/transcribe`);
    return response.data;
  }

  // Document sources endpoints
  async getDocumentSources(): Promise<DocumentSource[]> {
    const response = await this.client.get('/api/v1/documents/sources/');
    return response.data;
  }

  async getActiveGitSources(): Promise<ActiveGitSource[]> {
    const response = await this.client.get('/api/v1/documents/sources/git-active');
    return response.data;
  }

  async searchGitDocumentSources(params?: { q?: string; limit?: number }): Promise<DocumentSource[]> {
    const searchParams = new URLSearchParams();
    if (params?.q) searchParams.set('q', params.q);
    if (typeof params?.limit === 'number') searchParams.set('limit', String(params.limit));
    const qs = searchParams.toString();
    const response = await this.client.get(`/api/v1/documents/sources/git-search${qs ? `?${qs}` : ''}`);
    return response.data;
  }

  async attachPresentationAudio(
    documentId: string,
    file: File,
    language?: string
  ): Promise<{
    audio_url: string;
    alignment: any[];
    duration?: number;
    audio_track: any;
    transcript_document_id?: string;
  }> {
    const formData = new FormData();
    formData.append('audio', file);
    if (language) {
      formData.append('language', language);
    }
    const response = await this.client.post(
      `/api/v1/documents/${documentId}/presentation/audio`,
      formData,
      {
        headers: { 'Content-Type': 'multipart/form-data' },
      }
    );
    return response.data;
  }

  async getPresentationAudio(documentId: string): Promise<{
    audio_url: string;
    alignment: any[];
    duration?: number;
    transcript_document_id?: string;
    file_name?: string;
    content_type?: string;
  }> {
    const response = await this.client.get(`/api/v1/documents/${documentId}/presentation/audio`);
    return response.data;
  }

  async getGitBranches(sourceId: string, repository: string): Promise<GitBranch[]> {
    const response = await this.client.get(`/api/v1/git/sources/${sourceId}/branches`, {
      params: { repository },
    });
    return response.data;
  }

  async startGitComparison(
    sourceId: string,
    payload: { repository: string; base_branch: string; compare_branch: string; include_files?: boolean; explain?: boolean }
  ): Promise<GitCompareJob> {
    const response = await this.client.post(`/api/v1/git/sources/${sourceId}/compare`, payload);
    return response.data;
  }

  async getGitComparisonJobs(sourceId?: string): Promise<GitCompareJob[]> {
    const response = await this.client.get('/api/v1/git/compare/', {
      params: sourceId ? { source_id: sourceId } : undefined,
    });
    return response.data;
  }

  async getGitComparisonJob(jobId: string): Promise<GitCompareJob> {
    const response = await this.client.get(`/api/v1/git/compare/${jobId}`);
    return response.data;
  }

  async cancelGitComparisonJob(jobId: string): Promise<{ message: string; task_id?: string }> {
    const response = await this.client.post(`/api/v1/git/compare/${jobId}/cancel`);
    return response.data;
  }

  async createDocumentSource(sourceData: {
    name: string;
    source_type: string;
    config: any;
  }): Promise<DocumentSource> {
    const response = await this.client.post('/api/v1/documents/sources/', sourceData);
    return response.data;
  }

  async updateDocumentSource(
    sourceId: string,
    sourceData: {
      name: string;
      source_type: string;
      config: any;
    }
  ): Promise<DocumentSource> {
    const response = await this.client.put(
      `/api/v1/documents/sources/${sourceId}`,
      sourceData
    );
    return response.data;
  }

  async deleteDocumentSource(sourceId: string): Promise<void> {
    await this.client.delete(`/api/v1/documents/sources/${sourceId}`);
  }

  async syncDocumentSource(sourceId: string): Promise<void> {
    await this.client.post(`/api/v1/documents/sources/${sourceId}/sync`);
  }

  async requestGitRepository(payload: GitRepoRequestPayload): Promise<DocumentSource> {
    const response = await this.client.post('/api/v1/documents/sources/git-repo', payload);
    return response.data;
  }

  async requestArxivSource(payload: ArxivRequestPayload): Promise<DocumentSource> {
    const response = await this.client.post('/api/v1/documents/sources/arxiv', payload);
    return response.data;
  }

  async deleteRepoDocuments(sourceId: string): Promise<{ deleted: number; message: string }> {
    const response = await this.client.delete(`/api/v1/documents/sources/${sourceId}/documents`);
    return response.data;
  }

  async cancelUserSource(sourceId: string): Promise<{ message: string; task_id?: string }> {
    const response = await this.client.post(`/api/v1/documents/sources/${sourceId}/cancel`);
    return response.data;
  }

  // Admin endpoints
  async getSystemHealth(): Promise<SystemHealth> {
    const response = await this.client.get('/api/v1/admin/health');
    return response.data;
  }

  // Non-admin system health (for degraded-mode banner)
  async getSystemHealthStatus(): Promise<SystemHealth> {
    const response = await this.client.get('/api/v1/system/health');
    return response.data;
  }

  async getUnsafeExecAvailability(): Promise<UnsafeExecStatusResponse> {
    const response = await this.client.get('/api/v1/system/unsafe-exec/status');
    return response.data;
  }

  async getSystemStats(): Promise<SystemStats> {
    const response = await this.client.get('/api/v1/admin/stats');
    return response.data;
  }

  async getAdminIngestionStatus(): Promise<AdminIngestionStatus> {
    const response = await this.client.get('/api/v1/admin/ingestion/status');
    return response.data;
  }

  async getSourcesNextRun(): Promise<{ items: Array<{ source_id: string; next_run: string | null }>; count: number }>{
    const response = await this.client.get('/api/v1/admin/sources/next-run');
    return response.data;
  }

  async validateCron(cron: string): Promise<{ valid: boolean; next_run?: string; error?: string }>{
    const response = await this.client.post('/api/v1/admin/validate-cron', cron, {
      headers: { 'Content-Type': 'text/plain' },
    });
    return response.data;
  }

  async getSourceSyncLogs(sourceId: string, limit: number = 20, offset: number = 0): Promise<{ items: any[] }>{
    const response = await this.client.get(`/api/v1/admin/sources/${sourceId}/sync-logs`, { params: { limit, offset } });
    return response.data;
  }

  async exportSourceSyncLogsCSV(sourceId: string, limit: number = 1000, offset: number = 0): Promise<Blob> {
    const response = await this.client.get(`/api/v1/admin/sources/${sourceId}/sync-logs.csv`, {
      params: { limit, offset },
      responseType: 'blob',
    });
    return response.data as Blob;
  }

  async getFeatureFlags(): Promise<{ knowledge_graph_enabled: boolean; summarization_enabled: boolean; auto_summarize_on_process: boolean }>{
    const response = await this.client.get('/api/v1/admin/flags');
    return response.data;
  }

  async updateFeatureFlags(flags: Partial<{ knowledge_graph_enabled: boolean; summarization_enabled: boolean; auto_summarize_on_process: boolean }>): Promise<{ updated: Record<string, boolean> }>{
    const response = await this.client.post('/api/v1/admin/flags', flags);
    return response.data;
  }

  async getUnsafeExecStatus(): Promise<any> {
    const response = await this.client.get('/api/v1/admin/unsafe-exec/status');
    return response.data;
  }

  async updateUnsafeExecConfig(payload: { enabled?: boolean; backend?: 'subprocess' | 'docker'; docker_image?: string }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/unsafe-exec/config', payload);
    return response.data;
  }

  async pullUnsafeExecDockerImage(payload?: { image?: string }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/unsafe-exec/docker-pull', payload || {});
    return response.data;
  }

  async checkUnsafeExecDockerSandbox(payload?: { image?: string }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/unsafe-exec/docker-check', payload || {});
    return response.data;
  }

  async getWhisperStatus(): Promise<{
    transcription_available: boolean;
    selected_model_size: string;
    selected_device: string;
    available_model_sizes: string[];
    available_devices: string[];
    cache_dir: string;
    models: Array<{ name: string; downloaded: boolean; files?: string[]; total_bytes?: number }>;
    runtime_override?: { model_size?: string | null; device?: string | null };
    service_initialized?: boolean;
    loaded_model_size?: string | null;
    loaded_device?: string | null;
  }> {
    const response = await this.client.get('/api/v1/admin/whisper/status');
    return response.data;
  }

  async updateWhisperConfig(payload: { model_size?: string; device?: 'auto' | 'cpu' | 'cuda'; reinitialize?: boolean }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/whisper/config', payload);
    return response.data;
  }

  async downloadWhisperModel(payload?: { model_size?: string; device?: 'auto' | 'cpu' | 'cuda' }): Promise<any> {
    const response = await this.client.post('/api/v1/admin/whisper/download', payload || {});
    return response.data;
  }

  async startWhisperDownload(payload?: { model_size?: string; device?: 'auto' | 'cpu' | 'cuda' }): Promise<{ task_id: string; status: string }> {
    const response = await this.client.post('/api/v1/admin/whisper/download/start', payload || {});
    return response.data;
  }

  async getWhisperDownloadStatus(taskId: string): Promise<any> {
    const response = await this.client.get(`/api/v1/admin/whisper/download/${encodeURIComponent(String(taskId))}`);
    return response.data;
  }

  async startOllamaPull(modelName: string): Promise<{ task_id: string; status: string }> {
    const response = await this.client.post('/api/v1/admin/llm/ollama-pull/start', { model_name: modelName });
    return response.data;
  }

  async getOllamaPullStatus(taskId: string): Promise<any> {
    const response = await this.client.get(`/api/v1/admin/llm/ollama-pull/${encodeURIComponent(String(taskId))}`);
    return response.data;
  }

  async triggerFullSync(): Promise<{ task_id: string; message: string; status: string }> {
    const response = await this.client.post('/api/v1/admin/sync/all');
    return response.data;
  }

  async triggerSourceSync(sourceId: string, options?: { forceFull?: boolean }): Promise<{ task_id: string; message: string; status: string }> {
    const response = await this.client.post(`/api/v1/admin/sync/source/${sourceId}`, null, {
      params: options?.forceFull ? { force_full: true } : undefined,
    });
    return response.data;
  }

  async getTaskStatus(): Promise<any> {
    const response = await this.client.get('/api/v1/admin/tasks/status');
    return response.data;
  }

  async getSystemLogs(lines: number = 100): Promise<{ logs: string[]; total_lines: number; returned_lines: number }> {
    const response = await this.client.get('/api/v1/admin/logs', {
      params: { lines },
    });
    return response.data;
  }

  async resetVectorStore(): Promise<void> {
    await this.client.post('/api/v1/admin/vector-store/reset');
  }

  

  // Memory endpoints
  async searchMemories(params: {
    query: string;
    memory_types?: string[];
    tags?: string[];
    min_importance?: number;
    limit?: number;
  }): Promise<Memory[]> {
    const response = await this.client.post('/api/v1/memory/search', params);
    return response.data;
  }

  async getMemories(params?: {
    session_id?: string;
    memory_types?: string;
    limit?: number;
  }): Promise<Memory[]> {
    const response = await this.client.get('/api/v1/memory/', { params });
    return response.data;
  }

  async getMemory(memoryId: string): Promise<Memory> {
    const response = await this.client.get(`/api/v1/memory/${memoryId}`);
    return response.data;
  }

  async createMemory(memoryData: {
    memory_type: string;
    content: string;
    importance_score?: number;
    context?: any;
    tags?: string[];
    session_id?: string;
  }): Promise<Memory> {
    const response = await this.client.post('/api/v1/memory/', memoryData);
    return response.data;
  }

  async updateMemory(memoryId: string, memoryData: {
    content?: string;
    importance_score?: number;
    context?: any;
    tags?: string[];
    is_active?: boolean;
  }): Promise<Memory> {
    const response = await this.client.put(`/api/v1/memory/${memoryId}`, memoryData);
    return response.data;
  }

  async deleteMemory(memoryId: string): Promise<void> {
    await this.client.delete(`/api/v1/memory/${memoryId}`);
  }

  async extractMemoriesFromSession(sessionId: string): Promise<{ message: string; memories: Memory[] }> {
    const response = await this.client.post(`/api/v1/memory/extract/${sessionId}`);
    return response.data;
  }

  async getMemoryStats(): Promise<MemoryStats> {
    const response = await this.client.get('/api/v1/memory/stats/overview');
    return response.data;
  }

  async getMemoryPreferences(): Promise<any> {
    const response = await this.client.get('/api/v1/memory/preferences');
    return response.data;
  }

  async updateMemoryPreferences(updates: Record<string, any>): Promise<any> {
    const response = await this.client.put('/api/v1/memory/preferences', updates);
    return response.data;
  }

  async getMemorySummary(params: {
    session_id?: string;
    time_range_days?: number;
    include_types?: string[];
  }): Promise<MemorySummary> {
    const response = await this.client.post('/api/v1/memory/summary', params);
    return response.data;
  }

  // Template filling endpoints
  async createTemplateFillJob(
    templateFile: File,
    sourceDocumentIds: string[]
  ): Promise<TemplateJob> {
    const formData = new FormData();
    formData.append('template', templateFile);
    formData.append('source_document_ids', sourceDocumentIds.join(','));

    const response = await this.client.post('/api/v1/templates/fill', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  }

  async getTemplateJob(jobId: string): Promise<TemplateJob> {
    const response = await this.client.get(`/api/v1/templates/${jobId}`);
    return response.data;
  }

  async listTemplateJobs(params?: {
    skip?: number;
    limit?: number;
    status?: string;
  }): Promise<TemplateJobListResponse> {
    const response = await this.client.get('/api/v1/templates/', { params });
    return response.data;
  }

  async deleteTemplateJob(jobId: string): Promise<void> {
    await this.client.delete(`/api/v1/templates/${jobId}`);
  }

  async downloadFilledTemplate(jobId: string): Promise<{ blob: Blob; filename: string }> {
    const response = await this.client.get(
      `/api/v1/templates/${jobId}/download`,
      {
        responseType: 'blob',
        maxRedirects: 0,
        validateStatus: (status) => status >= 200 && status < 400,
      }
    );

    // Handle redirect - get the URL and fetch from there
    if (response.status === 307 || response.status === 302) {
      const redirectUrl = response.headers['location'];
      if (redirectUrl) {
        const redirectResponse = await fetch(redirectUrl);
        const blob = await redirectResponse.blob();
        return { blob, filename: `filled_template.docx` };
      }
    }

    // Get filename from Content-Disposition header
    const contentDisposition = response.headers['content-disposition'];
    let filename = `filled_template_${jobId}.docx`;
    if (contentDisposition) {
      const filenameMatch = contentDisposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
      if (filenameMatch && filenameMatch[1]) {
        filename = filenameMatch[1].replace(/['"]/g, '');
      }
    }

    return {
      blob: response.data,
      filename,
    };
  }

  // WebSocket connection for template progress
  createTemplateProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/templates/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating template progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // WebSocket connection for chat
  createWebSocket(sessionId: string): WebSocket {
    // Get token from localStorage
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    
    // Use current window origin to avoid mixed content issues
    // This ensures WebSocket URL matches the page origin (http://127.0.0.1:23000 or http://localhost:23000)
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host; // Includes port (e.g., "127.0.0.1:23000" or "localhost:23000")
    const wsUrl = `${protocol}//${host}/api/v1/chat/sessions/${sessionId}/ws?token=${encodeURIComponent(token)}`;
    
    console.log('Creating WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // WebSocket connection for transcription progress
  createTranscriptionProgressWebSocket(documentId: string): WebSocket {
    // Get token from localStorage
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    
    // Use current window origin to avoid mixed content issues
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/documents/${documentId}/transcription-progress?token=${encodeURIComponent(token)}`;
    
    console.log('Creating transcription progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // WebSocket connection for summarization progress
  createSummarizationProgressWebSocket(documentId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/documents/${documentId}/summarization-progress?token=${encodeURIComponent(token)}`;
    console.log('Creating summarization progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // WebSocket connection for ingestion (source) progress
  createIngestionProgressWebSocket(sourceId: string, options?: { admin?: boolean }): WebSocket {
    const useAdminEndpoint = options?.admin ?? true;
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const basePath = useAdminEndpoint
      ? `/api/v1/admin/sources/${sourceId}/ingestion-progress`
      : `/api/v1/documents/sources/${sourceId}/ingestion-progress`;
    const wsUrl = `${protocol}//${host}${basePath}?token=${encodeURIComponent(token)}`;
    console.log('Creating ingestion progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  createUrlIngestProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/documents/ingest-url/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating URL ingest progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  async cancelUrlIngest(jobId: string): Promise<{ message: string; job_id: string }> {
    const response = await this.client.post(`/api/v1/documents/ingest-url/${jobId}/cancel`);
    return response.data;
  }

  async clearSourceError(sourceId: string): Promise<{ message: string }> {
    const response = await this.client.post(`/api/v1/admin/sources/${sourceId}/clear-error`);
    return response.data;
  }

  async dryRunSource(sourceId: string, overrides?: any): Promise<{ success: boolean; total?: number; estimated_existing?: number; estimated_new?: number; sample?: any[]; error?: string; mode?: string; by_type?: Record<string, number> }>{
    const response = await this.client.post(`/api/v1/admin/sources/${sourceId}/dry-run`, overrides || {});
    return response.data;
  }

  async cancelSourceSync(sourceId: string): Promise<{ message: string; task_id?: string }>{
    const response = await this.client.post(`/api/v1/admin/sources/${sourceId}/cancel`);
    return response.data;
  }

  // DOCX Editor endpoints
  async getDocumentForEditing(documentId: string): Promise<{
    html_content: string;
    document_title: string;
    document_id: string;
    version: string;
    editable: boolean;
    warnings?: string[];
  }> {
    const response = await this.client.get(`/api/v1/documents/${documentId}/edit`);
    return response.data;
  }

  async saveDocumentEdits(
    documentId: string,
    content: {
      html_content: string;
      version: string;
      create_backup?: boolean;
    }
  ): Promise<{
    success: boolean;
    document_id: string;
    new_version: string;
    message: string;
    backup_path?: string;
  }> {
    const response = await this.client.put(`/api/v1/documents/${documentId}/edit`, content);
    return response.data;
  }

  // Workflow schema endpoints
  async getBuiltinToolSchemas(): Promise<{
    tools: Array<{
      name: string;
      description: string;
      parameters: Record<string, any>;
      parameter_list: Array<{
        name: string;
        type: string;
        description?: string;
        required: boolean;
        default?: any;
        enum?: string[];
      }>;
      tool_type: 'builtin' | 'custom';
    }>;
  }> {
    const response = await this.client.get('/api/v1/workflows/tools/builtin');
    return response.data;
  }

  async getBuiltinToolSchema(toolName: string): Promise<{
    name: string;
    description: string;
    parameters: Record<string, any>;
    parameter_list: Array<{
      name: string;
      type: string;
      description?: string;
      required: boolean;
      default?: any;
      enum?: string[];
    }>;
    tool_type: 'builtin' | 'custom';
  }> {
    const response = await this.client.get(`/api/v1/workflows/tools/builtin/${toolName}`);
    return response.data;
  }

  async getWorkflowContextSchema(workflowId: string): Promise<{
    nodes: Record<string, Array<{
      path: string;
      type: string;
      from_node: string;
      description?: string;
    }>>;
  }> {
    const response = await this.client.get(`/api/v1/workflows/${workflowId}/context-schema`);
    return response.data;
  }

  async validateWorkflow(workflowId: string): Promise<{
    valid: boolean;
    issues: Array<{
      severity: 'error' | 'warning' | 'info';
      node_id?: string;
      field?: string;
      message: string;
    }>;
  }> {
    const response = await this.client.post(`/api/v1/workflows/${workflowId}/validate`);
    return response.data;
  }

  async getWorkflow(workflowId: string): Promise<{
    id: string;
    name: string;
    description?: string;
    is_active: boolean;
    trigger_config?: Record<string, any>;
    nodes: Array<any>;
    edges: Array<any>;
    created_at: string;
    updated_at: string;
  }> {
    const response = await this.client.get(`/api/v1/workflows/${workflowId}`);
    return response.data;
  }

  async listWorkflowExecutions(workflowId: string, params: { limit: number; offset: number }): Promise<components['schemas']['WorkflowExecutionListResponse']> {
    const response = await this.client.get(`/api/v1/workflows/${encodeURIComponent(workflowId)}/executions`, { params });
    return response.data;
  }

  async getWorkflowsForSelection(excludeId?: string): Promise<Array<{
    id: string;
    name: string;
    description?: string;
    is_active: boolean;
  }>> {
    const params = excludeId ? { exclude_id: excludeId } : {};
    const response = await this.client.get('/api/v1/workflows/list-for-selection', { params });
    return response.data;
  }

  async synthesizeWorkflow(payload: {
    description: string;
    name?: string;
    is_active?: boolean;
    trigger_config?: Record<string, any>;
    synthesize_custom_tools?: boolean;
    preferred_tool_type?: 'webhook' | 'transform' | 'python' | 'llm_prompt' | 'docker_container';
    expose_workflow_as_tool?: boolean;
    workflow_tool_name?: string;
  }): Promise<{
    workflow: {
      name: string;
      description?: string;
      is_active: boolean;
      trigger_config?: Record<string, any>;
      nodes: Array<{
        node_id: string;
        node_type: 'start' | 'end' | 'tool' | 'condition' | 'parallel' | 'loop' | 'wait';
        tool_id?: string | null;
        builtin_tool?: string | null;
        config: Record<string, any>;
        position_x: number;
        position_y: number;
      }>;
      edges: Array<{
        source_node_id: string;
        target_node_id: string;
        source_handle?: string | null;
        condition?: Record<string, any> | null;
      }>;
    };
    warnings: string[];
    custom_tools?: Array<{
      name: string;
      description?: string;
      tool_type: 'webhook' | 'transform' | 'python' | 'llm_prompt' | 'docker_container' | 'workflow_runner';
      parameters_schema: Record<string, any>;
      config: Record<string, any>;
      is_enabled: boolean;
    }>;
    workflow_tool?: {
      name: string;
      description?: string;
      tool_type: 'workflow_runner';
      parameters_schema: Record<string, any>;
      config: Record<string, any>;
      is_enabled: boolean;
    } | null;
  }> {
    const response = await this.client.post('/api/v1/workflows/synthesize', payload);
    return response.data;
  }

  // Presentation generation endpoints
  async createPresentation(data: {
    title: string;
    topic: string;
    source_document_ids?: string[];
    slide_count?: number;
    style?: PresentationStyle;
    include_diagrams?: boolean;
    template_id?: string;
    custom_theme?: ThemeConfig;
  }): Promise<PresentationJob> {
    const response = await this.client.post('/api/v1/presentations', data);
    return response.data;
  }

  async listPresentations(params?: {
    limit?: number;
    offset?: number;
    status_filter?: string;
  }): Promise<PresentationJob[]> {
    const response = await this.client.get('/api/v1/presentations', { params });
    return response.data;
  }

  async getPresentationJob(jobId: string): Promise<PresentationJob> {
    const response = await this.client.get(`/api/v1/presentations/${jobId}`);
    return response.data;
  }

  async downloadPresentation(jobId: string): Promise<void> {
    // Open the download URL directly in the browser
    // The backend will redirect to a presigned MinIO URL
    const token = localStorage.getItem('access_token');
    const baseUrl = this.client.defaults.baseURL || API_BASE_URL;
    const url = `${baseUrl}/api/v1/presentations/${jobId}/download`;

    // Use fetch with auth header and handle redirect
    const response = await fetch(url, {
      headers: {
        'Authorization': `Bearer ${token}`,
      },
      redirect: 'follow',
    });

    if (response.ok) {
      const blob = await response.blob();
      const contentDisposition = response.headers.get('content-disposition');
      let filename = `presentation_${jobId}.pptx`;
      if (contentDisposition) {
        const filenameMatch = contentDisposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
        if (filenameMatch && filenameMatch[1]) {
          filename = filenameMatch[1].replace(/['"]/g, '');
        }
      }

      // Trigger download
      const downloadUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(downloadUrl);
    } else {
      throw new Error(`Download failed: ${response.statusText}`);
    }
  }

  async deletePresentation(jobId: string): Promise<void> {
    await this.client.delete(`/api/v1/presentations/${jobId}`);
  }

  async cancelPresentation(jobId: string): Promise<PresentationJob> {
    const response = await this.client.post(`/api/v1/presentations/${jobId}/cancel`);
    return response.data;
  }

  // WebSocket connection for presentation progress
  createPresentationProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/presentations/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating presentation progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // Presentation Template endpoints
  async listPresentationTemplates(): Promise<PresentationTemplate[]> {
    const response = await this.client.get('/api/v1/presentations/templates');
    return response.data;
  }

  async getPresentationTemplate(templateId: string): Promise<PresentationTemplate> {
    const response = await this.client.get(`/api/v1/presentations/templates/${templateId}`);
    return response.data;
  }

  async createPresentationTemplate(data: {
    name: string;
    description?: string;
    template_type?: 'theme' | 'pptx';
    theme_config?: ThemeConfig;
    is_public?: boolean;
  }): Promise<PresentationTemplate> {
    const response = await this.client.post('/api/v1/presentations/templates', data);
    return response.data;
  }

  async updatePresentationTemplate(
    templateId: string,
    data: {
      name?: string;
      description?: string;
      theme_config?: ThemeConfig;
      is_public?: boolean;
      is_active?: boolean;
    }
  ): Promise<PresentationTemplate> {
    const response = await this.client.put(`/api/v1/presentations/templates/${templateId}`, data);
    return response.data;
  }

  async deletePresentationTemplate(templateId: string): Promise<void> {
    await this.client.delete(`/api/v1/presentations/templates/${templateId}`);
  }

  async uploadPresentationTemplate(
    file: File,
    name: string,
    description?: string,
    isPublic?: boolean,
    onProgress?: (progress: number) => void
  ): Promise<PresentationTemplate> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', name);
    if (description) formData.append('description', description);
    formData.append('is_public', String(isPublic ?? false));

    const response = await this.client.post(
      '/api/v1/presentations/templates/upload',
      formData,
      {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (progressEvent) => {
          if (progressEvent.total && onProgress) {
            const percentCompleted = Math.round(
              (progressEvent.loaded * 100) / progressEvent.total
            );
            onProgress(percentCompleted);
          }
        },
      }
    );
    return response.data;
  }

  // ==================== Notification endpoints ====================

  async getNotifications(params?: {
    page?: number;
    page_size?: number;
    unread_only?: boolean;
    notification_types?: string;
  }): Promise<NotificationListResponse> {
    const response = await this.client.get('/api/v1/notifications/', { params });
    return response.data;
  }

  async getUnreadCount(): Promise<{ unread_count: number }> {
    const response = await this.client.get('/api/v1/notifications/unread-count');
    return response.data;
  }

  async markNotificationRead(notificationId: string): Promise<void> {
    await this.client.put(`/api/v1/notifications/${notificationId}/read`);
  }

  async markAllNotificationsRead(): Promise<{ count: number }> {
    const response = await this.client.put('/api/v1/notifications/read-all');
    return response.data;
  }

  async dismissNotification(notificationId: string): Promise<void> {
    await this.client.put(`/api/v1/notifications/${notificationId}/dismiss`);
  }

  async deleteNotification(notificationId: string): Promise<void> {
    await this.client.delete(`/api/v1/notifications/${notificationId}`);
  }

  async getNotificationPreferences(): Promise<NotificationPreferences> {
    const response = await this.client.get('/api/v1/notifications/preferences');
    return response.data;
  }

  async updateNotificationPreferences(
    preferences: NotificationPreferencesUpdate
  ): Promise<NotificationPreferences> {
    const response = await this.client.put('/api/v1/notifications/preferences', preferences);
    return response.data;
  }

  // WebSocket for real-time notifications
  createNotificationsWebSocket(): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/notifications/ws?token=${encodeURIComponent(token)}`;
    console.log('Creating notifications WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // ==================== API Key endpoints ====================

  async createAPIKey(data: APIKeyCreate): Promise<APIKeyCreateResponse> {
    const response = await this.client.post('/api/v1/api-keys/', data);
    return response.data;
  }

  async listAPIKeys(includeRevoked: boolean = false): Promise<APIKeyListResponse> {
    const response = await this.client.get('/api/v1/api-keys/', {
      params: { include_revoked: includeRevoked },
    });
    return response.data;
  }

  async getAPIKey(keyId: string): Promise<APIKey> {
    const response = await this.client.get(`/api/v1/api-keys/${keyId}`);
    return response.data;
  }

  async updateAPIKey(keyId: string, data: APIKeyUpdate): Promise<APIKey> {
    const response = await this.client.patch(`/api/v1/api-keys/${keyId}`, data);
    return response.data;
  }

  async revokeAPIKey(keyId: string): Promise<void> {
    await this.client.delete(`/api/v1/api-keys/${keyId}`);
  }

  async getAPIKeyUsage(keyId: string, days: number = 30): Promise<APIKeyUsageStats> {
    const response = await this.client.get(`/api/v1/api-keys/${keyId}/usage`, {
      params: { days },
    });
    return response.data;
  }

  // ==================== MCP Configuration endpoints ====================

  getMCPEndpoint(): string {
    return new URL('/api/v1/mcp', new URL(API_BASE_URL, window.location.origin)).href;
  }

  async getMCPProfileOptions(): Promise<components['schemas']['MCPProfileOptions']> {
    const response = await this.client.get('/api/v1/mcp-config/profile-options');
    return response.data;
  }

  async listMCPProfileNotes(
    query: string,
    noteId?: string
  ): Promise<components['schemas']['MCPNoteOption'][]> {
    const response = await this.client.get('/api/v1/mcp-config/profile-notes', {
      params: { q: query, note_id: noteId },
    });
    return response.data;
  }

  async createMCPProfile(
    profile: components['schemas']['MCPProfileCreate']
  ): Promise<components['schemas']['MCPProfileCreated']> {
    const response = await this.client.post('/api/v1/mcp-config/profiles', profile);
    return response.data;
  }

  async updateMCPProfile(
    id: string,
    profile: components['schemas']['MCPProfileCreate']
  ): Promise<MCPKeyConfigResponse> {
    const response = await this.client.put(`/api/v1/mcp-config/profiles/${id}`, profile);
    return response.data;
  }

  async rotateMCPProfileKey(
    id: string,
    keyPrefix: string
  ): Promise<components['schemas']['MCPProfileRotated']> {
    const response = await this.client.post(`/api/v1/mcp-config/profiles/${id}/rotate`, {
      key_prefix: keyPrefix,
    });
    return response.data;
  }

  async listMCPTools(): Promise<MCPToolInfo[]> {
    const response = await this.client.get('/api/v1/mcp-config/tools');
    return response.data;
  }

  async getMCPKeyConfig(keyId: string): Promise<MCPKeyConfigResponse> {
    const response = await this.client.get(`/api/v1/mcp-config/keys/${keyId}/config`);
    return response.data;
  }

  async updateMCPKeyConfig(keyId: string, data: MCPKeyConfigUpdate): Promise<MCPKeyConfigResponse> {
    const response = await this.client.patch(`/api/v1/mcp-config/keys/${keyId}/config`, data);
    return response.data;
  }

  async updateMCPToolConfig(
    keyId: string,
    toolName: string,
    data: MCPToolConfigUpdate
  ): Promise<MCPToolConfigResponse> {
    const response = await this.client.put(
      `/api/v1/mcp-config/keys/${keyId}/tools/${toolName}`,
      data
    );
    return response.data;
  }

  async listMCPSourceAccess(keyId: string): Promise<MCPSourceAccessResponse[]> {
    const response = await this.client.get(`/api/v1/mcp-config/keys/${keyId}/sources`);
    return response.data;
  }

  async updateMCPSourceAccess(
    keyId: string,
    sourceId: string,
    data: MCPSourceAccessUpdate
  ): Promise<MCPSourceAccessResponse> {
    const response = await this.client.put(
      `/api/v1/mcp-config/keys/${keyId}/sources/${sourceId}`,
      data
    );
    return response.data;
  }

  async removeMCPSourceAccess(keyId: string, sourceId: string): Promise<void> {
    await this.client.delete(`/api/v1/mcp-config/keys/${keyId}/sources/${sourceId}`);
  }

  // ==================== Repository Report endpoints ====================

  async getRepoReportSections(): Promise<AvailableSectionsResponse> {
    const response = await this.client.get('/api/v1/repo-reports/sections');
    return response.data;
  }

  async createRepoReport(data: RepoReportJobCreate): Promise<RepoReportJob> {
    const response = await this.client.post('/api/v1/repo-reports', data);
    return response.data;
  }

  async listRepoReports(params?: {
    limit?: number;
    offset?: number;
    status_filter?: string;
    output_format?: string;
  }): Promise<RepoReportJobListResponse> {
    const response = await this.client.get('/api/v1/repo-reports', { params });
    return response.data;
  }

  async getRepoReport(jobId: string, includeAnalysis: boolean = false): Promise<RepoReportJob> {
    const response = await this.client.get(`/api/v1/repo-reports/${jobId}`, {
      params: { include_analysis: includeAnalysis },
    });
    return response.data;
  }

  async downloadRepoReport(jobId: string): Promise<void> {
    const token = localStorage.getItem('access_token');
    const baseUrl = this.client.defaults.baseURL || API_BASE_URL;
    const url = `${baseUrl}/api/v1/repo-reports/${jobId}/download`;

    const response = await fetch(url, {
      headers: {
        'Authorization': `Bearer ${token}`,
      },
      redirect: 'follow',
    });

    if (response.ok) {
      const blob = await response.blob();
      const contentDisposition = response.headers.get('content-disposition');
      let filename = `repo_report_${jobId}`;
      if (contentDisposition) {
        const filenameMatch = contentDisposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
        if (filenameMatch && filenameMatch[1]) {
          filename = filenameMatch[1].replace(/['"]/g, '');
        }
      }

      // Trigger download
      const downloadUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(downloadUrl);
    } else {
      throw new Error(`Download failed: ${response.statusText}`);
    }
  }

  async deleteRepoReport(jobId: string): Promise<void> {
    await this.client.delete(`/api/v1/repo-reports/${jobId}`);
  }

  async cancelRepoReport(jobId: string): Promise<RepoReportJob> {
    const response = await this.client.post(`/api/v1/repo-reports/${jobId}/cancel`);
    return response.data;
  }

  // WebSocket for repo report progress
  createRepoReportProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/repo-reports/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating repo report progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // ==================== Autonomous Agent Job endpoints ====================

  async createAgentJob(data: AgentJobCreate): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs', data);
    return response.data;
  }

  async createAgentJobFromTemplate(data: AgentJobFromTemplate): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/from-template', data);
    return response.data;
  }

  // ==================== User Preferences ====================

  async getMyPreferences(): Promise<any> {
    const response = await this.client.get('/api/v1/users/me/preferences');
    return response.data;
  }

  async updateMyPreferences(updates: Record<string, any>): Promise<any> {
    const response = await this.client.put('/api/v1/users/me/preferences', updates);
    return response.data;
  }

  async listAgentJobs(params?: {
    status?: string;
    job_type?: string;
    launch_mode?: string;
    relaunch_from_job_id?: string;
    has_relaunch_children?: boolean;
    swarm_only?: boolean;
    swarm_min_consensus?: number;
    visibility_scope?: 'mine' | 'shared' | 'all' | string;
    sort_by?: string;
    page?: number;
    page_size?: number;
  }): Promise<AgentJobListResponse> {
    const response = await this.client.get('/api/v1/agent-jobs', { params });
    return response.data;
  }

  async getAgentJob(jobId: string): Promise<AgentJobDetail> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}`);
    return response.data;
  }

  /** Where the time went in this job's run (every job sharing its root). */
  async getAgentJobProfile(jobId: string): Promise<components['schemas']['AgentRunProfile']> {
    const response = await this.client.get(
      `/api/v1/agent-jobs/${encodeURIComponent(String(jobId))}/profile`
    );
    return response.data;
  }

  async getAutonomousRndJobOutcome(jobId: string): Promise<AutonomousRndJobOutcomeResponse> {
    const response = await this.client.get(
      `/api/v1/autonomous-rnd-evals/jobs/${encodeURIComponent(String(jobId))}/outcome`
    );
    return response.data;
  }

  async launchAutonomousRndVerificationTask(
    jobId: string,
    taskId: string,
    data: AutonomousRndVerificationLaunchRequest
  ): Promise<AutonomousRndVerificationLaunchResponse> {
    const response = await this.client.post(
      `/api/v1/autonomous-rnd-evals/jobs/${encodeURIComponent(String(jobId))}`
        + `/verification-tasks/${encodeURIComponent(String(taskId))}/launch`,
      data
    );
    return response.data;
  }

  async createAutonomousRndVerificationAuditSnapshot(
    jobId: string,
    filters: { task_id?: string; status?: string } = {}
  ): Promise<AutonomousRndVerificationAuditEnvelope> {
    const response = await this.client.post(
      `/api/v1/autonomous-rnd-evals/jobs/${encodeURIComponent(String(jobId))}`
        + '/verification-audit-snapshot',
      filters
    );
    return response.data;
  }

  async listExternalAgentConnections(): Promise<ExternalAgentConnectionList> {
    const response = await this.client.get('/api/v1/external-agents');
    return response.data;
  }

  async createExternalAgentConnection(data: {
    name: string;
    description?: string | null;
    provider_type: 'generic_agent' | 'compops' | 'mlflow';
    endpoint_url: string;
    capabilities: string[];
    auth_type: 'none' | 'bearer' | 'api_key' | 'basic';
    secret_id?: string | null;
    auth_header_name?: string;
    timeout_seconds?: number;
    is_enabled?: boolean;
  }): Promise<ExternalAgentConnection> {
    const response = await this.client.post('/api/v1/external-agents', data);
    return response.data;
  }

  async invokeExternalAgentConnection(
    connectionId: string,
    data: {
      capability: string;
      payload?: Record<string, any>;
      request_id?: string;
      agent_job_id?: string;
    }
  ): Promise<ExternalAgentInvokeResult> {
    const response = await this.client.post(
      `/api/v1/external-agents/${encodeURIComponent(connectionId)}/invoke`,
      data
    );
    return response.data;
  }

  async listCompOpsEvidenceSubscriptions(
    jobId: string
  ): Promise<CompOpsEvidenceSubscriptionList> {
    const response = await this.client.get(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}/compops-sync-subscriptions`
    );
    return response.data;
  }

  async createCompOpsEvidenceSubscription(
    jobId: string,
    data: {
      tool_id: string;
      capability: string;
      payload: Record<string, any>;
      interval_minutes: number;
      sync_immediately?: boolean;
    }
  ): Promise<CompOpsEvidenceSyncResult> {
    const response = await this.client.post(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}/compops-sync-subscriptions`,
      data
    );
    return response.data;
  }

  async updateCompOpsEvidenceSubscription(
    jobId: string,
    subscriptionId: string,
    data: { interval_minutes?: number; is_enabled?: boolean }
  ): Promise<CompOpsEvidenceSubscription> {
    const response = await this.client.patch(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}`
        + `/compops-sync-subscriptions/${encodeURIComponent(subscriptionId)}`,
      data
    );
    return response.data;
  }

  async syncCompOpsEvidenceSubscription(
    jobId: string,
    subscriptionId: string
  ): Promise<CompOpsEvidenceSyncResult> {
    const response = await this.client.post(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}`
        + `/compops-sync-subscriptions/${encodeURIComponent(subscriptionId)}/sync`
    );
    return response.data;
  }

  async enableCompOpsSubscriptionWebhook(
    jobId: string,
    subscriptionId: string
  ): Promise<CompOpsWebhookSetup> {
    const response = await this.client.post(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}`
        + `/compops-sync-subscriptions/${encodeURIComponent(subscriptionId)}/webhook`
    );
    return response.data;
  }

  async disableCompOpsSubscriptionWebhook(
    jobId: string,
    subscriptionId: string
  ): Promise<CompOpsEvidenceSubscription> {
    const response = await this.client.delete(
      `/api/v1/external-agents/jobs/${encodeURIComponent(jobId)}`
        + `/compops-sync-subscriptions/${encodeURIComponent(subscriptionId)}/webhook`
    );
    return response.data;
  }

  async listSecrets(): Promise<SecretSummary[]> {
    const response = await this.client.get('/api/v1/secrets');
    return response.data;
  }

  async storeSecret(name: string, value: string): Promise<SecretSummary> {
    const response = await this.client.post('/api/v1/secrets', { name, value });
    return response.data;
  }

  async promoteDomainResearchAgentJob(
    jobId: string,
    data: AgentJobPromoteDomainResearchRequest
  ): Promise<AgentJobPromoteDomainResearchResponse> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/promote-domain-research`, data);
    return response.data;
  }

  async getAgentJobRelaunchLineage(
    jobId: string,
    options?: { ancestor_limit?: number; descendant_limit?: number }
  ): Promise<AgentJobRelaunchLineage> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/relaunch-lineage`, {
      params: options,
    });
    return response.data;
  }

  async updateAgentJob(jobId: string, data: AgentJobUpdate): Promise<AgentJob> {
    const response = await this.client.patch(`/api/v1/agent-jobs/${jobId}`, data);
    return response.data;
  }

  async deleteAgentJob(jobId: string): Promise<void> {
    await this.client.delete(`/api/v1/agent-jobs/${jobId}`);
  }

  async performAgentJobAction(
    jobId: string,
    action:
      | 'pause'
      | 'resume'
      | 'cancel'
      | 'restart'
      | 'relaunch'
      | 'generate_summary'
      | 'approve'
      | 'reject'
      | 'edit'
      | 'skip'
      | 'launch_tie_breaker'
      | 'promote_swarm_candidate'
      | 'assign_swarm_review'
      | 'clear_swarm_assignment'
      | 'update_swarm_review_note',
    options?: {
      checkpoint_note?: string;
      checkpoint_action_patch?: Record<string, any>;
      action_payload?: Record<string, any>;
    }
  ): Promise<AgentJob> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/action`, {
      action,
      ...(options || {}),
    });
    return response.data;
  }

  async getAgentJobStats(): Promise<AgentJobStats> {
    const response = await this.client.get('/api/v1/agent-jobs/stats');
    return response.data;
  }

  async getAgentCheckpointQueue(params?: {
    item_type?: string;
    job_id?: string;
    status?: string;
    customer?: string;
    job_type?: string;
    sla_bucket?: string;
    escalation_level?: string;
    overdue_only?: boolean;
    sort_by?: string;
    limit?: number;
    offset?: number;
  }): Promise<AgentCheckpointQueueResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/checkpoint-queue', {
      params,
    });
    return response.data;
  }

  async getAgentDecisionTrace(params?: {
    source_kind?: string;
    decision_type?: string;
    customer?: string;
    status?: string;
    severity?: string;
    actor_mode?: string;
    triage_status?: string;
    assigned_to_user_id?: string;
    unassigned_only?: boolean;
    escalation_state?: string;
    pinned?: boolean;
    actionable_only?: boolean;
    start_at?: string;
    end_at?: string;
    limit?: number;
    offset?: number;
  }): Promise<AgentDecisionTraceResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/decision-trace', {
      params,
    });
    return response.data;
  }

  async getAgentDecisionTraceAnalytics(params?: {
    source_kind?: string;
    decision_type?: string;
    customer?: string;
    status?: string;
    severity?: string;
    actor_mode?: string;
    triage_status?: string;
    assigned_to_user_id?: string;
    unassigned_only?: boolean;
    escalation_state?: string;
    pinned?: boolean;
    actionable_only?: boolean;
    start_at?: string;
    end_at?: string;
    days?: number;
  }): Promise<AgentDecisionTraceAnalyticsResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/decision-trace/analytics', {
      params,
    });
    return response.data;
  }

  async downloadAgentDecisionTraceExport(params?: {
    format?: 'json' | 'csv';
    source_kind?: string;
    decision_type?: string;
    customer?: string;
    status?: string;
    severity?: string;
    actor_mode?: string;
    triage_status?: string;
    assigned_to_user_id?: string;
    unassigned_only?: boolean;
    escalation_state?: string;
    pinned?: boolean;
    actionable_only?: boolean;
    start_at?: string;
    end_at?: string;
  }): Promise<void> {
    const response = await this.client.get('/api/v1/agent-jobs/decision-trace/export', {
      params,
      responseType: 'blob',
    });
    const contentDisposition = response.headers['content-disposition'] || response.headers['Content-Disposition'];
    let filename = `decision_trace_export.${params?.format || 'json'}`;
    if (contentDisposition) {
      const filenameMatch = contentDisposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
      if (filenameMatch && filenameMatch[1]) {
        filename = filenameMatch[1].replace(/['"]/g, '');
      }
    }
    const blob = new Blob([response.data], {
      type: params?.format === 'csv' ? 'text/csv;charset=utf-8' : 'application/json',
    });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  async actionAgentDecisionTraceEvent(
    eventId: string,
    data: AgentDecisionTraceActionRequest
  ): Promise<AgentDecisionTraceActionResponse> {
    const response = await this.client.post(`/api/v1/agent-jobs/decision-trace/${eventId}/action`, data);
    return response.data;
  }

  async listAgentDecisionTraceViews(): Promise<AgentDecisionTraceViewListResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/decision-trace/views');
    return response.data;
  }

  async createAgentDecisionTraceView(data: AgentDecisionTraceViewCreateRequest): Promise<AgentDecisionTraceView> {
    const response = await this.client.post('/api/v1/agent-jobs/decision-trace/views', data);
    return response.data;
  }

  async updateAgentDecisionTraceView(
    viewId: string,
    data: AgentDecisionTraceViewUpdateRequest
  ): Promise<AgentDecisionTraceView> {
    const response = await this.client.patch(`/api/v1/agent-jobs/decision-trace/views/${viewId}`, data);
    return response.data;
  }

  async deleteAgentDecisionTraceView(viewId: string): Promise<void> {
    await this.client.delete(`/api/v1/agent-jobs/decision-trace/views/${viewId}`);
  }

  async bulkActionAgentCheckpointQueue(
    data: AgentCheckpointQueueBulkActionRequest
  ): Promise<AgentCheckpointQueueBulkActionResponse> {
    const response = await this.client.post('/api/v1/agent-jobs/checkpoint-queue/bulk-action', data);
    return response.data;
  }

  async actionAgentCheckpointQueueFollowUp(
    data: AgentCheckpointQueueFollowUpActionRequest
  ): Promise<AgentCheckpointQueueFollowUpActionResponse> {
    const response = await this.client.post('/api/v1/agent-jobs/checkpoint-queue/follow-up-action', data);
    return response.data;
  }

  async bulkActionAgentCheckpointQueueFollowUp(
    data: AgentCheckpointQueueBulkFollowUpActionRequest
  ): Promise<AgentCheckpointQueueBulkFollowUpActionResponse> {
    const response = await this.client.post('/api/v1/agent-jobs/checkpoint-queue/follow-up-bulk-action', data);
    return response.data;
  }

  async listAgentJobTemplates(
    category?: string,
    options?: {
      recommend_goal?: string;
      recommend_scope?: string;
    }
  ): Promise<AgentJobTemplateListResponse> {
    const params: Record<string, string> = {};
    if (category) params.category = category;
    if (options?.recommend_goal) params.recommend_goal = options.recommend_goal;
    if (options?.recommend_scope) params.recommend_scope = options.recommend_scope;
    const response = await this.client.get('/api/v1/agent-jobs/templates', {
      params: Object.keys(params).length > 0 ? params : undefined,
    });
    return response.data;
  }

  async quickStartClaudeBackendJob(data: AgentJobQuickStartClaudeBackendRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/claude-backend', data);
    return response.data;
  }

  async quickStartDomainResearchJob(data: AgentJobQuickStartDomainResearchRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/domain-research', data);
    return response.data;
  }

  async listDomainResearchProfiles(params?: {
    status?: string;
    limit?: number;
    offset?: number;
  }): Promise<DomainResearchProfileListResponse> {
    const response = await this.client.get('/api/v1/domain-research-profiles', { params });
    return response.data;
  }

  async createDomainResearchProfile(data: DomainResearchProfileCreate): Promise<DomainResearchProfile> {
    const response = await this.client.post('/api/v1/domain-research-profiles', data);
    return response.data;
  }

  async updateDomainResearchProfile(profileId: string, data: DomainResearchProfileUpdate): Promise<DomainResearchProfile> {
    const response = await this.client.patch(`/api/v1/domain-research-profiles/${profileId}`, data);
    return response.data;
  }

  async performDomainResearchProfileAction(
    profileId: string,
    payload: DomainResearchProfileActionRequest
  ): Promise<DomainResearchProfile> {
    const response = await this.client.post(`/api/v1/domain-research-profiles/${profileId}/action`, payload);
    return response.data;
  }

  async actOnDomainResearchOpportunity(
    profileId: string,
    opportunityId: string,
    payload: ResearchOpportunityActionRequest
  ): Promise<DomainResearchProfile> {
    const response = await this.client.post(
      `/api/v1/domain-research-profiles/${profileId}/opportunities/${opportunityId}/action`,
      payload
    );
    return response.data;
  }

  async listResearchPortfolios(params?: {
    status?: string;
    limit?: number;
    offset?: number;
  }): Promise<ResearchPortfolioListResponse> {
    const response = await this.client.get('/api/v1/research-portfolios', { params });
    return response.data;
  }

  async createResearchPortfolio(data: ResearchPortfolioCreate): Promise<ResearchPortfolio> {
    const response = await this.client.post('/api/v1/research-portfolios', data);
    return response.data;
  }

  async listScientificSandboxProfiles(params?: {
    include_disabled?: boolean;
  }): Promise<ScientificSandboxProfileListResponse> {
    const response = await this.client.get('/api/v1/scientific-sandbox-profiles', { params });
    return response.data;
  }

  async getScientificSandboxProfile(profileId: string): Promise<ScientificSandboxProfile> {
    const response = await this.client.get(`/api/v1/scientific-sandbox-profiles/${profileId}`);
    return response.data;
  }

  async createScientificSandboxProfile(data: ScientificSandboxProfileCreate): Promise<ScientificSandboxProfile> {
    const response = await this.client.post('/api/v1/scientific-sandbox-profiles', data);
    return response.data;
  }

  async updateScientificSandboxProfile(
    profileId: string,
    data: ScientificSandboxProfileUpdate
  ): Promise<ScientificSandboxProfile> {
    const response = await this.client.patch(`/api/v1/scientific-sandbox-profiles/${profileId}`, data);
    return response.data;
  }

  async deleteScientificSandboxProfile(profileId: string): Promise<void> {
    await this.client.delete(`/api/v1/scientific-sandbox-profiles/${profileId}`);
  }

  async updateResearchPortfolio(portfolioId: string, data: ResearchPortfolioUpdate): Promise<ResearchPortfolio> {
    const response = await this.client.patch(`/api/v1/research-portfolios/${portfolioId}`, data);
    return response.data;
  }

  async performResearchPortfolioAction(
    portfolioId: string,
    payload: ResearchPortfolioActionRequest
  ): Promise<ResearchPortfolio> {
    const response = await this.client.post(`/api/v1/research-portfolios/${portfolioId}/action`, payload);
    return response.data;
  }

  async actOnResearchPortfolioOpportunity(
    portfolioId: string,
    opportunityId: string,
    payload: ResearchOpportunityActionRequest
  ): Promise<ResearchPortfolio> {
    const response = await this.client.post(
      `/api/v1/research-portfolios/${portfolioId}/opportunities/${opportunityId}/action`,
      payload
    );
    return response.data;
  }

  async quickStartRepoBugTriageJob(data: AgentJobQuickStartRepoBugTriageRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/repo-bug-triage', data);
    return response.data;
  }

  async quickStartBugTriageSwarmJob(data: AgentJobQuickStartBugTriageSwarmRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/bug-triage-swarm', data);
    return response.data;
  }

  async quickStartBuildBreakSwarmJob(data: AgentJobQuickStartBuildBreakSwarmRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/build-break-swarm', data);
    return response.data;
  }

  async quickStartFrontendRegressionSwarmJob(
    data: AgentJobQuickStartFrontendRegressionSwarmRequest
  ): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/frontend-regression-swarm', data);
    return response.data;
  }

  async quickStartRoleWorkflowJob(data: AgentJobQuickStartRoleWorkflowRequest): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/quick-start/role-workflow', data);
    return response.data;
  }

  async getAgentJobSwarmAnalytics(params?: {
    source_id?: string;
    preset_key?: string;
    visibility_scope?: 'mine' | 'shared' | 'all' | string;
    date_from?: string;
    date_to?: string;
  }): Promise<AgentJobSwarmAnalytics> {
    const response = await this.client.get('/api/v1/agent-jobs/swarm-analytics', { params });
    return response.data;
  }

  async getAgentJobSwarmOutcomeAnalytics(params?: {
    source_id?: string;
    preset_key?: string;
    terminal_outcome?: string;
    promotion_mode?: string;
    visibility_scope?: 'mine' | 'shared' | 'all' | string;
    date_from?: string;
    date_to?: string;
  }): Promise<AgentJobSwarmOutcomeAnalytics> {
    const response = await this.client.get('/api/v1/agent-jobs/swarm-outcomes', { params });
    return response.data;
  }

  async listCodingSwarmProfiles(params?: {
    source_id?: string;
    preset_key?: string;
    visibility_scope?: 'mine' | 'shared' | 'all' | string;
    limit?: number;
    offset?: number;
  }): Promise<CodingSwarmProfileListResponse> {
    const response = await this.client.get('/api/v1/coding-swarm-profiles', { params });
    return response.data;
  }

  async createCodingSwarmProfile(data: CodingSwarmProfileCreate): Promise<CodingSwarmProfile> {
    const response = await this.client.post('/api/v1/coding-swarm-profiles', data);
    return response.data;
  }

  async updateCodingSwarmProfile(profileId: string, data: CodingSwarmProfileUpdate): Promise<CodingSwarmProfile> {
    const response = await this.client.patch(`/api/v1/coding-swarm-profiles/${profileId}`, data);
    return response.data;
  }

  async deleteCodingSwarmProfile(profileId: string): Promise<void> {
    await this.client.delete(`/api/v1/coding-swarm-profiles/${profileId}`);
  }

  async listCodingBacklogItems(params?: {
    status?: string;
    visibility_scope?: 'mine' | 'shared' | 'all' | string;
    assigned_user_id?: string;
    limit?: number;
    offset?: number;
  }): Promise<CodingBacklogItemListResponse> {
    const response = await this.client.get('/api/v1/coding-backlog', { params });
    return response.data;
  }

  async createCodingBacklogItem(data: CodingBacklogItemCreate): Promise<CodingBacklogItem> {
    const response = await this.client.post('/api/v1/coding-backlog', data);
    return response.data;
  }

  async updateCodingBacklogItem(itemId: string, data: CodingBacklogItemUpdate): Promise<CodingBacklogItem> {
    const response = await this.client.patch(`/api/v1/coding-backlog/${itemId}`, data);
    return response.data;
  }

  async performCodingBacklogAction(
    itemId: string,
    payload: CodingBacklogActionRequest
  ): Promise<CodingBacklogItem> {
    const response = await this.client.post(`/api/v1/coding-backlog/${itemId}/action`, payload);
    return response.data;
  }

  async getAgentJobLog(
    jobId: string,
    limit: number = 50,
    offset: number = 0
  ): Promise<{ entries: Array<Record<string, any>>; total: number; has_more: boolean }> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/log`, {
      params: { limit, offset },
    });
    return response.data;
  }

  async getAgentJobStepEvents(
    jobId: string,
    limit: number = 100,
    offset: number = 0
  ): Promise<{
    items: Array<Record<string, any>>;
    total: number;
    offset: number;
    limit: number;
    has_more: boolean;
    source: string;
  }> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/step-events`, {
      params: { limit, offset },
    });
    return response.data;
  }

  async getAgentJobCheckpoints(jobId: string): Promise<AgentJobCheckpoint[]> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/checkpoints`);
    return response.data;
  }

  // WebSocket for agent job progress
  createAgentJobProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/agent-jobs/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating agent job progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  // ==================== Agent Job Chain Methods ====================

  async listChainDefinitions(): Promise<AgentJobChainDefinitionListResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/chains');
    return response.data;
  }

  async createChainDefinition(data: AgentJobChainDefinitionCreate): Promise<AgentJobChainDefinition> {
    const response = await this.client.post('/api/v1/agent-jobs/chains', data);
    return response.data;
  }

  async getChainDefinition(chainId: string): Promise<AgentJobChainDefinition> {
    const response = await this.client.get(`/api/v1/agent-jobs/chains/${chainId}`);
    return response.data;
  }

  async updateChainDefinition(chainId: string, data: AgentJobChainDefinitionUpdate): Promise<AgentJobChainDefinition> {
    const response = await this.client.patch(`/api/v1/agent-jobs/chains/${chainId}`, data);
    return response.data;
  }

  async deleteChainDefinition(chainId: string): Promise<void> {
    await this.client.delete(`/api/v1/agent-jobs/chains/${chainId}`);
  }

  async createJobFromChain(data: AgentJobFromChainCreate): Promise<AgentJob> {
    const response = await this.client.post('/api/v1/agent-jobs/from-chain', data);
    return response.data;
  }

  async getChainStatus(jobId: string): Promise<AgentJobChainStatus> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/chain-status`);
    return response.data;
  }

  async saveAgentJobAsChain(
    jobId: string,
    data?: { name?: string; display_name?: string; description?: string }
  ): Promise<AgentJobChainDefinition> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/save-as-chain`, data || {});
    return response.data;
  }

  // ==================== Agent Job Export Methods ====================

  async exportJobResults(
    jobId: string,
    format: 'docx' | 'pdf' | 'pptx',
    options?: {
      style?: 'professional' | 'technical' | 'casual';
      includeLog?: boolean;
      includeToolLog?: boolean;
      includeMetadata?: boolean;
      enhance?: boolean;
    }
  ): Promise<Blob> {
    const params = new URLSearchParams({
      format,
      style: options?.style || 'professional',
      include_log: String(options?.includeLog || false),
      // The log of tools the agent ran is on by default: without it the report
      // states conclusions with no record of the calls behind them.
      include_tool_log: String(options?.includeToolLog !== false),
      include_metadata: String(options?.includeMetadata !== false),
      enhance: String(options?.enhance || false),
    });

    // Use longer timeout for enhanced exports (LLM processing)
    const timeout = options?.enhance ? 120000 : 30000;

    const response = await this.client.get(
      `/api/v1/agent-jobs/${jobId}/export?${params.toString()}`,
      { responseType: 'blob', timeout }
    );
    return response.data;
  }

  async downloadJobExport(
    jobId: string,
    jobName: string,
    format: 'docx' | 'pdf' | 'pptx',
    options?: {
      style?: 'professional' | 'technical' | 'casual';
      includeLog?: boolean;
      includeToolLog?: boolean;
      includeMetadata?: boolean;
      enhance?: boolean;
    }
  ): Promise<void> {
    const blob = await this.exportJobResults(jobId, format, options);

    // Create download link
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;

    // Sanitize filename
    const safeName = jobName.replace(/[^a-zA-Z0-9\s\-_]/g, '').trim().substring(0, 50) || 'agent_job';
    link.download = `${safeName}_report.${format}`;

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  // ============================================================================
  // Agent Job Memory Methods
  // ============================================================================

  async getJobMemories(jobId: string): Promise<AgentJobMemoryListResponse> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/memories`);
    return response.data;
  }

  async submitAgentJobFeedback(
    jobId: string,
    payload: AgentJobFeedbackCreate
  ): Promise<AgentJobFeedback> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/feedback`, payload);
    return response.data;
  }

  async listAgentJobFeedback(jobId: string, limit: number = 50): Promise<AgentJobFeedbackListResponse> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/feedback`, {
      params: { limit },
    });
    return response.data;
  }

  async extractJobMemories(jobId: string): Promise<AgentJobMemoryExtractResponse> {
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/memories/extract`);
    return response.data;
  }

  async createJobMemory(
    jobId: string,
    data: {
      memory_type: string;
      content: string;
      importance?: number;
      tags?: string;
    }
  ): Promise<AgentJobMemory> {
    const params = new URLSearchParams({
      memory_type: data.memory_type,
      content: data.content,
      importance: String(data.importance ?? 0.5),
    });
    if (data.tags) {
      params.append('tags', data.tags);
    }
    const response = await this.client.post(`/api/v1/agent-jobs/${jobId}/memories?${params.toString()}`);
    return response.data;
  }

  async deleteJobMemories(jobId: string): Promise<AgentJobMemoryDeleteResponse> {
    const response = await this.client.delete(`/api/v1/agent-jobs/${jobId}/memories`);
    return response.data;
  }

  async getAgentJobMemoryStats(): Promise<AgentJobMemoryStatsResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/memory/stats');
    return response.data;
  }

  async searchAgentJobMemories(
    query: string,
    options?: { memoryTypes?: string; limit?: number }
  ): Promise<AgentJobMemorySearchResponse> {
    const params = new URLSearchParams({ query });
    if (options?.memoryTypes) {
      params.append('memory_types', options.memoryTypes);
    }
    if (options?.limit) {
      params.append('limit', String(options.limit));
    }
    const response = await this.client.get(`/api/v1/agent-jobs/memory/search?${params.toString()}`);
    return response.data;
  }

  async listAgentLearningFeedback(options?: {
    scope?: 'user' | 'customer' | 'team';
    limit?: number;
  }): Promise<AgentJobFeedbackListResponse> {
    const response = await this.client.get('/api/v1/agent-jobs/memory/feedback', {
      params: {
        scope: options?.scope,
        limit: options?.limit,
      },
    });
    return response.data;
  }

  async getAgentTaskMemoryGraph(options?: {
    limit?: number;
    minLinkScore?: number;
    maxEdges?: number;
  }): Promise<AgentTaskMemoryGraph> {
    const response = await this.client.get('/api/v1/agent-jobs/memory/graph', {
      params: {
        limit: options?.limit,
        min_link_score: options?.minLinkScore,
        max_edges: options?.maxEdges,
      },
    });
    return response.data;
  }

  async getJobMemoryGraph(
    jobId: string,
    options?: { neighborDepth?: number; limit?: number }
  ): Promise<AgentTaskMemoryGraph> {
    const response = await this.client.get(`/api/v1/agent-jobs/${jobId}/memories/graph`, {
      params: {
        neighbor_depth: options?.neighborDepth,
        limit: options?.limit,
      },
    });
    return response.data;
  }

  async getAgentControlRuns(params?: {
    source_type?: string;
    has_operator_review?: boolean;
    review_type?: string;
    review_status?: string;
    limit?: number;
  }): Promise<AgentControlRunListResponse> {
    const response = await this.client.get('/api/v1/agent-control-plane/runs', { params });
    return response.data;
  }

  async getAgentControlRun(runId: string): Promise<AgentControlRunDetail> {
    const response = await this.client.get(`/api/v1/agent-control-plane/runs/${runId}`);
    return response.data;
  }

  async getAgentControlReviews(params?: {
    source_type?: string;
    has_operator_review?: boolean;
    review_type?: string;
    review_status?: string;
    queue_status?: string;
    queue_customer?: string;
    queue_sla?: string;
    queue_escalation?: string;
    queue_health_drilldown?: string;
    queue_preset?: string;
    sort?: 'priority' | 'created_at_desc' | 'age_desc';
    offset?: number;
    limit?: number;
  }): Promise<AgentControlRunReviewListResponse> {
    const response = await this.client.get('/api/v1/agent-control-plane/reviews', { params });
    return response.data;
  }

  async actOnAgentControlReview(data: AgentControlRunReviewActionRequest): Promise<AgentControlRunReviewActionResponse> {
    const response = await this.client.post('/api/v1/agent-control-plane/reviews/action', data);
    return response.data;
  }

  async bulkActOnAgentControlReview(data: AgentControlRunBulkReviewActionRequest): Promise<AgentControlRunBulkReviewActionResponse> {
    const response = await this.client.post('/api/v1/agent-control-plane/reviews/bulk-action', data);
    return response.data;
  }

  async listAgentControlRunViews(): Promise<AgentControlRunViewListResponse> {
    const response = await this.client.get('/api/v1/agent-control-plane/views');
    return response.data;
  }

  async createAgentControlRunView(data: AgentControlRunViewCreateRequest): Promise<AgentControlRunView> {
    const response = await this.client.post('/api/v1/agent-control-plane/views', data);
    return response.data;
  }

  async updateAgentControlRunView(
    viewId: string,
    data: AgentControlRunViewUpdateRequest
  ): Promise<AgentControlRunView> {
    const response = await this.client.patch(`/api/v1/agent-control-plane/views/${viewId}`, data);
    return response.data;
  }

  async deleteAgentControlRunView(viewId: string): Promise<void> {
    await this.client.delete(`/api/v1/agent-control-plane/views/${viewId}`);
  }

  // ==================== Synthesis ====================

  async createSynthesisJob(data: {
    job_type: string;
    title: string;
    document_ids: string[];
    paper_ids?: string[];
    /** Autonomous runs whose recorded findings become source material. */
    agent_job_ids?: string[];
    campaign_id?: string;
    research_note_id?: string;
    experiment_run_ids?: string[];
    primary_run_id?: string;
    comparison_run_id?: string;
    source_id?: string;
    description?: string;
    search_query?: string;
    topic?: string;
    options?: Record<string, any>;
    output_format?: string;
    output_style?: string;
  }): Promise<SynthesisJob> {
    const response = await this.client.post('/api/v1/synthesis', data);
    return response.data;
  }

  async listSynthesisJobs(params?: {
    status?: string;
    job_type?: string;
    page?: number;
    page_size?: number;
  }): Promise<{ jobs: SynthesisJob[]; total: number; page: number; page_size: number }> {
    const response = await this.client.get('/api/v1/synthesis', { params });
    return response.data;
  }

  async getSynthesisJob(jobId: string): Promise<SynthesisJob> {
    const response = await this.client.get(`/api/v1/synthesis/${jobId}`);
    return response.data;
  }

  async deleteSynthesisJob(jobId: string): Promise<{ success: boolean }> {
    const response = await this.client.delete(`/api/v1/synthesis/${jobId}`);
    return response.data;
  }

  async cancelSynthesisJob(jobId: string): Promise<{ success: boolean }> {
    const response = await this.client.post(`/api/v1/synthesis/${jobId}/cancel`);
    return response.data;
  }

  async downloadSynthesisResult(jobId: string, title: string): Promise<void> {
    const response = await this.client.get(`/api/v1/synthesis/${jobId}/download`, {
      responseType: 'blob',
    });

    // Get content type
    const contentType = response.headers['content-type'];
    let ext = 'docx';
    if (contentType?.includes('pdf')) ext = 'pdf';
    else if (contentType?.includes('presentation')) ext = 'pptx';

    // Create download
    const blob = new Blob([response.data], { type: contentType });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title}.${ext}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  async quickSummary(data: {
    document_ids: string[];
    topic?: string;
    max_length?: number;
  }): Promise<{
    topic: string;
    summary: string;
    word_count: number;
    documents_analyzed: number;
  }> {
    const response = await this.client.post('/api/v1/synthesis/quick/summary', data);
    return response.data;
  }

  async quickCompare(data: {
    document_ids: string[];
    topic?: string;
  }): Promise<{
    title: string;
    content: string;
    word_count: number;
  }> {
    const response = await this.client.post('/api/v1/synthesis/quick/compare', data);
    return response.data;
  }

  async getSynthesisTypesInfo(): Promise<{
    types: Array<{
      value: string;
      label: string;
      description: string;
      max_documents: number;
      typical_output_length: string;
    }>;
    output_formats: string[];
    output_styles: string[];
  }> {
    const response = await this.client.get('/api/v1/synthesis/types/info');
    return response.data;
  }

  // ==================== Research Inbox ====================

  async listResearchInboxItems(params?: {
    status?: string;
    item_type?: string;
    customer?: string;
    job_id?: string;
    q?: string;
    limit?: number;
    offset?: number;
  }): Promise<ResearchInboxListResponse> {
    const response = await this.client.get('/api/v1/research/inbox', { params });
    return response.data;
  }

  async getResearchInboxStats(): Promise<ResearchInboxStats> {
    const response = await this.client.get('/api/v1/research/inbox/stats');
    return response.data;
  }

  async updateResearchInboxItem(
    itemId: string,
    data: ResearchInboxItemUpdateRequest
  ): Promise<ResearchInboxItem> {
    const response = await this.client.patch(`/api/v1/research/inbox/${itemId}`, data);
    return response.data;
  }

  async getResearchInboxRejectionReasons(): Promise<{ reasons: ResearchInboxRejectionReason[] }> {
    const response = await this.client.get(`/api/v1/research/inbox/rejection-reasons`);
    return response.data;
  }

  async bulkUpdateResearchInboxItems(data: { item_ids: string[] } & ResearchInboxItemUpdateRequest): Promise<{ updated: number }> {
    const response = await this.client.patch(`/api/v1/research/inbox/bulk`, data);
    return response.data;
  }

  async extractReposForInboxItem(itemId: string): Promise<{ item_id: string; repos: any[]; count: number }> {
    const response = await this.client.post(`/api/v1/research/inbox/${itemId}/extract-repos`);
    return response.data;
  }

  async relaunchInboxFollowUp(itemId: string, data?: { operator_note?: string }): Promise<ResearchInboxItem> {
    const response = await this.client.post(`/api/v1/research/inbox/${itemId}/relaunch-follow-up`, data || {});
    return response.data;
  }

  async bulkRelaunchInboxFollowUp(
    data: ResearchInboxBulkFollowUpRelaunchRequest
  ): Promise<ResearchInboxBulkFollowUpRelaunchResponse> {
    const response = await this.client.post('/api/v1/research/inbox/follow-up-bulk-relaunch', data);
    return response.data;
  }

  async upsertResearchMonitorProfile(data: {
    customer?: string;
    muted_tokens?: string[];
    muted_patterns?: string[];
    notes?: string;
    merge_lists?: boolean;
  }): Promise<ResearchMonitorProfile> {
    const response = await this.client.post('/api/v1/research/monitor-profiles/upsert', data);
    return response.data;
  }

  async listResearchMonitorProfiles(params?: { customer?: string }): Promise<ResearchMonitorProfile[]> {
    const response = await this.client.get('/api/v1/research/monitor-profiles', { params });
    return response.data;
  }

  async getResearchMonitorAnalytics(params?: { customer?: string }): Promise<ResearchMonitorAnalyticsResponse> {
    const response = await this.client.get('/api/v1/research/monitor-profiles/analytics', { params });
    return response.data;
  }

  async updateResearchMonitorPolicy(
    monitorJobId: string,
    data: ResearchMonitorPolicyUpdateRequest
  ): Promise<ResearchMonitorPolicyUpdateResponse> {
    const response = await this.client.post(`/api/v1/research/monitor-profiles/${monitorJobId}/policy`, data);
    return response.data;
  }

  async rollbackResearchMonitorPolicy(
    monitorJobId: string,
    data: ResearchMonitorPolicyRollbackRequest
  ): Promise<ResearchMonitorPolicyUpdateResponse> {
    const response = await this.client.post(`/api/v1/research/monitor-profiles/${monitorJobId}/policy/rollback`, data);
    return response.data;
  }

  async simulateResearchMonitorPolicy(
    monitorJobId: string,
    data: ResearchMonitorPolicySimulationRequest
  ): Promise<ResearchMonitorPolicySimulationResponse> {
    const response = await this.client.post(`/api/v1/research/monitor-profiles/${monitorJobId}/policy/simulate`, data);
    return response.data;
  }

  async getResearchMonitorPolicyEvaluation(
    monitorJobId: string,
    historyEntryId: string
  ): Promise<ResearchMonitorPolicyEvaluationDetail> {
    const response = await this.client.get(
      `/api/v1/research/monitor-profiles/${monitorJobId}/policy-history/${historyEntryId}/evaluation`
    );
    return response.data;
  }

  async updateResearchMonitorBudget(
    monitorJobId: string,
    data: ResearchMonitorBudgetUpdateRequest
  ): Promise<ResearchMonitorBudgetUpdateResponse> {
    const response = await this.client.post(`/api/v1/research/monitor-profiles/${monitorJobId}/budget`, data);
    return response.data;
  }

  async updateResearchMonitorCustomerBudget(
    data: ResearchMonitorCustomerBudgetUpdateRequest
  ): Promise<ResearchMonitorCustomerBudgetUpdateResponse> {
    const response = await this.client.post('/api/v1/research/monitor-profiles/customer-budget', data);
    return response.data;
  }

  async previewResearchMonitorCustomerRebalance(
    data: ResearchMonitorCustomerRebalancePreviewRequest
  ): Promise<ResearchMonitorCustomerRebalancePreview> {
    const response = await this.client.post('/api/v1/research/monitor-profiles/customer-rebalance/preview', data);
    return response.data;
  }

  async applyResearchMonitorCustomerRebalance(
    data: ResearchMonitorCustomerRebalanceApplyRequest
  ): Promise<ResearchMonitorCustomerRebalanceApplyResponse> {
    const response = await this.client.post('/api/v1/research/monitor-profiles/customer-rebalance/apply', data);
    return response.data;
  }

  async getResearchMonitorCustomerRebalanceEvaluation(
    customer: string,
    historyEntryId: string
  ): Promise<ResearchMonitorCustomerRebalanceEvaluationDetail> {
    const response = await this.client.get(
      `/api/v1/research/monitor-profiles/customer-rebalance/${encodeURIComponent(customer)}/history/${historyEntryId}/evaluation`
    );
    return response.data;
  }

  // ==================== Code Patches ====================

  async getCodePatchProposal(proposalId: string): Promise<CodePatchProposal> {
    const response = await this.client.get(`/api/v1/code-patches/${proposalId}`);
    return response.data;
  }

  async downloadCodePatchProposal(proposalId: string, title: string): Promise<void> {
    const response = await this.client.get(`/api/v1/code-patches/${proposalId}/download`, {
      responseType: 'blob',
    });
    const blob = new Blob([response.data], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title || 'code_patch'}.patch`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  async downloadDocumentSourceZip(sourceId: string, title?: string): Promise<void> {
    const response = await this.client.get(`/api/v1/documents/sources/${encodeURIComponent(String(sourceId))}/download-zip`, {
      responseType: 'blob',
    });
    const blob = new Blob([response.data], { type: 'application/zip' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title || 'source'}.zip`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  async applyCodePatchProposal(proposalId: string): Promise<{
    proposal_id: string;
    status: string;
    applied: any[];
    errors: any[];
  }> {
    const response = await this.client.post(`/api/v1/code-patches/${proposalId}/apply`);
    return response.data;
  }



  // ==================== Patch PRs ====================

  async listPatchPRs(params?: { status?: string; limit?: number; offset?: number }): Promise<PatchPRListResponse> {
    const response = await this.client.get('/api/v1/patch-prs', { params });
    return response.data;
  }

  async getPatchPR(prId: string): Promise<PatchPR> {
    const response = await this.client.get(`/api/v1/patch-prs/${prId}`);
    return response.data;
  }

  async createPatchPR(data: PatchPRCreateRequest): Promise<PatchPR> {
    const response = await this.client.post('/api/v1/patch-prs', data);
    return response.data;
  }

  async createPatchPRFromChain(data: PatchPRFromChainRequest): Promise<PatchPR> {
    const response = await this.client.post('/api/v1/patch-prs/from-chain', data);
    return response.data;
  }

  async updatePatchPR(prId: string, data: PatchPRUpdateRequest): Promise<PatchPR> {
    const response = await this.client.patch(`/api/v1/patch-prs/${prId}`, data);
    return response.data;
  }

  async approvePatchPR(prId: string, data: PatchPRApproveRequest = {}): Promise<PatchPR> {
    const response = await this.client.post(`/api/v1/patch-prs/${prId}/approve`, data);
    return response.data;
  }

  async mergePatchPR(prId: string, data: PatchPRMergeRequest = {}): Promise<PatchPRMergeResponse> {
    const response = await this.client.post(`/api/v1/patch-prs/${prId}/merge`, data);
    return response.data;
  }

  // ==================== Artifact Drafts ====================

  async listArtifactDrafts(params?: {
    artifact_type?: string;
    status_filter?: string;
    limit?: number;
    offset?: number;
  }): Promise<ArtifactDraftListResponse> {
    const response = await this.client.get('/api/v1/artifact-drafts', { params });
    return response.data;
  }

  async getArtifactDraft(draftId: string): Promise<ArtifactDraft> {
    const response = await this.client.get(`/api/v1/artifact-drafts/${encodeURIComponent(String(draftId))}`);
    return response.data;
  }

  async createArtifactDraftFromPresentation(jobId: string): Promise<ArtifactDraft> {
    const response = await this.client.post(`/api/v1/artifact-drafts/from-presentation/${encodeURIComponent(String(jobId))}`);
    return response.data;
  }

  async createArtifactDraftFromRepoReport(jobId: string): Promise<ArtifactDraft> {
    const response = await this.client.post(`/api/v1/artifact-drafts/from-repo-report/${encodeURIComponent(String(jobId))}`);
    return response.data;
  }

  async submitArtifactDraft(draftId: string, data: { note?: string } = {}): Promise<ArtifactDraft> {
    const response = await this.client.post(`/api/v1/artifact-drafts/${encodeURIComponent(String(draftId))}/submit`, data);
    return response.data;
  }

  async approveArtifactDraft(draftId: string, data: { note?: string } = {}): Promise<ArtifactDraft> {
    const response = await this.client.post(`/api/v1/artifact-drafts/${encodeURIComponent(String(draftId))}/approve`, data);
    return response.data;
  }

  async publishArtifactDraft(draftId: string): Promise<ArtifactDraft> {
    const response = await this.client.post(`/api/v1/artifact-drafts/${encodeURIComponent(String(draftId))}/publish`);
    return response.data;
  }

  async downloadArtifactDraft(draftId: string): Promise<void> {
    const response = await this.client.get(`/api/v1/artifact-drafts/${encodeURIComponent(String(draftId))}/download`, {
      responseType: 'blob',
    });
    const blob = new Blob([response.data], { type: response.headers['content-type'] || 'application/octet-stream' });
    const cd = String(response.headers['content-disposition'] || '');
    const filenameMatch = cd.match(/filename="?([^";]+)"?/i);
    const filename = filenameMatch?.[1] || 'artifact';
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  // ==================== Retrieval Traces ====================

  async getRetrievalTrace(traceId: string): Promise<RetrievalTrace> {
    const response = await this.client.get(`/api/v1/retrieval-traces/${encodeURIComponent(String(traceId))}`);
    return response.data;
  }
  // ==================== Research Notes ====================

  // Plugins ---------------------------------------------------------------

  async listPlugins(): Promise<PluginListResponse> {
    const response = await this.client.get('/api/v1/plugins');
    return response.data;
  }

  async getPlugin(pluginId: string): Promise<Plugin> {
    const response = await this.client.get(`/api/v1/plugins/${pluginId}`);
    return response.data;
  }

  async createPlugin(manifest: Record<string, any>): Promise<Plugin> {
    const response = await this.client.post('/api/v1/plugins', { manifest });
    return response.data;
  }

  async updatePlugin(
    pluginId: string,
    manifest: Record<string, any>
  ): Promise<Plugin> {
    const response = await this.client.put(`/api/v1/plugins/${pluginId}`, {
      manifest,
    });
    return response.data;
  }

  async deletePlugin(pluginId: string): Promise<void> {
    await this.client.delete(`/api/v1/plugins/${pluginId}`);
  }

  async installPlugin(pluginId: string, enabled = true): Promise<Plugin> {
    const response = await this.client.post(
      `/api/v1/plugins/${pluginId}/install`,
      { enabled }
    );
    return response.data;
  }

  async setPluginEnabled(pluginId: string, enabled: boolean): Promise<Plugin> {
    const response = await this.client.patch(
      `/api/v1/plugins/${pluginId}/install`,
      { enabled }
    );
    return response.data;
  }

  async uninstallPlugin(pluginId: string): Promise<void> {
    await this.client.delete(`/api/v1/plugins/${pluginId}/install`);
  }

  /**
   * Draft a manifest from a description.
   *
   * Drafting never installs anything: the manifest comes back for review,
   * because one that validates is not the same as one that does what somebody
   * meant, and only the person who asked can tell.
   */
  async draftPlugin(
    description: string
  ): Promise<{ task_id: string; poll_url: string }> {
    const response = await this.client.post('/api/v1/plugins/draft', {
      description,
    });
    return response.data;
  }

  /**
   * Where a draft has got to.
   *
   * `notes` grows as the repair loop turns, so a caller can show *why* a draft
   * is on its third attempt rather than a spinner that says nothing.
   */
  async getPluginDraft(taskId: string): Promise<{
    state: string;
    stage: string | null;
    attempt: number;
    notes: string[];
    manifest: Record<string, any> | null;
    attempts: number;
    pending: boolean;
  }> {
    const response = await this.client.get(`/api/v1/plugins/draft/${taskId}`);
    return response.data;
  }

  // Sandbox skills --------------------------------------------------------

  async listSandboxSkills(): Promise<SandboxSkillListResponse> {
    const response = await this.client.get('/api/v1/sandbox-skills');
    return response.data;
  }

  /** Stores a draft. A skill is never active on creation. */
  async createSandboxSkill(
    manifest: SandboxSkillManifest | Record<string, any>
  ): Promise<SandboxSkill> {
    const response = await this.client.post('/api/v1/sandbox-skills', {
      manifest,
    });
    return response.data;
  }

  /** An active skill whose content changes becomes a draft again. */
  async updateSandboxSkill(
    skillId: string,
    manifest: SandboxSkillManifest | Record<string, any>
  ): Promise<SandboxSkill> {
    const response = await this.client.put(
      `/api/v1/sandbox-skills/${skillId}`,
      { manifest }
    );
    return response.data;
  }

  async deleteSandboxSkill(skillId: string): Promise<void> {
    await this.client.delete(`/api/v1/sandbox-skills/${skillId}`);
  }

  /** Run the skill's control in the sandbox and record the verdict. */
  async dryRunSandboxSkill(skillId: string): Promise<SandboxSkillDryRunResponse> {
    const response = await this.client.post(
      `/api/v1/sandbox-skills/${skillId}/dry-run`
    );
    return response.data;
  }

  /** Refused (409) until the control has passed against the current content. */
  async activateSandboxSkill(skillId: string): Promise<SandboxSkill> {
    const response = await this.client.post(
      `/api/v1/sandbox-skills/${skillId}/activate`
    );
    return response.data;
  }

  async disableSandboxSkill(skillId: string): Promise<SandboxSkill> {
    const response = await this.client.post(
      `/api/v1/sandbox-skills/${skillId}/disable`
    );
    return response.data;
  }

  /**
   * Draft a skill from a description; with `current`, revise that skill.
   *
   * Drafting stores nothing. The skill comes back for review.
   */
  async draftSandboxSkill(
    description: string,
    current?: Record<string, any> | null
  ): Promise<{ task_id: string; poll_url: string }> {
    const response = await this.client.post('/api/v1/sandbox-skills/draft', {
      description,
      current: current || undefined,
    });
    return response.data;
  }

  async getSandboxSkillDraft(taskId: string): Promise<SandboxSkillDraftStatus> {
    const response = await this.client.get(
      `/api/v1/sandbox-skills/draft/${taskId}`
    );
    return response.data;
  }

  async listSandboxSkillImages(): Promise<SandboxSkillImageListResponse> {
    const response = await this.client.get('/api/v1/sandbox-skills/images');
    return response.data;
  }

  /** Proposes an image. Nothing is built until an administrator says so. */
  async proposeSandboxSkillImage(payload: {
    slug: string;
    dockerfile: string;
    description?: string;
  }): Promise<SandboxSkillImage> {
    const response = await this.client.post(
      '/api/v1/sandbox-skills/images',
      payload
    );
    return response.data;
  }

  async buildSandboxSkillImage(imageId: string): Promise<SandboxSkillImage> {
    const response = await this.client.post(
      `/api/v1/sandbox-skills/images/${imageId}/build`
    );
    return response.data;
  }

  async rejectSandboxSkillImage(imageId: string): Promise<SandboxSkillImage> {
    const response = await this.client.post(
      `/api/v1/sandbox-skills/images/${imageId}/reject`
    );
    return response.data;
  }

  /** The interface this user's enabled plugins contribute. */
  async getMyPluginUi(): Promise<PluginUiResponse> {
    const response = await this.client.get('/api/v1/plugins/me/ui');
    return response.data;
  }

  /**
   * Run the tool behind one view.
   *
   * Scoped to a declared view rather than taking a tool name, which is what
   * keeps a rendered page from being able to call anything it likes: the
   * arguments come from the manifest, not from here.
   */
  async readPluginViewData(
    slug: string,
    viewId: string
  ): Promise<{ data: unknown; static: boolean }> {
    const response = await this.client.post(
      `/api/v1/plugins/me/views/${encodeURIComponent(slug)}/${encodeURIComponent(
        viewId
      )}/data`
    );
    return response.data;
  }

  /** Exactly what this user's enabled plugins currently offer an agent. */
  async getMyContributedTools(): Promise<ContributedToolsResponse> {
    const response = await this.client.get('/api/v1/plugins/me/tools');
    return response.data;
  }

  /** Start a research campaign. The chat's campaign widget posts here after
   *  the person has reviewed what the assistant drafted. */
  async createResearchCampaign(payload: {
    name: string;
    goal: string;
    items: { title: string; detail?: string }[];
    max_jobs?: number;
    job_template?: Record<string, any>;
    plan_approval?: { max_stages: number; max_minutes: number } | null;
  }): Promise<ResearchCampaign> {
    const response = await this.client.post('/api/v1/research/campaigns', payload);
    return response.data;
  }

  async listResearchCampaigns(params?: {
    status?: string;
    limit?: number;
    offset?: number;
  }): Promise<{ items: ResearchCampaign[]; total: number }> {
    const response = await this.client.get('/api/v1/research/campaigns', { params });
    return response.data;
  }

  async getResearchCampaign(campaignId: string): Promise<ResearchCampaign> {
    const response = await this.client.get(`/api/v1/research/campaigns/${campaignId}`);
    return response.data;
  }

  async actionResearchCampaign(campaignId: string, action: ResearchCampaignAction): Promise<ResearchCampaign> {
    const response = await this.client.post(
      `/api/v1/research/campaigns/${encodeURIComponent(campaignId)}/action`,
      { action }
    );
    return response.data;
  }

  async saveContextPackAsNote(traceId: string): Promise<ResearchNote> {
    const response = await this.client.post(
      `/api/v1/research-notes/context-packs/${encodeURIComponent(traceId)}`
    );
    return response.data;
  }

  async createResearchNote(data: {
    title: string;
    content_markdown: string;
    tags?: string[];
    source_synthesis_job_id?: string;
    source_document_ids?: string[];
    structured_payload?: Record<string, any>;
  }): Promise<ResearchNote> {
    const response = await this.client.post('/api/v1/research-notes', data);
    return response.data;
  }

  async saveSynthesisJobAsResearchNote(jobId: string, data?: {
    title?: string;
    tags?: string[];
    target_note_id?: string;
  }): Promise<ResearchNote> {
    const response = await this.client.post(`/api/v1/synthesis/${jobId}/save-as-note`, data || {});
    return response.data;
  }

  async reviewSynthesisJob(jobId: string, data: {
    outcome_status: 'dismissed' | string;
    outcome_note?: string;
  }): Promise<SynthesisJob> {
    const response = await this.client.post(`/api/v1/synthesis/${jobId}/review`, data);
    return response.data;
  }

  async listResearchNotes(params?: {
    q?: string;
    tag?: string;
    limit?: number;
    offset?: number;
    include_attribution_details?: boolean;
  }): Promise<ResearchNoteListResponse> {
    const response = await this.client.get('/api/v1/research-notes', { params });
    return response.data;
  }

  async getResearchNote(noteId: string): Promise<ResearchNote> {
    const response = await this.client.get(`/api/v1/research-notes/${noteId}`);
    return response.data;
  }

  async updateResearchNote(
    noteId: string,
    data: { title?: string; content_markdown?: string; tags?: string[]; structured_payload?: Record<string, any> }
  ): Promise<ResearchNote> {
    const response = await this.client.patch(`/api/v1/research-notes/${noteId}`, data);
    return response.data;
  }

  async enforceResearchNoteCitations(
    noteId: string,
    data?: {
      policy?: 'sentence' | 'paragraph';
      update_content?: boolean;
      append_bibliography?: boolean;
      max_sources?: number;
      max_source_chars?: number;
      max_note_chars?: number;
      use_vector_snippets?: boolean;
      chunks_per_source?: number;
      chunk_max_chars?: number;
      chunk_query?: string;
      strict?: boolean;
      max_uncited_examples?: number;
      document_ids?: string[];
    }
  ): Promise<ResearchNote> {
    const response = await this.client.post(`/api/v1/research-notes/${noteId}/enforce-citations`, data || {});
    return response.data;
  }

  async lintResearchNoteCitations(
    noteId: string,
    data?: { max_sources?: number; max_uncited_examples?: number; document_ids?: string[] }
  ): Promise<ResearchNote> {
    const response = await this.client.post(`/api/v1/research-notes/${noteId}/lint-citations`, data || {});
    return response.data;
  }

  async lintRecentResearchNotes(data?: {
    window_hours?: number;
    max_notes?: number;
    max_sources?: number;
    max_uncited_examples?: number;
  }): Promise<{ processed: number; updated: number; skipped: number; missing_sources: number }> {
    const response = await this.client.post(`/api/v1/research-notes/lint-recent`, data || {});
    return response.data;
  }

  async deleteResearchNote(noteId: string): Promise<void> {
    await this.client.delete(`/api/v1/research-notes/${noteId}`);
  }

  // ==================== Experiments ====================

  async generateExperimentPlan(data: ExperimentPlanGenerateRequest): Promise<ExperimentPlan> {
    const response = await this.client.post('/api/v1/experiments/plans/generate', data);
    return response.data;
  }

  async listBenchmarkSuites(trackType: string = 'compiler'): Promise<BenchmarkSuiteListResponse> {
    const response = await this.client.get('/api/v1/experiments/benchmark-suites', { params: { track_type: trackType } });
    return response.data;
  }

  async getBenchmarkSuite(suiteId: string): Promise<BenchmarkSuite> {
    const response = await this.client.get(`/api/v1/experiments/benchmark-suites/${suiteId}`);
    return response.data;
  }

  async listExperimentPlansForNote(noteId: string, limit: number = 20): Promise<ExperimentPlanListResponse> {
    const response = await this.client.get(`/api/v1/experiments/notes/${noteId}/plans`, { params: { limit } });
    return response.data;
  }

  async getExperimentPlan(planId: string): Promise<ExperimentPlan> {
    const response = await this.client.get(`/api/v1/experiments/plans/${planId}`);
    return response.data;
  }

  async updateExperimentPlan(planId: string, data: ExperimentPlanUpdateRequest): Promise<ExperimentPlan> {
    const response = await this.client.patch(`/api/v1/experiments/plans/${planId}`, data);
    return response.data;
  }

  async createExperimentRun(planId: string, data: ExperimentRunCreateRequest): Promise<ExperimentRun> {
    const response = await this.client.post(`/api/v1/experiments/plans/${planId}/runs`, data);
    return response.data;
  }

  async listExperimentRuns(planId: string): Promise<ExperimentRunListResponse> {
    const response = await this.client.get(`/api/v1/experiments/plans/${planId}/runs`);
    return response.data;
  }

  async updateExperimentRun(runId: string, data: ExperimentRunUpdateRequest): Promise<ExperimentRun> {
    const response = await this.client.patch(`/api/v1/experiments/runs/${runId}`, data);
    return response.data;
  }

  async startExperimentRun(runId: string, data: ExperimentRunStartRequest): Promise<ExperimentRunStartResponse> {
    const response = await this.client.post(`/api/v1/experiments/runs/${runId}/start`, data);
    return response.data;
  }

  async syncExperimentRun(runId: string): Promise<{ run: ExperimentRun }> {
    const response = await this.client.post(`/api/v1/experiments/runs/${runId}/sync`);
    return response.data;
  }

  async performExperimentRunAction(runId: string, data: ExperimentRunActionRequest): Promise<ExperimentRunActionResponse> {
    const response = await this.client.post(`/api/v1/experiments/runs/${runId}/action`, data);
    return response.data;
  }

  async appendExperimentRunToNote(runId: string): Promise<ResearchNote> {
    const response = await this.client.post(`/api/v1/experiments/runs/${runId}/append-to-note`);
    return response.data;
  }

  // ==================== Training Datasets ====================

  async createTrainingDataset(data: TrainingDatasetCreate): Promise<TrainingDataset> {
    const response = await this.client.post('/api/v1/training/datasets', data);
    return response.data;
  }

  async listTrainingDatasets(params?: {
    status?: string;
    dataset_type?: string;
    include_public?: boolean;
    page?: number;
    page_size?: number;
  }): Promise<TrainingDatasetListResponse> {
    const response = await this.client.get('/api/v1/training/datasets', { params });
    return response.data;
  }

  async getTrainingDataset(datasetId: string): Promise<TrainingDataset> {
    const response = await this.client.get(`/api/v1/training/datasets/${datasetId}`);
    return response.data;
  }

  async updateTrainingDataset(
    datasetId: string,
    data: Partial<TrainingDatasetCreate>
  ): Promise<TrainingDataset> {
    const response = await this.client.patch(`/api/v1/training/datasets/${datasetId}`, data);
    return response.data;
  }

  async deleteTrainingDataset(datasetId: string): Promise<void> {
    await this.client.delete(`/api/v1/training/datasets/${datasetId}`);
  }

  async addDatasetSamples(
    datasetId: string,
    samples: DatasetSampleCreate[]
  ): Promise<AddSamplesResponse> {
    const response = await this.client.post(
      `/api/v1/training/datasets/${datasetId}/samples`,
      samples
    );
    return response.data;
  }

  async getDatasetSamples(
    datasetId: string,
    params?: {
      page?: number;
      page_size?: number;
      flagged_only?: boolean;
    }
  ): Promise<DatasetSamplesResponse> {
    const response = await this.client.get(`/api/v1/training/datasets/${datasetId}/samples`, {
      params,
    });
    return response.data;
  }

  async validateDataset(datasetId: string): Promise<DatasetValidationResult> {
    const response = await this.client.post(`/api/v1/training/datasets/${datasetId}/validate`);
    return response.data;
  }

  async exportDataset(datasetId: string): Promise<{ file_path: string; file_size: number }> {
    const response = await this.client.post(`/api/v1/training/datasets/${datasetId}/export`);
    return response.data;
  }

  async getDatasetStats(datasetId: string): Promise<DatasetStats> {
    const response = await this.client.get(`/api/v1/training/datasets/${datasetId}/stats`);
    return response.data;
  }

  async generateDatasetFromDocuments(data: GenerateDatasetRequest): Promise<TrainingDataset> {
    const response = await this.client.post(
      '/api/v1/training/datasets/generate-from-documents',
      data
    );
    return response.data;
  }

  async flagDatasetSample(sampleId: string, reason: string): Promise<{ success: boolean }> {
    const response = await this.client.post(`/api/v1/training/datasets/${sampleId}/flag`, null, {
      params: { reason },
    });
    return response.data;
  }

  // ==================== Training Jobs ====================

  async createTrainingJob(data: TrainingJobCreate): Promise<TrainingJob> {
    const response = await this.client.post('/api/v1/training/jobs', data);
    return response.data;
  }

  // WebSocket connection for training job progress
  createTrainingJobProgressWebSocket(jobId: string): WebSocket {
    const token = localStorage.getItem('access_token');
    if (!token) {
      throw new Error('No authentication token found. Please log in.');
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/api/v1/training/jobs/${jobId}/progress?token=${encodeURIComponent(token)}`;
    console.log('Creating training job progress WebSocket connection to:', wsUrl);
    return new WebSocket(wsUrl);
  }

  async listTrainingJobs(params?: {
    status?: string;
    page?: number;
    page_size?: number;
  }): Promise<TrainingJobListResponse> {
    const response = await this.client.get('/api/v1/training/jobs', { params });
    return response.data;
  }

  async getTrainingJob(jobId: string): Promise<TrainingJobDetail> {
    const response = await this.client.get(`/api/v1/training/jobs/${jobId}`);
    return response.data;
  }

  async updateTrainingJob(
    jobId: string,
    data: Partial<{ name: string; description: string }>
  ): Promise<TrainingJob> {
    const response = await this.client.patch(`/api/v1/training/jobs/${jobId}`, data);
    return response.data;
  }

  async deleteTrainingJob(jobId: string): Promise<void> {
    await this.client.delete(`/api/v1/training/jobs/${jobId}`);
  }

  async startTrainingJob(jobId: string): Promise<TrainingJob> {
    const response = await this.client.post(`/api/v1/training/jobs/${jobId}/start`);
    return response.data;
  }

  async cancelTrainingJob(jobId: string): Promise<TrainingJob> {
    const response = await this.client.post(`/api/v1/training/jobs/${jobId}/cancel`);
    return response.data;
  }

  async getTrainingJobCheckpoints(jobId: string): Promise<{ checkpoints: TrainingCheckpoint[] }> {
    const response = await this.client.get(`/api/v1/training/jobs/${jobId}/checkpoints`);
    return response.data;
  }

  async getTrainingStats(): Promise<TrainingStatsResponse> {
    const response = await this.client.get('/api/v1/training/jobs/stats');
    return response.data;
  }

  async getAvailableBaseModels(): Promise<{ models: BaseModelInfo[] }> {
    const response = await this.client.get('/api/v1/training/jobs/base-models');
    return response.data;
  }

  async getAvailableTrainingBackends(): Promise<{
    backends: Array<{ name: string; display_name: string; is_available: boolean }>;
  }> {
    const response = await this.client.get('/api/v1/training/jobs/backends');
    return response.data;
  }

  // ==================== Model Registry ====================

  async listModelAdapters(params?: {
    status?: string;
    base_model?: string;
    is_deployed?: boolean;
    include_public?: boolean;
    page?: number;
    page_size?: number;
  }): Promise<ModelAdapterListResponse> {
    const response = await this.client.get('/api/v1/training/models', { params });
    return response.data;
  }

  async getModelAdapter(adapterId: string): Promise<ModelAdapter> {
    const response = await this.client.get(`/api/v1/training/models/${adapterId}`);
    return response.data;
  }

  async updateModelAdapter(
    adapterId: string,
    data: Partial<{
      name: string;
      display_name: string;
      description: string;
      is_public: boolean;
      tags: string[];
    }>
  ): Promise<ModelAdapter> {
    const response = await this.client.patch(`/api/v1/training/models/${adapterId}`, data);
    return response.data;
  }

  async deleteModelAdapter(adapterId: string): Promise<void> {
    await this.client.delete(`/api/v1/training/models/${adapterId}`);
  }

  async deployModelAdapter(
    adapterId: string,
    options?: { custom_name?: string; quantization?: string }
  ): Promise<ModelAdapter> {
    const response = await this.client.post(`/api/v1/training/models/${adapterId}/deploy`, options);
    return response.data;
  }

  async undeployModelAdapter(adapterId: string): Promise<ModelAdapter> {
    const response = await this.client.post(`/api/v1/training/models/${adapterId}/undeploy`);
    return response.data;
  }

  async getModelDeploymentStatus(adapterId: string): Promise<DeploymentStatusResponse> {
    const response = await this.client.get(
      `/api/v1/training/models/${adapterId}/deployment-status`
    );
    return response.data;
  }

  async testModelAdapter(
    adapterId: string,
    data: { prompt: string; max_tokens?: number; temperature?: number }
  ): Promise<TestAdapterResponse> {
    const response = await this.client.post(`/api/v1/training/models/${adapterId}/test`, data);
    return response.data;
  }

  async getModelAdapterStats(): Promise<ModelAdapterStats> {
    const response = await this.client.get('/api/v1/training/models/stats');
    return response.data;
  }

  async getDeployedModels(): Promise<{ models: string[] }> {
    const response = await this.client.get('/api/v1/training/models/deployed');
    return response.data;
  }

  // ==================== AI Hub Evals ====================

  async listTrainingEvalTemplates(): Promise<TrainingEvalTemplatesResponse> {
    const response = await this.client.get('/api/v1/training/evals/templates/enabled');
    return response.data;
  }

  async listAllTrainingEvalTemplates(): Promise<TrainingEvalTemplatesResponse> {
    const response = await this.client.get('/api/v1/training/evals/templates');
    return response.data;
  }

  async runTrainingEval(payload: { adapter_id: string; template_id: string; judge_model?: string | null }): Promise<TrainingEvalRunResponse> {
    const response = await this.client.post('/api/v1/training/evals/run', payload);
    return response.data;
  }

  // ==================== Admin: AI Hub Eval Templates ====================

  async getEnabledAIHubEvalTemplates(): Promise<{ enabled: string[]; raw?: string | null }> {
    const response = await this.client.get('/api/v1/admin/ai-hub/evals/enabled');
    return response.data;
  }

  async setEnabledAIHubEvalTemplates(payload: { enabled?: string[]; raw?: string }): Promise<{ ok: boolean; enabled: string[] }> {
    const response = await this.client.post('/api/v1/admin/ai-hub/evals/enabled', payload);
    return response.data;
  }

  // ==================== AI Hub Dataset Presets ====================

  async listEnabledDatasetPresets(): Promise<{ presets: Array<{ id: string; name: string; description: string; dataset_type: DatasetType }> }> {
    const response = await this.client.get('/api/v1/training/datasets/presets/enabled');
    return response.data;
  }

  async listAllDatasetPresets(): Promise<{ presets: Array<{ id: string; name: string; description: string; dataset_type: DatasetType }> }> {
    const response = await this.client.get('/api/v1/training/datasets/presets');
    return response.data;
  }

  async getEnabledAIHubDatasetPresets(): Promise<{ enabled: string[]; raw?: string | null }> {
    const response = await this.client.get('/api/v1/admin/ai-hub/datasets/presets/enabled');
    return response.data;
  }

  async setEnabledAIHubDatasetPresets(payload: { enabled?: string[]; raw?: string }): Promise<{ ok: boolean; enabled: string[] }> {
    const response = await this.client.post('/api/v1/admin/ai-hub/datasets/presets/enabled', payload);
    return response.data;
  }

  // ==================== LaTeX Studio ====================

  async getLatexStatus(): Promise<LatexStatusResponse> {
    const response = await this.client.get('/api/v1/latex/status', { suppressToast: true } as any);
    return response.data;
  }

  async compileLatex(payload: LatexCompileRequest): Promise<LatexCompileResponse> {
    const response = await this.client.post('/api/v1/latex/compile', payload);
    return response.data;
  }

  async latexCopilotSection(payload: LatexCopilotRequest): Promise<LatexCopilotResponse> {
    const response = await this.client.post('/api/v1/latex/copilot/section', payload);
    return response.data;
  }

  async latexCopilotFix(payload: LatexCopilotFixRequest): Promise<LatexCopilotFixResponse> {
    const response = await this.client.post('/api/v1/latex/copilot/fix', payload);
    return response.data;
  }

  async latexMathCopilot(payload: LatexMathCopilotRequest): Promise<LatexMathCopilotResponse> {
    const response = await this.client.post('/api/v1/latex/copilot/math', payload);
    return response.data;
  }

  async generateLatexCitationsFromDocuments(payload: LatexCitationsRequest): Promise<LatexCitationsResponse> {
    const response = await this.client.post('/api/v1/latex/citations/from-documents', payload);
    return response.data;
  }

  async listLatexProjects(params?: { limit?: number; offset?: number }): Promise<LatexProjectListResponse> {
    const query = new URLSearchParams();
    if (params?.limit) query.set('limit', String(params.limit));
    if (params?.offset) query.set('offset', String(params.offset));
    const suffix = query.toString() ? `?${query.toString()}` : '';
    const response = await this.client.get(`/api/v1/latex/projects${suffix}`);
    return response.data;
  }

  async createLatexProject(payload: LatexProjectCreateRequest): Promise<LatexProjectResponse> {
    const response = await this.client.post('/api/v1/latex/projects', payload);
    return response.data;
  }

  async getLatexProject(projectId: string): Promise<LatexProjectResponse> {
    const response = await this.client.get(`/api/v1/latex/projects/${projectId}`);
    return response.data;
  }

  async updateLatexProject(projectId: string, payload: LatexProjectUpdateRequest): Promise<LatexProjectResponse> {
    const response = await this.client.patch(`/api/v1/latex/projects/${projectId}`, payload);
    return response.data;
  }

  async applyLatexProjectUnifiedDiff(
    projectId: string,
    payload: LatexApplyUnifiedDiffRequest
  ): Promise<LatexApplyUnifiedDiffResponse> {
    const response = await this.client.post(`/api/v1/latex/projects/${projectId}/apply-unified-diff`, payload);
    return response.data;
  }

  async deleteLatexProject(projectId: string): Promise<void> {
    await this.client.delete(`/api/v1/latex/projects/${projectId}`);
  }

  async compileLatexProject(projectId: string, payload: LatexProjectCompileRequest): Promise<LatexProjectCompileResponse> {
    const response = await this.client.post(`/api/v1/latex/projects/${projectId}/compile`, payload);
    return response.data;
  }

  async publishLatexProject(projectId: string, payload: LatexProjectPublishRequest): Promise<LatexProjectPublishResponse> {
    const response = await this.client.post(`/api/v1/latex/projects/${projectId}/publish`, payload);
    return response.data;
  }

  async listLatexProjectFiles(projectId: string): Promise<LatexProjectFileListResponse> {
    const response = await this.client.get(`/api/v1/latex/projects/${projectId}/files`);
    return response.data;
  }

  async uploadLatexProjectFile(projectId: string, file: globalThis.File, replace: boolean = true): Promise<LatexProjectFileUploadResponse> {
    const data = new FormData();
    data.append('file', file);
    data.append('replace', replace ? 'true' : 'false');
    const response = await this.client.post(`/api/v1/latex/projects/${projectId}/files`, data, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  }

  async deleteLatexProjectFile(projectId: string, fileId: string): Promise<void> {
    await this.client.delete(`/api/v1/latex/projects/${projectId}/files/${fileId}`);
  }

  async createLatexProjectCompileJob(projectId: string, payload: LatexCompileJobCreateRequest): Promise<LatexCompileJobResponse> {
    const response = await this.client.post(`/api/v1/latex/projects/${projectId}/compile-jobs`, payload);
    return response.data;
  }

  async getLatexCompileJob(jobId: string): Promise<LatexCompileJobResponse> {
    const response = await this.client.get(`/api/v1/latex/compile-jobs/${jobId}`);
    return response.data;
  }

  async downloadLatexProjectZip(projectId: string, title?: string): Promise<void> {
    const response = await this.client.get(`/api/v1/latex/projects/${projectId}/export`, {
      responseType: 'blob',
    });
    const blob = new Blob([response.data], { type: 'application/zip' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const safeName = (title || 'latex_project').replace(/[^a-zA-Z0-9\s\-_]/g, '').trim().substring(0, 50) || 'latex_project';
    link.download = `${safeName}.zip`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

}

// Create singleton instance
export const apiClient = new ApiClient();
export default apiClient;
