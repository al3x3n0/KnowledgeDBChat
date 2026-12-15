import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from 'react-query';
import SettingsPage from '../SettingsPage';
import { NotificationPreferences } from '../../types';
import { ThemeProvider } from '../../contexts/ThemeContext';

const mockUpdatePreferences = jest.fn().mockResolvedValue(undefined);
const mockUpdateUser = jest.fn();
const mockUpdateMyProfile = jest.fn();
const mockAccount = { role: 'user', auth_provider: 'local' };

const preferences: NotificationPreferences = {
  id: 'prefs-1',
  user_id: 'user-1',
  notify_document_processing: true,
  notify_document_errors: true,
  notify_sync_complete: true,
  notify_ingestion_complete: true,
  notify_transcription_complete: true,
  notify_summarization_complete: true,
  notify_research_note_citation_issues: true,
  notify_experiment_run_updates: true,
  notify_hypothesis_reevaluation_updates: true,
  notify_queue_urgency_alerts: true,
  notify_follow_up_outcome_alerts: true,
  notify_policy_guardrail_alerts: true,
  notify_autonomy_budget_alerts: true,
  notify_customer_autonomy_budget_alerts: true,
  research_note_citation_coverage_threshold: 0.7,
  research_note_citation_notify_cooldown_hours: 12,
  queue_urgency_alert_reminder_cooldown_hours: 6,
  research_note_citation_notify_on_unknown_keys: true,
  research_note_citation_notify_on_low_coverage: true,
  research_note_citation_notify_on_missing_bibliography: true,
  notify_maintenance: true,
  notify_quota_warnings: true,
  notify_admin_broadcasts: true,
  notify_mentions: true,
  notify_shares: true,
  notify_comments: true,
  play_sound: false,
  show_desktop_notification: false,
  created_at: '2026-03-12T12:00:00Z',
  updated_at: '2026-03-12T12:00:00Z',
};

jest.mock('../../contexts/AuthContext', () => ({
  useAuth: () => ({
    user: {
      id: 'user-1',
      username: 'alex',
      email: 'alex@example.com',
      full_name: 'Alex Example',
      ...mockAccount,
      is_active: true,
      is_verified: true,
      created_at: '2026-03-01T12:00:00Z',
    },
    updateUser: mockUpdateUser,
  }),
}));

jest.mock('../../contexts/NotificationContext', () => ({
  useNotifications: () => ({
    preferences,
    updatePreferences: (...args: any[]) => mockUpdatePreferences(...args),
    isLoading: false,
    notifications: [],
    unreadCount: 0,
    fetchNotifications: jest.fn(),
    markAsRead: jest.fn(),
    markAllAsRead: jest.fn(),
    dismissNotification: jest.fn(),
    refreshUnreadCount: jest.fn(),
  }),
}));

jest.mock('../../services/api', () => ({
  apiClient: { updateMyProfile: (...args: unknown[]) => mockUpdateMyProfile(...args) },
}));

jest.mock('react-hot-toast', () => ({
  __esModule: true,
  default: {
    success: jest.fn(),
    error: jest.fn(),
  },
}));

function renderTab(tab: string) {
  return render(
    <MemoryRouter
      initialEntries={[`/settings?tab=${tab}`]}
      future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
    >
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <Routes>
            <Route path="/settings" element={<SettingsPage />} />
          </Routes>
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  );
}

describe('SettingsPage', () => {
  beforeEach(() => {
    mockAccount.role = 'user';
    mockAccount.auth_provider = 'local';
  });

  it('applies the appearance choice immediately', () => {
    renderTab('appearance');
    fireEvent.click(screen.getByRole('radio', { name: 'Dark' }));
    expect(document.documentElement).toHaveAttribute('data-theme', 'dark');
    fireEvent.click(screen.getByRole('radio', { name: 'Light' }));
    expect(document.documentElement).toHaveAttribute('data-theme', 'light');
    expect(localStorage.getItem('kdb.theme')).toBe('light');
  });

  it('allows editing and saving the full name without changing identity fields', async () => {
    const updated = { id: 'user-1', full_name: 'Alex Doe' };
    mockUpdateMyProfile.mockResolvedValueOnce(updated);
    renderTab('profile');
    expect(screen.getByLabelText('Username')).toBeDisabled();
    expect(screen.getByLabelText('Email')).toBeDisabled();
    const save = screen.getByRole('button', { name: 'Save Changes' });
    expect(save).toBeDisabled();
    const field = screen.getByLabelText('Full Name');
    fireEvent.change(field, { target: { value: 'Alex Doe ' } });
    expect(field).toHaveValue('Alex Doe ');
    fireEvent.click(save);
    await waitFor(() => expect(mockUpdateUser).toHaveBeenCalledWith(updated));
    expect(mockUpdateMyProfile).toHaveBeenCalledWith({ full_name: 'Alex Doe' });
  });

  it('keeps a rejected name editable and shows the reason', async () => {
    mockUpdateMyProfile.mockRejectedValueOnce({ response: { data: { detail: 'Managed by directory' } } });
    renderTab('profile');
    const field = screen.getByLabelText('Full Name');
    fireEvent.change(field, { target: { value: 'Unsaved' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    expect(await screen.findByText('Managed by directory')).toBeInTheDocument();
    expect(field).toHaveValue('Unsaved');
    expect(field).toBeEnabled();
    expect(mockUpdateUser).not.toHaveBeenCalled();
  });

  it('explains directory-managed fields before a user tries to edit them', async () => {
    mockAccount.auth_provider = 'ldap';
    renderTab('profile');
    expect(screen.getByLabelText('Full Name')).toBeDisabled();
    expect(screen.getByText(/manages your name/i)).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Save Changes' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Security' }));
    expect(await screen.findByText(/change your password in your organization/i)).toBeVisible();
    expect(screen.queryByLabelText('Current Password')).not.toBeInTheDocument();
  });

  it('shows viewers why the full name is read-only', () => {
    mockAccount.role = 'viewer';
    renderTab('profile');
    expect(screen.getByLabelText('Full Name')).toBeDisabled();
    expect(screen.getByText(/read-only access/i)).toBeVisible();
  });

  it('lets users clear a numeric preference before typing its replacement', async () => {
    renderTab('notifications');
    const field = screen.getByRole('spinbutton', { name: /coverage threshold/i });
    fireEvent.change(field, { target: { value: '' } });
    expect(field).toHaveValue(null);
    fireEvent.change(field, { target: { value: '0.85' } });
    fireEvent.click(screen.getByRole('button', { name: /save preferences/i }));
    await waitFor(() => expect(mockUpdatePreferences).toHaveBeenCalledWith(expect.objectContaining({
      research_note_citation_coverage_threshold: 0.85,
    })));
  });

  it('saves the experiment run notification preference', async () => {
    renderTab('notifications');

    expect(screen.getByText('Notification Preferences')).toBeInTheDocument();

    const experimentRunsCheckbox = screen.getByRole('checkbox', { name: /experiment runs/i });
    expect(experimentRunsCheckbox).toBeChecked();

    fireEvent.click(experimentRunsCheckbox);
    fireEvent.click(screen.getByRole('button', { name: /save preferences/i }));

    await waitFor(() => {
      expect(mockUpdatePreferences).toHaveBeenCalledTimes(1);
    });

    expect(mockUpdatePreferences).toHaveBeenCalledWith(
      expect.objectContaining({
        notify_experiment_run_updates: false,
      }),
    );
  });
});
