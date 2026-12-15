import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import ThemePicker from '../../components/common/ThemePicker';
import { ThemeProvider } from '../ThemeContext';

const root = document.documentElement;
const matchMedia = window.matchMedia;
let device: MediaQueryList;

beforeEach(() => {
  localStorage.clear();
  device = Object.assign(new EventTarget(), { matches: true }) as MediaQueryList;
  window.matchMedia = jest.fn(() => device);
});

afterEach(() => {
  jest.restoreAllMocks();
  window.matchMedia = matchMedia;
  localStorage.clear();
  delete root.dataset.theme;
  root.style.colorScheme = '';
});

function setDeviceDark(matches: boolean) {
  Object.assign(device, { matches });
  act(() => { device.dispatchEvent(new Event('change')); });
}

function renderPicker() {
  return render(<ThemeProvider><ThemePicker compact /><ThemePicker /></ThemeProvider>);
}

it('follows device changes by default and resumes following after a manual choice', () => {
  localStorage.setItem('kdb.theme', 'invalid');
  const { unmount } = renderPicker();
  expect(window.matchMedia).toHaveBeenCalledWith('(prefers-color-scheme: dark)');
  expect(screen.getAllByRole('radio', { name: 'System', checked: true })).toHaveLength(2);
  expect(root).toHaveAttribute('data-theme', 'dark');
  setDeviceDark(false);
  expect(root.style.colorScheme).toBe('light');

  fireEvent.click(screen.getAllByRole('radio', { name: 'Dark' })[0]);
  expect(screen.getAllByRole('radio', { name: 'Dark', checked: true })).toHaveLength(2);
  expect(localStorage.getItem('kdb.theme')).toBe('dark');
  unmount();
  renderPicker();
  setDeviceDark(true);
  setDeviceDark(false);
  expect(root).toHaveAttribute('data-theme', 'dark');
  fireEvent.click(screen.getAllByRole('radio', { name: 'System' })[1]);
  expect(root).toHaveAttribute('data-theme', 'light');
  setDeviceDark(true);
  expect(root).toHaveAttribute('data-theme', 'dark');
});

it('synchronizes changes and resets from other tabs', () => {
  renderPicker();
  localStorage.setItem('kdb.theme', 'light');
  fireEvent(window, new StorageEvent('storage', { key: 'kdb.theme', newValue: 'light' }));
  expect(root).toHaveAttribute('data-theme', 'light');
  localStorage.clear();
  fireEvent(window, new StorageEvent('storage', { key: null }));
  expect(root).toHaveAttribute('data-theme', 'dark');
});

it('allows theme changes even when browser storage is blocked', () => {
  const blocked = () => { throw new DOMException('Storage blocked'); };
  jest.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
  jest.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
  renderPicker();
  expect(root).toHaveAttribute('data-theme', 'dark');
  fireEvent.click(screen.getAllByRole('radio', { name: 'Light' })[0]);
  expect(root).toHaveAttribute('data-theme', 'light');
});
