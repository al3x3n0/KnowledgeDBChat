import React, { createContext, useContext, useLayoutEffect, useState } from 'react';

export type ThemePreference = 'light' | 'dark' | 'system';
const storageKey = 'kdb.theme';

function readPreference(): ThemePreference {
  try {
    const value = window.localStorage.getItem(storageKey);
    if (value === 'light' || value === 'dark') return value;
  } catch {
    // Private browsing can block storage.
  }
  return 'system';
}

const ThemeContext = createContext<{
  preference: ThemePreference;
  setPreference: (next: ThemePreference) => void;
} | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [preference, setMode] = useState(readPreference);

  useLayoutEffect(() => {
    const media = preference === 'system' ? window.matchMedia?.('(prefers-color-scheme: dark)') : null;
    const apply = () => {
      const theme = preference === 'system' ? (media?.matches ? 'dark' : 'light') : preference;
      const root = document.documentElement;
      root.dataset.theme = theme;
      root.style.colorScheme = theme;
      const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
      if (meta) meta.content = getComputedStyle(root).backgroundColor;
    };
    apply();
    if (!media) return;
    if (media.addEventListener) {
      media.addEventListener('change', apply);
      return () => media.removeEventListener('change', apply);
    }
    // Older WebKit uses the original MediaQueryList event API.
    media.addListener?.(apply);
    return () => media.removeListener?.(apply);
  }, [preference]);

  useLayoutEffect(() => {
    const sync = (event: StorageEvent) => {
      if (event.key === storageKey || event.key === null) setMode(readPreference());
    };
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, []);

  const setPreference = (next: ThemePreference) => {
    setMode(next);
    try {
      window.localStorage.setItem(storageKey, next);
    } catch {
      // The choice still applies for the lifetime of this tab.
    }
  };

  return (
    <ThemeContext.Provider value={{ preference, setPreference }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const theme = useContext(ThemeContext);
  if (!theme) throw new Error('useTheme must be used within a ThemeProvider');
  return theme;
}
