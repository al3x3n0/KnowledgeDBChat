const colors = require('tailwindcss/colors');
const plugin = require('tailwindcss/plugin');

// Keep Tailwind's opacity modifiers (e.g. bg-primary-500/10) working with
// runtime colors. Each pair declares the light and dark values together.
const light = { colorScheme: 'light' };
const dark = { colorScheme: 'dark' };
function pair(name, day, night) {
  const rgb = (hex) => hex.slice(1).match(/../g).map(part => parseInt(part, 16)).join(' ');
  light[`--${name}`] = rgb(day);
  dark[`--${name}`] = rgb(night);
  return `rgb(var(--${name}) / <alpha-value>)`;
}

// Low shades are surfaces and edges. High shades are foregrounds.
const gray = {
  50: pair('gray-50', '#f6f8fa', '#10171e'),
  100: pair('gray-100', '#eef2f6', '#1e2a35'),
  200: pair('gray-200', '#dfe5eb', '#2e3c49'),
  300: pair('gray-300', '#c2cdd7', '#465766'),
  400: pair('gray-400', '#576779', '#a1b1bf'),
  500: pair('gray-500', '#526173', '#b0bfcd'),
  600: pair('gray-600', '#435367', '#c1cfdb'),
  700: pair('gray-700', '#344255', '#d4dfe8'),
  800: pair('gray-800', '#223044', '#e5edf4'),
  900: pair('gray-900', '#142235', '#f3f7fb'),
};
const primary = {
  50: pair('primary-50', '#effbf6', '#102c2a'),
  100: pair('primary-100', '#d8f5ea', '#153c36'),
  200: pair('primary-200', '#a4e5ce', '#20574d'),
  300: pair('primary-300', '#70d2b3', '#2c7867'),
  400: pair('primary-400', '#239878', '#3eac91'),
  500: pair('primary-500', '#078066', '#42cfaa'),
  600: pair('primary-600', '#026b55', '#59dab5'),
  700: pair('primary-700', '#005744', '#73e7c5'),
  800: pair('primary-800', '#064839', '#9bf1d8'),
  900: pair('primary-900', '#063b30', '#cafbea'),
};

// Status badges, notices and links use the same hues across the app.
// Their tinted surfaces and ink change together. Solid fills carry white text.
const tints = {};
const ink = {};
const fills = {};
for (const hue of [
  'red', 'rose', 'orange', 'amber', 'yellow', 'lime', 'green', 'emerald',
  'teal', 'cyan', 'sky', 'blue', 'indigo', 'violet', 'purple', 'fuchsia',
]) {
  const scale = colors[hue];
  tints[hue] = {
    50: pair(`${hue}-50`, scale[50], scale[950]),
    100: pair(`${hue}-100`, scale[100], scale[900]),
    200: pair(`${hue}-200`, scale[200], scale[800]),
    300: pair(`${hue}-300`, scale[300], scale[700]),
  };
  const text = pair(`${hue}-text`, scale[800], scale[200]);
  const strong = pair(`${hue}-strong`, scale[900], scale[100]);
  ink[hue] = {
    100: text, 200: text, 300: text, 400: text, 500: text, 600: text,
    700: text, 800: strong, 900: strong, 950: strong,
  };
  fills[hue] = { 600: scale[700], 700: scale[800] };
}

/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: ['selector', '[data-theme="dark"]'],
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        ...tints,
        gray,
        primary,
        surface: pair('surface', '#ffffff', '#19242e'),
        field: pair('field', '#ffffff', '#111b24'),
        'field-border': pair('field-border', '#748394', '#738799'),
      },
      backgroundColor: {
        ...fills,
        // Existing bg-white panels and dialogs share the surface token.
        white: 'rgb(var(--surface) / <alpha-value>)',
        primary: { 600: '#078166', 700: '#035b49' },
        gray: { 600: colors.slate[600], 700: colors.slate[700], 900: colors.slate[900] },
      },
      gradientColorStops: { white: 'rgb(var(--surface) / <alpha-value>)' },
      textColor: {
        ...ink,
        gray: { 50: colors.gray[50], 300: gray[400] },
        primary: { 500: primary[600] },
      },
      fontFamily: {
        // One family, two voices. `sans` carries prose and chrome; `mono` is
        // reserved for things that are literally values — measurements, ids,
        // timestamps, paths — so monospace means something instead of being
        // the default everything inherited.
        sans: ['IBM Plex Sans', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['IBM Plex Mono', 'Monaco', 'Consolas', 'monospace'],
      },
      boxShadow: {
        'level-0': 'none',
        'level-1': '0 1px 3px rgb(0 10 24 / 0.09)',
        'level-2': '0 4px 12px -3px rgb(0 10 24 / 0.16), 0 1px 3px rgb(0 10 24 / 0.09)',
        'level-3': '0 16px 40px -8px rgb(0 10 24 / 0.24), 0 4px 12px rgb(0 10 24 / 0.12)',
        'accent-glow': '0 0 0 3px rgb(var(--primary-500) / 0.18)',
      },
      transitionDuration: {
        // Three speeds, so timing is a decision rather than a default.
        // 120: something under the cursor answering. 180: a state change.
        // 240: something arriving or leaving.
        'fast': '120ms',
        'base': '180ms',
        'slow': '240ms',
      },
      transitionTimingFunction: {
        // Standard easing for anything that moves under a pointer, and a
        // gentler out-curve for things that enter.
        'ui': 'cubic-bezier(0.4, 0, 0.2, 1)',
        'enter': 'cubic-bezier(0.16, 1, 0.3, 1)',
      },
      animation: {
        'fade-in': 'fadeIn 0.5s ease-in-out',
        'slide-up': 'slideUp 0.3s ease-out',
        'pulse-dot': 'pulseDot 1.5s infinite',
        // Entrances, on the gentler curve.
        'rise-in': 'riseIn 240ms cubic-bezier(0.16, 1, 0.3, 1)',
        'scale-in': 'scaleIn 180ms cubic-bezier(0.16, 1, 0.3, 1)',
        // A live process, without the jitter of a spinner.
        'breathe': 'breathe 2.4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'shimmer': 'shimmer 1.6s linear infinite',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { transform: 'translateY(10px)', opacity: '0' },
          '100%': { transform: 'translateY(0)', opacity: '1' },
        },
        pulseDot: {
          '0%, 20%': { transform: 'scale(1)', opacity: '1' },
          '50%': { transform: 'scale(1.2)', opacity: '0.7' },
          '80%, 100%': { transform: 'scale(1)', opacity: '1' },
        },
        riseIn: {
          '0%': { transform: 'translateY(6px)', opacity: '0' },
          '100%': { transform: 'translateY(0)', opacity: '1' },
        },
        scaleIn: {
          '0%': { transform: 'scale(0.97)', opacity: '0' },
          '100%': { transform: 'scale(1)', opacity: '1' },
        },
        breathe: {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0.55' },
        },
        // Sweeps a highlight across a skeleton placeholder.
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
      },
      // The typography plugin defaults to fixed light-mode colors.
      typography: {
        DEFAULT: {
          css: {
            '--tw-prose-body': 'rgb(var(--gray-800))',
            '--tw-prose-headings': 'rgb(var(--gray-900))',
            '--tw-prose-lead': 'rgb(var(--gray-700))',
            '--tw-prose-links': 'rgb(var(--primary-700))',
            '--tw-prose-bold': 'rgb(var(--gray-900))',
            '--tw-prose-counters': 'rgb(var(--gray-600))',
            '--tw-prose-bullets': 'rgb(var(--gray-500))',
            '--tw-prose-hr': 'rgb(var(--gray-300))',
            '--tw-prose-quotes': 'rgb(var(--gray-700))',
            '--tw-prose-quote-borders': 'rgb(var(--gray-400))',
            '--tw-prose-captions': 'rgb(var(--gray-600))',
            '--tw-prose-kbd': 'rgb(var(--gray-900))',
            '--tw-prose-code': 'rgb(var(--gray-900))',
            '--tw-prose-pre-code': 'rgb(var(--gray-800))',
            '--tw-prose-pre-bg': 'rgb(var(--gray-100))',
            '--tw-prose-th-borders': 'rgb(var(--gray-400))',
            '--tw-prose-td-borders': 'rgb(var(--gray-300))',
          },
        },
      },
    },
  },
  plugins: [
    require('@tailwindcss/forms'),
    require('@tailwindcss/typography'),
    plugin(({ addBase }) => addBase({ ':root': light, ':root[data-theme="dark"]': dark })),
  ],
}
