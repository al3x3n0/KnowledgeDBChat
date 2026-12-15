import { readFileSync } from 'fs';
import { join } from 'path';
import postcss, { Rule } from 'postcss';
import tailwindcss from 'tailwindcss';

const config = require('../../../tailwind.config.js');
const rules: Rule[] = [];

// Compile the real base styles with the forms and typography plugins enabled.
// jsdom alone does not resolve CSS variable colors or load Tailwind.
beforeAll(async () => {
  const from = join(__dirname, '../../index.css');
  const result = await postcss([tailwindcss({
    ...config,
    content: [{ raw: 'bg-white bg-primary-600 bg-primary-700 text-white prose to-white' }],
  })]).process(readFileSync(from, 'utf8'), { from });
  result.root.walkRules(rule => { rules.push(rule); });
  expect(result.css).not.toContain('<alpha-value>');
});

function declarations(rule: Rule) {
  const values: Record<string, string> = {};
  rule.walkDecls(decl => { values[decl.prop] = decl.value; });
  return values;
}

function styles(selector: string) {
  return declarations(rules.find(rule => rule.selector === selector)!);
}

function luminance(rgb: string) {
  const [r, g, b] = rgb.split(' ').map(value => {
    const channel = Number(value) / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string) {
  const values = [luminance(a), luminance(b)];
  return (Math.max(...values) + 0.05) / (Math.min(...values) + 0.05);
}

it('pairs text, caret and background after the forms plugin, including inputs without a type', () => {
  const fields = rules.filter(rule => rule.selectors.includes('textarea') &&
    rule.selectors.includes('select') && rule.selector.includes('input'));
  const field = fields[fields.length - 1];
  expect(field.selector).toContain('input:where(:not(');
  expect(declarations(field)).toMatchObject({
    color: expect.stringContaining('var(--gray-900)'),
    'background-color': expect.stringContaining('var(--field)'),
    'caret-color': 'currentColor',
  });
  expect(styles('.bg-white')['background-color']).toContain('var(--surface)');
  expect(styles('.to-white')['--tw-gradient-to']).toContain('var(--surface)');
  expect(styles('.text-white').color).toContain('255 255 255');
});

it.each(['.bg-primary-600', '.bg-primary-700'])('keeps white button labels readable on %s', selector => {
  const fill = styles(selector)['background-color'].match(/rgb\((\d+ \d+ \d+)/)?.[1];
  expect(fill).toBeDefined();
  expect(contrast('255 255 255', fill!)).toBeGreaterThanOrEqual(4.5);
});

it.each(['light', 'dark'])('keeps field text, hints, edges and notices legible in %s mode', mode => {
  const theme = styles(mode === 'light' ? ':root' : ':root[data-theme="dark"]');
  expect(theme['color-scheme']).toBe(mode);
  for (const surface of ['--field', '--surface', '--gray-50', '--gray-100']) {
    for (const ink of ['--gray-900', '--gray-400', '--gray-600', '--primary-700', '--red-text']) {
      expect(contrast(theme[ink], theme[surface])).toBeGreaterThanOrEqual(4.5);
    }
    expect(contrast(theme['--field-border'], theme[surface])).toBeGreaterThanOrEqual(3);
    expect(contrast(theme['--primary-600'], theme[surface])).toBeGreaterThanOrEqual(3);
  }
  for (const key of Object.keys(theme).filter(name => name.endsWith('-text'))) {
    expect(contrast(theme[key], theme[key.replace('-text', '-100')])).toBeGreaterThanOrEqual(4.5);
  }
});
