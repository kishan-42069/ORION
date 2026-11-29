import type { Config } from 'tailwindcss'

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: {
          main:    '#090909',
          sidebar: '#101010',
          card:    '#191919',
          input:   '#252525',
        },
        'tx-primary':   '#F5F5F5',
        'tx-secondary': '#929292',
        line:   '#292929',
        accent: '#2DD4BF',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
} satisfies Config
