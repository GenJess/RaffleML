/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        // VoltAgent palette — exact spec
        bg:           '#050507', // Abyss Black
        card:         '#0d0d0f',
        'card-hover': '#131316',
        surface:      '#101010', // Carbon Surface
        border:       '#3d3a39', // Warm Charcoal
        // Accent — Emerald Signal Green (used sparingly)
        accent: {
          DEFAULT: '#00d992',
          light:   '#2fd6a1',
          dim:     '#00b37a',
          glow:    'rgba(0, 217, 146, 0.12)',
        },
        // Alias cyan → emerald (used in components)
        cyan: {
          DEFAULT: '#00d992',
          glow:    'rgba(0, 217, 146, 0.10)',
        },
        // Text
        snow:  '#f2f2f2', // Primary text
        parch: '#b8b3b0', // Warm Parchment secondary
        steel: '#8b949e', // Tertiary muted
      },
      borderRadius: {
        none:  '0',
        sm:    '4px',
        DEFAULT: '6px',
        md:    '6px',
        lg:    '8px',
        xl:    '8px',
        '2xl': '10px',
        '3xl': '12px',
        full:  '9999px',
      },
      fontFamily: {
        heading: ['system-ui', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
        sans:    ['Inter', 'system-ui', 'sans-serif'],
        mono:    ['SFMono-Regular', 'JetBrains Mono', 'Fira Code', 'monospace'],
      },
      letterSpacing: {
        display: '-0.9px',
        tight:   '-0.65px',
        snug:    '-0.4px',
      },
      lineHeight: {
        display: '1.05',
        heading: '1.1',
        snug:    '1.25',
      },
      boxShadow: {
        // Warm Ambient — VoltAgent spec
        card:   '0 0 15px rgba(92, 88, 85, 0.18)',
        lift:   '0 20px 60px rgba(0, 0, 0, 0.65)',
        emerald:'0 0 14px rgba(0, 217, 146, 0.22)',
        inner:  'inset 0 1px 0 rgba(255,255,255,0.04)',
      },
      animation: {
        'pulse-slow':  'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'fade-in':     'fadeIn 0.35s ease-out',
        'slide-up':    'slideUp 0.4s ease-out',
        'marquee':     'marquee 30s linear infinite',
      },
      keyframes: {
        fadeIn:  { '0%': { opacity: '0' }, '100%': { opacity: '1' } },
        slideUp: { '0%': { opacity: '0', transform: 'translateY(12px)' }, '100%': { opacity: '1', transform: 'translateY(0)' } },
        marquee: { '0%': { transform: 'translateX(0)' }, '100%': { transform: 'translateX(-50%)' } },
      },
      backgroundImage: {
        'grid-warm': `url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%233d3a39' fill-opacity='0.12'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E")`,
      },
    },
  },
  plugins: [],
}
