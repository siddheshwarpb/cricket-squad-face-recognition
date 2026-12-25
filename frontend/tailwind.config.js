/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        "stadium-navy": "#0F2042",
        "stadium-panel": "#172E59",
        "stadium-elevated": "#203C70",
        "floodlight-cyan": "#00D4FF",
        "electric-blue": "#1262C4",
        saffron: "#FF9933",
        gold: "#FFD166",
        "turf-green": "#166534",
        "leather-red": "#B91C1C",
      },
      fontFamily: {
        display: ['"Barlow Condensed"', "system-ui", "sans-serif"],
        sans: ['"Inter"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "monospace"],
      },
      boxShadow: {
        scan: "0 0 24px rgba(0, 212, 255, 0.35)",
        broadcast: "0 12px 32px rgba(2, 6, 18, 0.65)",
      },
    },
  },
  plugins: [],
};
