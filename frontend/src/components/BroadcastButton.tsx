import React, { useState } from "react";
import { useReducedMotionPref } from "../hooks/useReducedMotion";

interface BroadcastButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "danger" | "ghost";
  children: React.ReactNode;
}

export const BroadcastButton: React.FC<BroadcastButtonProps> = ({
  variant = "primary",
  className = "",
  children,
  onClick,
  disabled,
  ...rest
}) => {
  const reducedMotion = useReducedMotionPref();
  const [ripples, setRipples] = useState<Array<{ id: number; x: number; y: number }>>([]);

  const handleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    if (!disabled && !reducedMotion) {
      const rect = e.currentTarget.getBoundingClientRect();
      const id = Date.now() + Math.random();
      setRipples((prev) => [...prev.slice(-3), { id, x: e.clientX - rect.left, y: e.clientY - rect.top }]);
      setTimeout(() => {
        setRipples((prev) => prev.filter((r) => r.id !== id));
      }, 520);
    }
    onClick?.(e);
  };

  const styles = {
    primary:
      "bg-electric-blue hover:bg-blue-700 text-white border border-floodlight-cyan/50 hover:shadow-scan",
    secondary:
      "bg-stadium-elevated hover:bg-slate-800 text-slate-100 border border-slate-600/70 hover:border-floodlight-cyan/60",
    danger:
      "bg-leather-red hover:bg-red-700 text-white border border-red-400/50",
    ghost:
      "bg-transparent hover:bg-slate-800/70 text-slate-200 border border-slate-700/60 hover:border-floodlight-cyan/40",
  }[variant];

  return (
    <button
      type={rest.type || "button"}
      disabled={disabled}
      onClick={handleClick}
      className={`relative inline-flex items-center justify-center gap-2 overflow-hidden rounded-md px-4 py-2 text-sm font-semibold tracking-wide transition-all duration-150 active:translate-y-px disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-floodlight-cyan ${styles} ${className}`}
      {...rest}
    >
      {ripples.map((r) => (
        <span
          key={r.id}
          style={{ left: r.x, top: r.y }}
          className="pointer-events-none absolute h-24 w-24 -translate-x-1/2 -translate-y-1/2 animate-ping rounded-full bg-gold/30"
          aria-hidden="true"
        />
      ))}
      <span className="relative z-10 inline-flex items-center gap-2">{children}</span>
    </button>
  );
};
