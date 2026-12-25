import React, { useEffect, useRef } from "react";
import { useReducedMotionPref } from "../hooks/useReducedMotion";

interface CricketCursorProps {
  enabled: boolean;
  isLoading: boolean;
}

interface Spark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
}

/**
 * Custom cricket-themed pointer cursor (Loop 6.4):
 * - Default: miniature stitched leather ball rotating with pointer velocity
 * - Over buttons/cards: miniature wooden cricket bat; swings on click with golden seam sparks
 * - Loading: spinning ball + flashing LED stump bails
 * Uses requestAnimationFrame & direct DOM transforms with zero React re-renders per pointer move.
 */
export const CricketCursor: React.FC<CricketCursorProps> = ({ enabled, isLoading }) => {
  const reducedMotion = useReducedMotionPref();
  const rootRef = useRef<HTMLDivElement>(null);
  const ballRef = useRef<HTMLDivElement>(null);
  const batRef = useRef<HTMLDivElement>(null);
  const loaderRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const isTouch =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(pointer: coarse)").matches;

  const active = enabled && !reducedMotion && !isTouch;

  useEffect(() => {
    if (!active) {
      document.body.classList.remove("cricket-cursor-enabled");
      return;
    }
    document.body.classList.add("cricket-cursor-enabled");
    return () => {
      document.body.classList.remove("cricket-cursor-enabled");
    };
  }, [active]);

  useEffect(() => {
    if (!active) return;

    let mouseX = -100;
    let mouseY = -100;
    let prevX = -100;
    let prevY = -100;
    let rotation = 0;
    let batSwing = 0;
    let mode: "ball" | "bat" | "hidden" = "ball";
    let visible = false;
    let rafId = 0;
    const sparks: Spark[] = [];

    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");

    const resizeCanvas = () => {
      if (!canvas) return;
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);

    const isTextInput = (el: EventTarget | null): boolean => {
      if (!(el instanceof HTMLElement)) return false;
      const tag = el.tagName.toLowerCase();
      return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
    };

    const isInteractive = (el: EventTarget | null): boolean => {
      if (!(el instanceof HTMLElement)) return false;
      return Boolean(el.closest('button, a, [role="button"], [data-cursor="bat"]'));
    };

    const onMove = (e: PointerEvent) => {
      mouseX = e.clientX;
      mouseY = e.clientY;
      visible = true;
      if (isTextInput(e.target)) {
        mode = "hidden";
      } else if (isInteractive(e.target)) {
        mode = "bat";
      } else {
        mode = "ball";
      }
    };

    const onDown = (e: PointerEvent) => {
      if (mode === "bat" || isInteractive(e.target)) {
        batSwing = -42;
        for (let i = 0; i < 8; i++) {
          const angle = Math.random() * Math.PI * 2;
          const speed = 1.4 + Math.random() * 2.8;
          sparks.push({
            x: e.clientX,
            y: e.clientY,
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed,
            life: 1.0,
          });
        }
      }
    };

    const onLeave = () => {
      visible = false;
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("pointerdown", onDown, { passive: true });
    document.addEventListener("mouseleave", onLeave);

    const tick = () => {
      const root = rootRef.current;
      const ball = ballRef.current;
      const bat = batRef.current;
      const loader = loaderRef.current;

      if (root) {
        if (!visible || mode === "hidden") {
          root.style.opacity = "0";
        } else {
          root.style.opacity = "1";
          root.style.transform = `translate3d(${mouseX}px, ${mouseY}px, 0)`;
        }
      }

      const dx = mouseX - prevX;
      const dy = mouseY - prevY;
      const speed = Math.hypot(dx, dy);
      prevX = mouseX;
      prevY = mouseY;

      if (isLoading) {
        rotation += 10;
        if (ball) ball.style.display = "none";
        if (bat) bat.style.display = "none";
        if (loader) {
          loader.style.display = "block";
          const spinEl = loader.querySelector("[data-spin]") as HTMLElement | null;
          if (spinEl) spinEl.style.transform = `rotate(${rotation}deg)`;
        }
      } else {
        if (loader) loader.style.display = "none";
        if (mode === "bat") {
          if (ball) ball.style.display = "none";
          if (bat) {
            bat.style.display = "block";
            batSwing *= 0.78;
            if (Math.abs(batSwing) < 0.4) batSwing = 0;
            bat.style.transform = `translate(-3px, -3px) rotate(${batSwing - 22}deg)`;
          }
        } else {
          if (bat) bat.style.display = "none";
          if (ball) {
            ball.style.display = "block";
            rotation += Math.min(28, speed * 0.65);
            ball.style.transform = `translate(-10px, -10px) rotate(${rotation}deg)`;
          }
        }
      }

      if (ctx && canvas) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (let i = sparks.length - 1; i >= 0; i--) {
          const s = sparks[i];
          s.x += s.vx;
          s.y += s.vy;
          s.life -= 0.06;
          if (s.life <= 0) {
            sparks.splice(i, 1);
            continue;
          }
          ctx.beginPath();
          ctx.arc(s.x, s.y, 2.2 * s.life, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(255, 209, 102, ${s.life})`;
          ctx.fill();
        }
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resizeCanvas);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerdown", onDown);
      document.removeEventListener("mouseleave", onLeave);
    };
  }, [active, isLoading]);

  if (!active) return null;

  return (
    <>
      <canvas
        ref={canvasRef}
        className="pointer-events-none fixed inset-0 z-[9998]"
        aria-hidden="true"
      />
      <div
        ref={rootRef}
        className="pointer-events-none fixed left-0 top-0 z-[9999] opacity-0 transition-opacity duration-100"
        aria-hidden="true"
      >
        {/* Leather cricket ball (default) */}
        <div ref={ballRef} className="h-5 w-5">
          <svg viewBox="0 0 24 24" className="h-5 w-5 drop-shadow-[0_2px_6px_rgba(0,0,0,0.75)]">
            <defs>
              <radialGradient id="ballGrad" cx="35%" cy="35%" r="65%">
                <stop offset="0%" stopColor="#ef4444" />
                <stop offset="55%" stopColor="#b91c1c" />
                <stop offset="100%" stopColor="#5f0b0b" />
              </radialGradient>
            </defs>
            <circle cx="12" cy="12" r="10" fill="url(#ballGrad)" stroke="#fca5a5" strokeWidth="0.6" />
            <path
              d="M5.5 6.5 Q12 12 18.5 17.5 M7 5 Q13.5 10.5 20 16"
              fill="none"
              stroke="#ffd166"
              strokeWidth="1"
              strokeDasharray="1.8 1.3"
            />
          </svg>
        </div>

        {/* Wooden bat over interactive buttons/cards — top-left blade tip aligns with exact pointer */}
        <div ref={batRef} className="hidden h-7 w-7 origin-[4px_4px]">
          <svg viewBox="0 0 32 32" className="h-7 w-7 drop-shadow-[0_2px_6px_rgba(0,0,0,0.85)]">
            <path d="M3 3 L10 10" stroke="#00D4FF" strokeWidth="2.4" strokeLinecap="round" />
            <rect
              x="9"
              y="7"
              width="7"
              height="19"
              rx="2"
              transform="rotate(-45 12.5 16.5)"
              fill="#eab308"
              stroke="#fef08a"
              strokeWidth="1"
            />
            <line x1="11" y1="11" x2="22" y2="22" stroke="#92400e" strokeWidth="1.2" />
          </svg>
        </div>

        {/* Loading state: spinning ball + flashing LED stump bails */}
        <div ref={loaderRef} className="hidden -translate-x-4 -translate-y-4">
          <div className="relative flex flex-col items-center">
            <div className="flex gap-1">
              <span className="h-1 w-2.5 animate-pulse rounded-full bg-floodlight-cyan shadow-[0_0_6px_#00D4FF]" />
              <span className="h-1 w-2.5 animate-pulse rounded-full bg-saffron shadow-[0_0_6px_#FF9933]" />
            </div>
            <div data-spin className="mt-0.5 h-5 w-5">
              <svg viewBox="0 0 24 24" className="h-5 w-5">
                <circle cx="12" cy="12" r="9.5" fill="#B91C1C" stroke="#FFD166" strokeWidth="1" />
                <path d="M4 12 H20" stroke="#FFD166" strokeWidth="1.3" strokeDasharray="2 1.5" />
              </svg>
            </div>
          </div>
        </div>
      </div>
    </>
  );
};
