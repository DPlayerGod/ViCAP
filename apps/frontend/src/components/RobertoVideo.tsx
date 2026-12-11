import { useEffect, useRef } from 'react';

// Times in roberto-head.mp4: forward, looking up, turning left, then looking down.
const poseTimes = [0, 0.4, 0.8, 1.1, 1.35, 1.6, 1.85, 2.1, 2.35, 2.6, 2.8, 3, 3.16, 3.45, 3.65, 3.85, 4.05, 4.2, 4.35, 4.55, 4.85];
const width = 270;
const height = 480;

function span(data: Uint8ClampedArray, row: number) {
  let left = 0, right = width - 1;
  while (left < right && data[row + left * 4 + 3] < 128) left++;
  while (right > left && data[row + right * 4 + 3] < 128) right--;
  return [left, right];
}

function pixelOffset(row: number, x: number) {
  return row + 4 * Math.max(0, Math.min(width - 1, Math.round(x)));
}

// Keep the neck and collar together. Join the two silhouettes in the plain
// fabric below the collar, before the printed logo begins.
function anchorShirt(pose: ImageData, body: ImageData, mirrored: boolean) {
  const result = new ImageData(new Uint8ClampedArray(body.data), width, height);
  const start = Math.round(height * 0.565);
  const end = Math.round(height * 0.635);
  for (let y = 0; y < end; y++) {
    const row = y * width * 4;
    const t = Math.max(0, (y - start) / (end - start));
    const mix = t * t * (3 - 2 * t);
    const [a, b] = mix ? span(pose.data, row) : [0, width - 1];
    const [c, d] = mix ? span(body.data, row) : [0, width - 1];
    const left = (mirrored ? width - 1 - b : a) * (1 - mix) + c * mix;
    const right = (mirrored ? width - 1 - a : b) * (1 - mix) + d * mix;
    for (let x = 0; x < width; x++) {
      const u = (x - left) / Math.max(1, right - left);
      const px = pixelOffset(row, mirrored ? b - u * (b - a) : a + u * (b - a));
      const bx = pixelOffset(row, c + u * (d - c));
      const out = row + x * 4;
      for (let k = 0; k < 4; k++) {
        const moving = pose.data[px + k];
        const fixed = body.data[bx + k];
        result.data[out + k] = moving * (1 - mix) + fixed * mix;
      }
    }
  }
  return result;
}

function cutOut(video: HTMLVideoElement) {
  const frame = document.createElement('canvas');
  frame.width = width;
  frame.height = height;
  const ctx = frame.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(video, 0, 0, width, height);
  const pixels = ctx.getImageData(0, 0, width, height);
  const rgba = pixels.data;
  for (let i = 0; i < rgba.length; i += 4) {
    // Remove the clip's white backdrop and unmix white from its softened outline.
    const low = Math.min(rgba[i], rgba[i + 1], rgba[i + 2]);
    if (low < 224) continue;
    const alpha = Math.min(1, Math.max(0, (251 - low) / 27));
    rgba[i + 3] = Math.round(alpha * 255);
    if (alpha > 0) {
      for (let c = i; c < i + 3; c++) rgba[c] = 255 - (255 - rgba[c]) / alpha;
    }
  }
  return pixels;
}

export function RobertoVideo() {
  const portrait = useRef<HTMLCanvasElement>(null);
  const source = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const canvas = portrait.current!;
    const ctx = canvas.getContext('2d')!;
    const video = source.current!;
    const frames: [ImageData, ImageData][] = [];
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let target = 0, current = 0, side = 1, targetSide = 1;
    let raf = 0, last = 0;

    function paint() {
      if (!frames.length) return;
      const index = Math.min(frames.length - 1, Math.round(current));
      ctx.putImageData(frames[index][side < 0 ? 1 : 0], 0, 0);
    }
    function animate(now: number) {
      const goal = side === targetSide ? target : 0;
      const dt = Math.min(last ? now - last : 16, 64);
      const step = (goal - current) * (1 - Math.exp(-dt / 210));
      const limit = dt * 0.016;
      current += Math.max(-limit, Math.min(limit, step));
      if (Math.abs(goal - current) < 0.05) current = goal;
      if (current === 0) side = targetSide;
      paint();
      if (current !== target || side !== targetSide) {
        last = now;
        raf = requestAnimationFrame(animate);
      } else {
        raf = last = 0;
      }
    }
    function schedule() { if (!raf) raf = requestAnimationFrame(animate); }
    function reset() {
      target = 0;
      targetSide = 1;
      if (motion.matches) { current = 0; side = 1; }
      schedule();
    }
    function follow(event: PointerEvent) {
      if (motion.matches || event.pointerType === 'touch') return;
      const rect = canvas.getBoundingClientRect();
      const dx = event.clientX - rect.left - rect.width / 2;
      const dy = event.clientY - rect.top - rect.height * 0.34;
      if (Math.hypot(dx, dy) < rect.width * 0.14) return reset();
      const angle = Math.atan2(dy, Math.abs(dx)) / (Math.PI / 2);
      target = 12 + 8 * angle;
      targetSide = dx > 0 && Math.abs(angle) < 0.88 ? -1 : 1;
      schedule();
    }

    // Decode each pose once. Mouse movement only draws a small cached canvas.
    function capture() {
      if (frames.length >= poseTimes.length || video.seeking || video.readyState < 2) return;
      if (Math.abs(video.currentTime - poseTimes[frames.length]) > 0.04) return;
      const pixels = cutOut(video);
      const body = frames[0]?.[0] ?? pixels;
      frames.push(frames.length
        ? [anchorShirt(pixels, body, false), anchorShirt(pixels, body, true)]
        : [pixels, pixels]);
      paint();
      if (frames.length < poseTimes.length) video.currentTime = poseTimes[frames.length];
    }
    video.addEventListener('loadeddata', capture);
    video.addEventListener('seeked', capture);
    video.currentTime = 0;
    capture();
    window.addEventListener('pointermove', follow, { passive: true });
    window.addEventListener('blur', reset);
    document.documentElement.addEventListener('pointerleave', reset);
    motion.addEventListener('change', reset);
    return () => {
      cancelAnimationFrame(raf);
      video.removeEventListener('loadeddata', capture);
      video.removeEventListener('seeked', capture);
      window.removeEventListener('pointermove', follow);
      window.removeEventListener('blur', reset);
      document.documentElement.removeEventListener('pointerleave', reset);
      motion.removeEventListener('change', reset);
    };
  }, []);

  return <span className="corner-character" aria-hidden="true">
    <video hidden muted playsInline preload="auto" ref={source} src="/roberto-head.mp4" />
    <canvas ref={portrait} width={width} height={height} style={{width: '100%', height: '100%', objectFit: 'contain'}} />
  </span>;
}
