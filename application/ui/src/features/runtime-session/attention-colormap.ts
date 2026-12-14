/**
 * Shared client-side heatmap rendering and persisted visual preferences (opacity, colormap, hidden cameras).
 * Uses the Turbo colormap by default to match Rerun's ``cv2.COLORMAP_TURBO``.
 */

export type ColormapName = 'turbo' | 'inferno';

export interface OverlayPrefs {
    opacity: number;
    colormap: ColormapName;
    hiddenCameras: Record<string, boolean>;
}

const STORAGE_KEY = 'physicalai.inspector.overlayPrefs.v1';

const DEFAULT_PREFS: OverlayPrefs = {
    opacity: 0.55,
    colormap: 'turbo',
    hiddenCameras: {},
};

/** 5-stop polynomial approximation of Google Turbo (Anton Mikhailov), returning [r, g, b] in 0..255. */
function turboRgb(x: number): [number, number, number] {
    const t = Math.max(0, Math.min(1, x));
    const r = Math.max(
        0,
        Math.min(
            1,
            0.13572138 +
                t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
        )
    );
    const g = Math.max(
        0,
        Math.min(
            1,
            0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
        )
    );
    const b = Math.max(
        0,
        Math.min(
            1,
            0.1066733 +
                t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
        )
    );
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/** 4-stop perceptual Inferno approximation, returning [r, g, b] in 0..255. */
function infernoRgb(x: number): [number, number, number] {
    const t = Math.max(0, Math.min(1, x));
    const stops: [number, number, number][] = [
        [0, 0, 4],
        [87, 16, 110],
        [188, 55, 84],
        [249, 142, 9],
        [252, 255, 164],
    ];
    const scaled = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - i;
    const a = stops[i];
    const b = stops[i + 1];
    return [
        Math.round(a[0] + (b[0] - a[0]) * f),
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
    ];
}

export function colorAt(value: number, colormap: ColormapName, opacity: number): [number, number, number, number] {
    const v = Math.max(0, Math.min(1, value));
    const [r, g, b] = colormap === 'inferno' ? infernoRgb(v) : turboRgb(v);
    // Smooth low-value alpha fade so background patches stay clear while peaks hit target opacity.
    const alpha = Math.round(255 * opacity * Math.pow(v, 0.75));
    return [r, g, b, alpha];
}

export function paintHeatmap(
    canvas: HTMLCanvasElement,
    grid: number[][],
    colormap: ColormapName,
    opacity: number
): void {
    const context = canvas.getContext('2d');
    if (!context || !grid[0]?.length) return;
    const width = grid[0].length;
    const height = grid.length;
    const image = context.createImageData(width, height);
    for (let y = 0; y < height; y++) {
        const row = grid[y];
        for (let x = 0; x < width; x++) {
            const [r, g, b, a] = colorAt(row[x], colormap, opacity);
            const idx = 4 * (y * width + x);
            image.data[idx] = r;
            image.data[idx + 1] = g;
            image.data[idx + 2] = b;
            image.data[idx + 3] = a;
        }
    }
    context.putImageData(image, 0, 0);
}

export function loadOverlayPrefs(): OverlayPrefs {
    try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        if (!raw) return DEFAULT_PREFS;
        const parsed = JSON.parse(raw) as Partial<OverlayPrefs>;
        return {
            opacity:
                typeof parsed.opacity === 'number' ? Math.max(0.1, Math.min(1, parsed.opacity)) : DEFAULT_PREFS.opacity,
            colormap: parsed.colormap === 'inferno' ? 'inferno' : 'turbo',
            hiddenCameras: parsed.hiddenCameras && typeof parsed.hiddenCameras === 'object' ? parsed.hiddenCameras : {},
        };
    } catch {
        return DEFAULT_PREFS;
    }
}

export function saveOverlayPrefs(prefs: OverlayPrefs): void {
    try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
        // Ignore quota / privacy-mode errors.
    }
}
