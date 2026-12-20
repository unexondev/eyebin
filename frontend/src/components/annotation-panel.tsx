import React, { useState, useEffect, useRef, useMemo } from "react";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Toggle } from "@/components/ui/toggle";

import { MdOutlineZoomIn, MdOutlineZoomOut, MdFitScreen } from "react-icons/md";
import { FaPlus, FaMinus, FaTrashAlt, FaEye, FaEyeSlash } from "react-icons/fa";
import { PiSelectionBold } from "react-icons/pi";

import type { Point } from "@/lib/defs";

interface AnnotationPanelProps {
    image_url: string;
    points: Point[];
    onPointsChange: (nextPoints: Point[]) => void;
    mask_url?: string | null;
}

const MAX_MASK_DISPLAY_DIM = 1600;

export default function AnnotationPanel({
    image_url,
    points,
    onPointsChange,
    mask_url = null,
}: AnnotationPanelProps) {
    interface SelectionBox {
        start: [number, number];
        current: [number, number];
    }

    const [natural_size, setNaturalSize] = useState<{ width: number; height: number } | null>(null);
    const [container_size, setContainerSize] = useState<{ width: number; height: number }>({
        width: 0,
        height: 0,
    });
    const [zoom_factor, setZoomFactor] = useState<number>(1);
    const [image_brightness, setImageBrightness] = useState<number | readonly number[]>(100);
    const [show_mask, setShowMask] = useState<boolean>(true);
    const [selection_type, setSelectionType] = useState<"positive" | "negative" | "clear">("positive");
    const [select_box, setSelectBox] = useState<SelectionBox | null>(null);
    const [tinted_mask_url, setTintedMaskUrl] = useState<string | null>(null);

    const container_ref = useRef<HTMLDivElement>(null);
    const stage_ref = useRef<HTMLDivElement>(null);

    // Track viewport container dimensions cleanly
    useEffect(() => {
        const element = container_ref.current;
        if (!element) return;

        const observer = new ResizeObserver(([entry]) => {
            const w = Math.floor(entry.contentRect.width);
            const h = Math.floor(entry.contentRect.height);
            setContainerSize((prev) =>
                prev.width === w && prev.height === h ? prev : { width: w, height: h }
            );
        });

        observer.observe(element);
        return () => observer.disconnect();
    }, []);

    // Reset zoom when switching images
    useEffect(() => {
        setZoomFactor(1);
        setSelectBox(null);
    }, [image_url]);

    // Convert grayscale binary PNG mask into a translucent emerald PNG once per mask_url
    // Uses capped display resolution + Uint32Array for <2ms conversion even on 12MP photos
    useEffect(() => {
        if (!mask_url) {
            setTintedMaskUrl(null);
            return;
        }

        let cancelled = false;
        let createdUrl: string | null = null;

        const maskImg = new window.Image();
        maskImg.onload = () => {
            if (cancelled) return;
            const srcW = maskImg.naturalWidth || maskImg.width;
            const srcH = maskImg.naturalHeight || maskImg.height;
            if (srcW <= 0 || srcH <= 0) return;

            const downscale = Math.min(1, MAX_MASK_DISPLAY_DIM / Math.max(srcW, srcH));
            const dstW = Math.max(1, Math.round(srcW * downscale));
            const dstH = Math.max(1, Math.round(srcH * downscale));

            const canvas = document.createElement("canvas");
            canvas.width = dstW;
            canvas.height = dstH;
            const ctx = canvas.getContext("2d", { willReadFrequently: true });
            if (!ctx) return;

            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(maskImg, 0, 0, dstW, dstH);

            const imgData = ctx.getImageData(0, 0, dstW, dstH);
            const pixels = new Uint32Array(imgData.data.buffer);
            // Little-endian ABGR for rgba(34, 197, 94, 140)
            const greenRgba = (140 << 24) | (94 << 16) | (197 << 8) | 34;

            for (let i = 0; i < pixels.length; i++) {
                const r = pixels[i] & 0xff;
                pixels[i] = r > 127 ? greenRgba : 0;
            }

            ctx.putImageData(imgData, 0, 0);
            canvas.toBlob((blob) => {
                if (cancelled || !blob) return;
                createdUrl = URL.createObjectURL(blob);
                setTintedMaskUrl(createdUrl);
            }, "image/png");
        };
        maskImg.src = mask_url;

        return () => {
            cancelled = true;
            maskImg.onload = null;
            if (createdUrl) {
                URL.revokeObjectURL(createdUrl);
            }
        };
    }, [mask_url]);

    const base_scale = useMemo(() => {
        if (!natural_size || container_size.width <= 0 || container_size.height <= 0) {
            return 1;
        }
        return Math.min(
            container_size.width / natural_size.width,
            container_size.height / natural_size.height
        );
    }, [natural_size, container_size.width, container_size.height]);

    const display_scale = base_scale * zoom_factor;

    const display_size = useMemo(() => {
        if (!natural_size) return null;
        return {
            width: Math.max(1, Math.round(natural_size.width * display_scale)),
            height: Math.max(1, Math.round(natural_size.height * display_scale)),
        };
    }, [natural_size, display_scale]);

    function zoomIn() {
        setZoomFactor((prev) => Math.min(8, Number((prev * 1.25).toFixed(3))));
    }

    function zoomOut() {
        setZoomFactor((prev) => Math.max(0.25, Number((prev / 1.25).toFixed(3))));
    }

    function resetZoom() {
        setZoomFactor(1);
    }

    function getNaturalCoords(clientX: number, clientY: number): [number, number] | null {
        const el = stage_ref.current;
        if (!el || !natural_size) return null;
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return null;

        const x = ((clientX - rect.left) / rect.width) * natural_size.width;
        const y = ((clientY - rect.top) / rect.height) * natural_size.height;

        return [
            Math.max(0, Math.min(natural_size.width - 1, x)),
            Math.max(0, Math.min(natural_size.height - 1, y)),
        ];
    }

    function handlePointerDown(event: React.PointerEvent<HTMLDivElement>) {
        if (event.button !== 0) return;
        const coords = getNaturalCoords(event.clientX, event.clientY);
        if (!coords) return;

        if (selection_type === "positive" || selection_type === "negative") {
            onPointsChange([
                ...points,
                {
                    coords,
                    type: selection_type,
                },
            ]);
            return;
        }

        if (selection_type === "clear") {
            event.currentTarget.setPointerCapture(event.pointerId);
            setSelectBox({ start: coords, current: coords });
        }
    }

    function handlePointerMove(event: React.PointerEvent<HTMLDivElement>) {
        if (!select_box) return;
        const coords = getNaturalCoords(event.clientX, event.clientY);
        if (!coords) return;
        setSelectBox((prev) => (prev ? { ...prev, current: coords } : null));
    }

    function finishBoxErase() {
        if (!select_box) return;
        const [x_left, x_right] =
            select_box.start[0] <= select_box.current[0]
                ? [select_box.start[0], select_box.current[0]]
                : [select_box.current[0], select_box.start[0]];
        const [y_top, y_bottom] =
            select_box.start[1] <= select_box.current[1]
                ? [select_box.start[1], select_box.current[1]]
                : [select_box.current[1], select_box.start[1]];

        onPointsChange(
            points.filter((point) => {
                const [px, py] = point.coords;
                return px < x_left || px > x_right || py < y_top || py > y_bottom;
            })
        );
        setSelectBox(null);
    }

    const brightnessValue = Array.isArray(image_brightness)
        ? image_brightness[0]
        : image_brightness;

    const positiveCount = points.filter((p) => p.type === "positive").length;
    const negativeCount = points.filter((p) => p.type === "negative").length;

    // Keep SVG markers crisp (~8px visual radius) regardless of original image resolution or zoom
    const markerRadius = display_scale > 0 ? 7 / display_scale : 7;
    const markerStroke = display_scale > 0 ? 2.2 / display_scale : 2.2;
    const outlineStroke = display_scale > 0 ? 4.2 / display_scale : 4.2;

    return (
        <div className="w-full h-full flex flex-col gap-3">
            <div className="flex flex-wrap gap-2.5 items-center">
                <div className="flex flex-row gap-1.5 items-center">
                    <Button type="button" variant="outline" className="size-9" onClick={zoomIn} title="Zoom in">
                        <MdOutlineZoomIn className="size-5" />
                    </Button>
                    <Button type="button" variant="outline" className="size-9" onClick={zoomOut} title="Zoom out">
                        <MdOutlineZoomOut className="size-5" />
                    </Button>
                    <Button type="button" variant="outline" className="size-9" onClick={resetZoom} title="Fit to view">
                        <MdFitScreen className="size-5" />
                    </Button>
                    <div className="w-36 mx-2 flex flex-col gap-1">
                        <div className="flex flex-row justify-between items-center text-xs">
                            <span>Brightness</span>
                            <span className="text-muted-foreground">{brightnessValue}%</span>
                        </div>
                        <Slider
                            className="max-w-xs"
                            value={image_brightness}
                            onValueChange={setImageBrightness}
                            max={300}
                            step={5}
                        />
                    </div>
                </div>

                <div className="flex flex-row gap-2 flex-1 min-w-[210px]">
                    <Toggle
                        className="flex-1"
                        variant="outline"
                        aria-label="Positive selection"
                        pressed={selection_type === "positive"}
                        onPressedChange={(pressed) => pressed && setSelectionType("positive")}
                    >
                        <FaPlus className="text-green-500" /> Positive ({positiveCount})
                    </Toggle>
                    <Toggle
                        className="flex-1"
                        variant="outline"
                        aria-label="Negative selection"
                        pressed={selection_type === "negative"}
                        onPressedChange={(pressed) => pressed && setSelectionType("negative")}
                    >
                        <FaMinus className="text-red-500" /> Negative ({negativeCount})
                    </Toggle>
                </div>

                <div className="flex flex-row gap-2 flex-1 min-w-[210px]">
                    <Toggle
                        className="flex-1"
                        variant="outline"
                        aria-label="Clear selection"
                        pressed={selection_type === "clear"}
                        onPressedChange={(pressed) => pressed && setSelectionType("clear")}
                    >
                        <PiSelectionBold /> Box Erase
                    </Toggle>
                    <Button
                        type="button"
                        variant="outline"
                        className="flex-1"
                        onClick={() => onPointsChange([])}
                        disabled={points.length === 0}
                    >
                        <FaTrashAlt /> Clear Points
                    </Button>
                    {tinted_mask_url ? (
                        <Button
                            type="button"
                            variant="outline"
                            onClick={() => setShowMask((prev) => !prev)}
                            title={show_mask ? "Hide mask overlay" : "Show mask overlay"}
                        >
                            {show_mask ? <FaEye /> : <FaEyeSlash />} Mask
                        </Button>
                    ) : null}
                </div>
            </div>

            <div
                ref={container_ref}
                className="
                    w-full flex-1 min-w-0 min-h-0 bg-black rounded-md overflow-auto flex
                    [scrollbar-width:thin]
                    [scrollbar-color:var(--border)_transparent]
                    [&::-webkit-scrollbar]:w-2
                    [&::-webkit-scrollbar]:h-2
                    [&::-webkit-scrollbar-thumb]:rounded-full
                    [&::-webkit-scrollbar-thumb]:bg-border
                    [&::-webkit-scrollbar-thumb:hover]:bg-muted-foreground
                "
            >
                <div
                    ref={stage_ref}
                    onPointerDown={handlePointerDown}
                    onPointerMove={handlePointerMove}
                    onPointerUp={finishBoxErase}
                    onLostPointerCapture={finishBoxErase}
                    className={`relative m-auto shrink-0 select-none ${
                        selection_type === "clear" ? "cursor-crosshair" : "cursor-pointer"
                    }`}
                    style={
                        display_size
                            ? { width: display_size.width, height: display_size.height }
                            : undefined
                    }
                >
                    <img
                        src={image_url}
                        alt="Snapshot to annotate"
                        draggable={false}
                        onLoad={(e) => {
                            const img = e.currentTarget;
                            setNaturalSize({
                                width: img.naturalWidth,
                                height: img.naturalHeight,
                            });
                        }}
                        className="block w-full h-full pointer-events-none"
                        style={
                            brightnessValue !== 100
                                ? { filter: `brightness(${brightnessValue}%)` }
                                : undefined
                        }
                    />

                    {tinted_mask_url && show_mask ? (
                        <img
                            src={tinted_mask_url}
                            alt="Segmentation mask overlay"
                            draggable={false}
                            className="absolute inset-0 w-full h-full pointer-events-none"
                        />
                    ) : null}

                    {natural_size ? (
                        <svg
                            viewBox={`0 0 ${natural_size.width} ${natural_size.height}`}
                            className="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
                        >
                            {points.map((point, idx) => {
                                const [cx, cy] = point.coords;
                                const color = point.type === "positive" ? "#22c55e" : "#ef4444";
                                return (
                                    <g key={idx}>
                                        <line
                                            x1={cx - markerRadius}
                                            y1={cy}
                                            x2={cx + markerRadius}
                                            y2={cy}
                                            stroke="#000000"
                                            strokeWidth={outlineStroke}
                                            strokeLinecap="round"
                                            opacity={0.75}
                                        />
                                        <line
                                            x1={cx}
                                            y1={cy - markerRadius}
                                            x2={cx}
                                            y2={cy + markerRadius}
                                            stroke="#000000"
                                            strokeWidth={outlineStroke}
                                            strokeLinecap="round"
                                            opacity={0.75}
                                        />
                                        <line
                                            x1={cx - markerRadius}
                                            y1={cy}
                                            x2={cx + markerRadius}
                                            y2={cy}
                                            stroke={color}
                                            strokeWidth={markerStroke}
                                            strokeLinecap="round"
                                        />
                                        <line
                                            x1={cx}
                                            y1={cy - markerRadius}
                                            x2={cx}
                                            y2={cy + markerRadius}
                                            stroke={color}
                                            strokeWidth={markerStroke}
                                            strokeLinecap="round"
                                        />
                                    </g>
                                );
                            })}

                            {select_box ? (
                                <rect
                                    x={Math.min(select_box.start[0], select_box.current[0])}
                                    y={Math.min(select_box.start[1], select_box.current[1])}
                                    width={Math.abs(select_box.current[0] - select_box.start[0])}
                                    height={Math.abs(select_box.current[1] - select_box.start[1])}
                                    fill="rgba(255, 255, 255, 0.25)"
                                    stroke="#ffffff"
                                    strokeWidth={markerStroke}
                                />
                            ) : null}
                        </svg>
                    ) : null}
                </div>
            </div>
        </div>
    );
}
