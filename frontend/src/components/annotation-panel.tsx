import React, { useState, useEffect, useRef } from "react";

import { Stage, Layer, Image as KonvaImage, Line, Rect } from "react-konva";
import Konva from "konva";
import { AspectRatio } from "@/components/ui/aspect-ratio";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Toggle } from "@/components/ui/toggle";

import { MdOutlineZoomIn, MdOutlineZoomOut } from "react-icons/md";
import { FaPlus, FaMinus, FaTrashAlt, FaEye, FaEyeSlash } from "react-icons/fa";
import { PiSelectionBold } from "react-icons/pi";

import type { Point } from "@/lib/defs";

interface AnnotationPanelProps {
    image_url: string;
    points: Point[];
    onPointsChange: (nextPoints: Point[]) => void;
    mask_url?: string | null;
}

export default function AnnotationPanel({
    image_url,
    points,
    onPointsChange,
    mask_url = null,
}: AnnotationPanelProps) {
    interface SelectionCoords {
        start: [number, number];
        current: [number, number];
    }

    const [image_html, setImageHtml] = useState<HTMLImageElement | undefined>(undefined);
    const [mask_canvas, setMaskCanvas] = useState<HTMLCanvasElement | null>(null);
    const [show_mask, setShowMask] = useState<boolean>(true);
    const [selection_type, setSelectionType] = useState<"positive" | "negative" | "clear">("positive");
    const [select_coords, setSelectCoords] = useState<SelectionCoords | null>(null);

    const [container_size, setContainerSize] = useState({
        width: 0,
        height: 0,
    });

    const [image_scale, setImageScale] = useState<number>(1);
    const [image_brightness, setImageBrightness] = useState<number | readonly number[]>(100);

    let image_size: { width: number; height: number } | null = null;

    if (image_html) {
        image_size = {
            width: image_html.width * image_scale,
            height: image_html.height * image_scale,
        };
    }

    const container_ref = useRef<HTMLDivElement>(null);
    const layer_ref = useRef<Konva.Layer | null>(null);

    function zoomIn() {
        setImageScale((prev_scale) => Math.min(5, prev_scale + 0.1));
    }

    function zoomOut() {
        setImageScale((prev_scale) => Math.max(0.1, prev_scale - 0.1));
    }

    useEffect(() => {
        const element = container_ref.current;
        if (!element) return;

        const observer = new ResizeObserver(([entry]) => {
            setContainerSize({
                width: entry.contentRect.width,
                height: entry.contentRect.height,
            });
        });

        observer.observe(element);
        return () => observer.disconnect();
    }, []);

    useEffect(() => {
        const img = new window.Image();
        img.onload = () => setImageHtml(img);
        img.src = image_url;

        return () => {
            img.onload = null;
        };
    }, [image_url]);

    useEffect(() => {
        if (!image_html || container_size.width <= 0 || container_size.height <= 0) return;

        const scale = Math.min(
            container_size.width / image_html.width,
            container_size.height / image_html.height
        );

        setImageScale(scale > 0 ? scale : 1);
    }, [image_html, container_size.width, container_size.height]);

    // Convert grayscale binary PNG mask into a translucent green overlay canvas
    useEffect(() => {
        if (!mask_url) {
            setMaskCanvas(null);
            return;
        }

        let cancelled = false;
        const maskImg = new window.Image();
        maskImg.onload = () => {
            if (cancelled) return;
            const canvas = document.createElement("canvas");
            canvas.width = maskImg.width;
            canvas.height = maskImg.height;
            const ctx = canvas.getContext("2d");
            if (!ctx) return;

            ctx.drawImage(maskImg, 0, 0);
            const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            const data = imgData.data;

            for (let i = 0; i < data.length; i += 4) {
                const intensity = data[i];
                if (intensity > 127) {
                    data[i] = 34;      // R (emerald green)
                    data[i + 1] = 197; // G
                    data[i + 2] = 94;  // B
                    data[i + 3] = 135; // A
                } else {
                    data[i + 3] = 0;
                }
            }

            ctx.putImageData(imgData, 0, 0);
            setMaskCanvas(canvas);
        };
        maskImg.src = mask_url;

        return () => {
            cancelled = true;
            maskImg.onload = null;
        };
    }, [mask_url]);

    useEffect(() => {
        const canvas = layer_ref.current?.getCanvas()._canvas;
        if (!canvas) return;
        const brightnessValue = Array.isArray(image_brightness)
            ? image_brightness[0]
            : image_brightness;
        canvas.style.filter = `brightness(${brightnessValue}%)`;
    }, [image_brightness, image_html]);

    const positiveCount = points.filter((p) => p.type === "positive").length;
    const negativeCount = points.filter((p) => p.type === "negative").length;

    return (
        <div className="w-full h-full flex flex-col gap-4 p-2">
            <div className="flex flex-wrap gap-3 items-center">
                <div className="flex flex-row gap-2 items-center">
                    <Button type="button" className="size-9" onClick={zoomIn} title="Zoom in">
                        <MdOutlineZoomIn className="size-6" />
                    </Button>
                    <Button type="button" className="size-9" onClick={zoomOut} title="Zoom out">
                        <MdOutlineZoomOut className="size-6" />
                    </Button>
                    <div className="w-40 mx-2 flex flex-col gap-1">
                        <div className="flex flex-row justify-between items-center text-xs">
                            <span>Brightness</span>
                            <span className="text-primary/60">
                                {Array.isArray(image_brightness) ? image_brightness[0] : image_brightness}%
                            </span>
                        </div>
                        <Slider
                            className="max-w-xs"
                            value={image_brightness}
                            onValueChange={setImageBrightness}
                            max={300}
                            step={1}
                        />
                    </div>
                </div>

                <div className="flex flex-row gap-2 flex-1 min-w-[220px]">
                    <Toggle
                        className="flex-1"
                        aria-label="Positive selection"
                        pressed={selection_type === "positive"}
                        onPressedChange={(pressed) => pressed && setSelectionType("positive")}
                    >
                        <FaPlus className="text-green-500" /> Positive ({positiveCount})
                    </Toggle>
                    <Toggle
                        className="flex-1"
                        aria-label="Negative selection"
                        pressed={selection_type === "negative"}
                        onPressedChange={(pressed) => pressed && setSelectionType("negative")}
                    >
                        <FaMinus className="text-red-500" /> Negative ({negativeCount})
                    </Toggle>
                </div>

                <div className="flex flex-row gap-2 flex-1 min-w-[220px]">
                    <Toggle
                        className="flex-1"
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
                    {mask_canvas ? (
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

            <AspectRatio ref={container_ref} ratio={16 / 9} className="w-full flex-1 min-w-0 min-h-0 bg-black rounded-md overflow-hidden">
                <div
                    className="
                        w-full h-full overflow-auto flex flex-row justify-center items-center
                        [scrollbar-width:thin]
                        [scrollbar-color:var(--border)_transparent]
                        [&::-webkit-scrollbar]:w-2
                        [&::-webkit-scrollbar]:h-2
                        [&::-webkit-scrollbar-thumb]:rounded-full
                        [&::-webkit-scrollbar-thumb]:bg-border
                        [&::-webkit-scrollbar-thumb:hover]:bg-muted-foreground
                    "
                >
                    {image_size && image_html && (
                        <Stage width={image_size.width} height={image_size.height}>
                            <Layer ref={layer_ref}>
                                <KonvaImage
                                    image={image_html}
                                    width={image_size.width}
                                    height={image_size.height}
                                    onPointerClick={(event) => {
                                        if (selection_type !== "positive" && selection_type !== "negative") return;
                                        const pos = event.target.getRelativePointerPosition();
                                        if (!pos || image_scale <= 0) return;

                                        // Persist points in original image pixel coordinates
                                        const origX = Math.max(0, Math.min(image_html.width - 1, pos.x / image_scale));
                                        const origY = Math.max(0, Math.min(image_html.height - 1, pos.y / image_scale));

                                        onPointsChange([
                                            ...points,
                                            {
                                                coords: [origX, origY],
                                                type: selection_type,
                                            },
                                        ]);
                                    }}
                                    onPointerDown={(event) => {
                                        if (selection_type !== "clear") return;
                                        const pos = event.target.getRelativePointerPosition();
                                        if (!pos) return;
                                        event.target.setPointerCapture(event.pointerId);
                                        setSelectCoords({
                                            start: [pos.x, pos.y],
                                            current: [pos.x, pos.y],
                                        });
                                    }}
                                    onPointerMove={(event) => {
                                        if (!select_coords) return;
                                        const pos = event.target.getRelativePointerPosition();
                                        if (!pos) return;
                                        setSelectCoords({
                                            ...select_coords,
                                            current: [pos.x, pos.y],
                                        });
                                    }}
                                    onLostPointerCapture={() => {
                                        if (!select_coords || image_scale <= 0) return;
                                        const cmp = (a: number, b: number) => a - b;
                                        const [x_left, x_right] = [
                                            select_coords.start[0] / image_scale,
                                            select_coords.current[0] / image_scale,
                                        ].sort(cmp);
                                        const [y_low, y_high] = [
                                            select_coords.start[1] / image_scale,
                                            select_coords.current[1] / image_scale,
                                        ].sort(cmp);

                                        onPointsChange(
                                            points.filter((point) => {
                                                const [px, py] = point.coords;
                                                return px < x_left || px > x_right || py < y_low || py > y_high;
                                            })
                                        );
                                        setSelectCoords(null);
                                    }}
                                />
                            </Layer>

                            {mask_canvas && show_mask ? (
                                <Layer listening={false}>
                                    <KonvaImage
                                        image={mask_canvas}
                                        width={image_size.width}
                                        height={image_size.height}
                                    />
                                </Layer>
                            ) : null}

                            <Layer listening={false}>
                                {points.map((point, idx) => {
                                    const sx = point.coords[0] * image_scale;
                                    const sy = point.coords[1] * image_scale;
                                    const color = point.type === "positive" ? "#22c55e" : "#ef4444";
                                    return (
                                        <React.Fragment key={idx}>
                                            <Line
                                                points={[sx - 6, sy, sx + 6, sy]}
                                                stroke={color}
                                                strokeWidth={2.5}
                                                opacity={0.9}
                                            />
                                            <Line
                                                points={[sx, sy - 6, sx, sy + 6]}
                                                stroke={color}
                                                strokeWidth={2.5}
                                                opacity={0.9}
                                            />
                                        </React.Fragment>
                                    );
                                })}
                            </Layer>

                            {select_coords ? (
                                <Layer listening={false}>
                                    <Rect
                                        x={select_coords.start[0]}
                                        y={select_coords.start[1]}
                                        width={select_coords.current[0] - select_coords.start[0]}
                                        height={select_coords.current[1] - select_coords.start[1]}
                                        fill="white"
                                        opacity={0.4}
                                    />
                                </Layer>
                            ) : null}
                        </Stage>
                    )}
                </div>
            </AspectRatio>
        </div>
    );
}
