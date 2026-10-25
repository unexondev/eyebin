import React, { useState, useEffect, useRef } from "react";

import { Stage, Layer, Image, Line, Rect } from "react-konva"
import Konva from "konva";
import { AspectRatio } from "@/components/ui/aspect-ratio";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider"
import { Toggle } from "@/components/ui/toggle"

import { MdOutlineZoomIn } from "react-icons/md";
import { MdOutlineZoomOut } from "react-icons/md";
import { FaPlus, FaMinus, FaTrashAlt } from "react-icons/fa";
import { PiSelectionBold } from "react-icons/pi";

import type { Point } from "@/lib/defs";


export default function AnnotationPanel({ image_url } : { image_url : string }) {

    interface SelectionCoords {
        start: [number, number],
        current: [number, number]
    };

    const [image_html, setImageHtml] = useState<HTMLImageElement | undefined>(undefined);
    const [points, setPoints] = useState<Point[]>([]);
    const [selection_type, setSelectionType] = useState<"positive" | "negative" | "clear">("positive");
    const [select_coords, setSelectCoords] = useState<SelectionCoords | null>(null);

    const [container_size, setContainerSize] = useState({
        width: 0,
        height: 0,
    });

    const [image_scale, setImageScale] = useState<number>(0);
    const [image_brightness, setImageBrightness] = useState<number | readonly number[]>(100);

    let image_size : { width: number, height: number } | null = null;

    if (image_html) {

        image_size = {
            width: image_html.width * image_scale,
            height: image_html.height * image_scale
        }

    }

    const container_ref = useRef<HTMLDivElement>(null);
    const layer_ref = useRef<Konva.Layer | null>(null);
    
    function zoomIn() {
        setImageScale(prev_scale =>
            prev_scale + 0.05
        );
    }

    function zoomOut() {
        setImageScale(prev_scale =>
            Math.max(0.05, prev_scale - 0.05)
        );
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

        if (!image_html) return;

        const scale = Math.min(
            container_size.width / image_html.width,
            container_size.height / image_html.height
        );

        setImageScale(scale);

    }, [image_html])

    useEffect(() => {
        const canvas = layer_ref.current?.getCanvas()._canvas;
        if (!canvas) return;
        canvas.style.filter = `brightness(${image_brightness as number}%)`;
    }, [image_brightness]);
    
    return (

        <div className="w-full h-full flex flex-col gap-5 p-5">

            <div className="flex md:flex-row flex-col gap-3 md:items-center">
                <div className="flex flex-row gap-3">
                    <Button className="size-10" onClick={zoomIn}><MdOutlineZoomIn className="size-8"/></Button>
                    <Button className="size-10" onClick={zoomOut}><MdOutlineZoomOut className="size-8"/></Button>
                    <div className="w-50 mx-3 flex flex-col gap-2">
                        <div className="flex flex-row justify-between items-center">
                            <span>Brightness</span>
                            <span className="text-primary/50">%{image_brightness}</span>
                        </div>
                        <Slider className="max-w-xs" value={image_brightness} onValueChange={setImageBrightness} max={300} step={1}/>
                    </div>
                </div>
                <div className="flex flex-row gap-3 flex-1">
                    <Toggle className="flex-1" aria-label="Positive selection" pressed={selection_type === "positive"} onPressedChange={(pressed) => pressed && setSelectionType("positive")}>
                        <FaPlus /> Positive points
                    </Toggle>
                    <Toggle className="flex-1" aria-label="Negative selection" pressed={selection_type === "negative"} onPressedChange={(pressed) => pressed && setSelectionType("negative")}>
                        <FaMinus /> Negative points
                    </Toggle>
                </div>
                <div className="flex flex-row gap-3 flex-1">
                    <Toggle className="flex-1" aria-label="Clear selection" pressed={selection_type === "clear"} onPressedChange={(pressed) => pressed && setSelectionType("clear")}>
                        <PiSelectionBold /> Clear selection
                    </Toggle>
                    <Button variant="outline" className="flex-1" onClick={() => setPoints([])}>
                        <FaTrashAlt /> Clear all points
                    </Button>
                </div>
            </div>

            <AspectRatio ref={container_ref} ratio={16/9} className="w-full flex-1 min-w-0 min-h-0 bg-black">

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

                    {
                        image_size && image_html && (
                            <Stage
                                width={image_size.width}
                                height={image_size.height}
                            >
                                <Layer ref={layer_ref}>
                                    <Image
                                        image={image_html}
                                        width={image_size.width}
                                        height={image_size.height}
                                        onPointerClick={(event) => {
                                            if (selection_type !== "positive" && selection_type !== "negative") return;
                                            const pos = event.target.getRelativePointerPosition();
                                            if (!pos) return;
                                            setPoints([ ...points,
                                                {
                                                    coords: [pos.x, pos.y], 
                                                    type: selection_type
                                                }
                                            ]);
                                        }}
                                        onPointerDown={(event) => {
                                            // sanity check
                                            if (selection_type !== "clear") return;
                                            const pos = event.target.getRelativePointerPosition();
                                            if (!pos) return;
                                            // set pointer capture
                                            event.target.setPointerCapture(event.pointerId);
                                            // initialize start coord of selection
                                            setSelectCoords({
                                                start: [pos.x, pos.y], 
                                                current: [pos.x, pos.y] 
                                            });
                                        }}
                                        onPointerMove={(event) => {
                                            if (!select_coords) return;
                                            const pos = event.target.getRelativePointerPosition();
                                            if (!pos) return;
                                            setSelectCoords({ 
                                                ...select_coords, 
                                                current: [pos.x, pos.y] 
                                            });      
                                        }}
                                        onLostPointerCapture={() => {
                                            if (!select_coords) return;
                                            // remove the points inside the area
                                            setPoints((points_prev) => points_prev.filter((point) => {
                                                // check if point is inside the area
                                                const point_coords = point.coords;
                                                const cmp = (a: number, b: number) => a - b;
                                                const [ x_left, x_right ] = [ select_coords.start[0], select_coords.current[0] ].sort(cmp);
                                                const [ y_low, y_high ] = [ select_coords.start[1], select_coords.current[1] ].sort(cmp);
                                                return point_coords[0] < x_left || point_coords[0] > x_right || point_coords[1] < y_low || point_coords[1] > y_high;
                                            }));
                                            // reset coords of selection
                                            setSelectCoords(null);
                                        }}
                                    />
                                </Layer>

                                <Layer>
                                    {
                                        points.map((point, idx) => (
                                            <React.Fragment key={idx}>
                                                <Line 
                                                    points={[ 
                                                        (layer_ref.current?.x() ?? 0) + point.coords[0] - 5, 
                                                        (layer_ref.current?.y() ?? 0) + point.coords[1], 
                                                        (layer_ref.current?.x() ?? 0) + point.coords[0] + 5, 
                                                        (layer_ref.current?.y() ?? 0) + point.coords[1] 
                                                    ]} 
                                                    stroke={point.type === "positive" ? "green" : "red"}
                                                    strokeWidth={2}
                                                    opacity={0.5}
                                                />
                                                <Line 
                                                    points={[
                                                        (layer_ref.current?.x() ?? 0) + point.coords[0], 
                                                        (layer_ref.current?.y() ?? 0) + point.coords[1] - 5, 
                                                        (layer_ref.current?.x() ?? 0) + point.coords[0], 
                                                        (layer_ref.current?.y() ?? 0) + point.coords[1] + 5 
                                                    ]} 
                                                    stroke={point.type === "positive" ? "green" : "red"}  
                                                    strokeWidth={2}
                                                    opacity={0.5}
                                                />
                                            </React.Fragment>
                                        ))
                                    }
                                </Layer>

                                {
                                    select_coords ? (
                                        <Layer>

                                            <Rect
                                                x={(layer_ref.current?.x() ?? 0) + select_coords.start[0]}
                                                y={(layer_ref.current?.y() ?? 0) + select_coords.start[1]}
                                                width={select_coords.current[0] - select_coords.start[0]}
                                                height={select_coords.current[1] - select_coords.start[1]}
                                                fill="white"
                                                opacity={0.5}
                                            />
                                                
                                        </Layer>
                                    ) : null
                                }

                            </Stage>
                        )
                    }
                </div>

            </AspectRatio>

        </div>

    )

}