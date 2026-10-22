import { useState, useEffect, useRef } from "react";

import { Stage, Layer, Image, Circle } from "react-konva"
import Konva from "konva";
import { AspectRatio } from "@/components/ui/aspect-ratio";
import { Button } from "@/components/ui/button";

import { MdOutlineZoomIn } from "react-icons/md";
import { MdOutlineZoomOut } from "react-icons/md";
import { Slider } from "@/components/ui/slider"

import type { Point } from "@/lib/defs";


export default function AnnotationPanel({ image_url } : { image_url : string }) {

    const [image_html, setImageHtml] = useState<HTMLImageElement | undefined>(undefined);
    const [points, setPoints] = useState<Point[]>([ { coords: [10, 10], type: "include" } ]);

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

        <AspectRatio ref={container_ref} ratio={16/9} className="w-full min-w-0 max-h-full min-h-0">
            
            <div className="absolute flex flex-row gap-2 p-2 z-1 items-center">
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
            
            <div
                className="
                    w-full h-full overflow-auto rounded-md border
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
                                />
                            </Layer>
                            <Layer>
                                {
                                    points.map(point => (
                                        <>
                                            <Circle 
                                                x={point.coords[0]} 
                                                y={point.coords[1]} 
                                                radius={5}
                                                opacity={0.75}
                                                fill={point.type === "include" ? "green" : "red"} 
                                            />
                                        </>
                                    ))
                                }
                            </Layer>
                        </Stage>
                    )
                }
            </div>

        </AspectRatio>

    )

}