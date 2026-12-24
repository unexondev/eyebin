import axios from "axios";

import { useEffect, useState, useRef } from "react";

import { getStreamProfileLabel, SensorState, profilesEquivalent } from "@/lib/defs";
import type {
    SensorResponse,
    StreamProfileModelType,
    AppActions,
    StatusResponse,
    StreamFormat,
    SegmentationModelResponse,
    LiveStreamPredictionFrame,
} from "@/lib/defs";

import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { AspectRatio } from "@/components/ui/aspect-ratio";
import { Slider } from "@/components/ui/slider";

import {
    Select,
    SelectContent,
    SelectGroup,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";

import { FaCircle, FaEye, FaEyeSlash, FaSync } from "react-icons/fa";
import { CgSpinnerTwoAlt } from "react-icons/cg";
import { AiOutlineDisconnect } from "react-icons/ai";
import { api, getBackendWsUrl } from "@/lib/api";
import { base64ToBlob, createSnapshot, ssdb, MAX_SNAPSHOT_COUNT } from "@/lib/db";

interface StreamPanelProps {
    appActions: AppActions;
    sensors: SensorResponse[] | null;
    loadSensors: () => void;
    encodableFormats: StreamFormat[] | null;
}

interface ImageData {
    image_url: string;
    image_blob: Blob;
}

interface LiveOverlayState {
    mask_url: string;
    model_name: string;
    model_version: number;
    coverage_ratio: number;
    inference_ms: number;
}

const NO_OVERLAY_VALUE = "__none__";

export default function StreamPanel({
    appActions,
    sensors,
    loadSensors,
    encodableFormats,
}: StreamPanelProps) {
    const [sensor_id_selected, setSensorIdSelected] = useState<string | null>(null);

    const sensor_selected = sensors?.find((sensor) => sensor.id === sensor_id_selected);

    const profiles = sensor_selected?.supported_profiles ?? [];

    const encodable_profiles = profiles
        .filter(
            (profile) =>
                encodableFormats !== null &&
                encodableFormats.includes(profile.format)
        )
        .sort((a, b) => {
            if (a.stream_type !== b.stream_type) {
                return a.stream_type.localeCompare(b.stream_type);
            }
            if (a.width !== b.width) return b.width - a.width;
            if (a.height !== b.height) return b.height - a.height;
            if (a.fps !== b.fps) return b.fps - a.fps;
            return a.format.localeCompare(b.format);
        });

    const [profile_idx_selected, setProfileIdxSelected] = useState<number | null>(null);

    const profile_selected =
        profile_idx_selected != null ? encodable_profiles[profile_idx_selected] : undefined;

    const socket = useRef<WebSocket | null>(null);
    const overlaySocket = useRef<WebSocket | null>(null);
    const isStoppingRef = useRef<boolean>(false);

    function closeSocketQuietly(ws: WebSocket | null) {
        if (!ws) return;
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        if (ws.readyState < WebSocket.CLOSING) {
            ws.close();
        }
    }

    const [image_data, setImageData] = useState<ImageData | undefined>(undefined);

    // Live U-Net overlay state
    const [models, setModels] = useState<SegmentationModelResponse[]>([]);
    const [overlay_model_id, setOverlayModelId] = useState<string>(NO_OVERLAY_VALUE);
    const [overlay_visible, setOverlayVisible] = useState<boolean>(true);
    const [overlay_threshold, setOverlayThreshold] = useState<number | readonly number[]>(50);
    const [overlay_state, setOverlayState] = useState<LiveOverlayState | null>(null);

    function is_profile_active(profile: StreamProfileModelType): boolean | undefined {
        return (
            is_selected_sensor_streaming() &&
            sensor_selected?.config.entries.some((entry) =>
                profilesEquivalent(profile, entry.profile)
            )
        );
    }

    function is_selected_sensor_streaming(): boolean | undefined {
        return sensor_selected?.state === SensorState.STREAMING;
    }

    async function loadModels() {
        try {
            const res = await api.get<SegmentationModelResponse[]>("/models");
            setModels(res.data);
            setOverlayModelId((prev) => {
                if (prev === NO_OVERLAY_VALUE) return prev;
                return res.data.some((m) => m.id === prev) ? prev : NO_OVERLAY_VALUE;
            });
        } catch {
            // Keep silent on background model list fetch
        }
    }

    useEffect(() => {
        loadModels();
    }, []);

    async function startStream() {
        appActions.setLoading();

        try {
            await api.post<StatusResponse>("/stream/start", {
                sensor_id: sensor_id_selected as string,
                profiles: [profile_selected] as StreamProfileModelType[],
                encode: true,
            });

            appActions.pushNotification("Stream has been started succesfully.");
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ??
                        "An error occurred while establishing connection."
                );
            } else {
                appActions.pushError("An unexpected error occurred.");
            }
        } finally {
            loadSensors();
        }
    }

    async function stopStream() {
        appActions.setLoading();
        isStoppingRef.current = true;

        // Close active WebSockets cleanly before stopping the backend stream
        // so teardown never triggers spurious connection error toasts.
        closeSocketQuietly(socket.current);
        socket.current = null;
        closeSocketQuietly(overlaySocket.current);
        overlaySocket.current = null;

        setImageData((prev) => {
            if (prev) URL.revokeObjectURL(prev.image_url);
            return undefined;
        });
        setOverlayState((prev) => {
            if (prev) URL.revokeObjectURL(prev.mask_url);
            return null;
        });

        try {
            await api.post<StatusResponse>("/stream/stop", {
                sensor_id: sensor_id_selected as string,
                // Use the profiles the sensor is actually running: the dropdown
                // selection is empty after a page reload or sensor refresh.
                profiles: sensor_selected?.config.entries.map((entry) => entry.profile) ?? [],
            });

            appActions.pushNotification("Stream has been stopped succesfully.");
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ??
                        "An error occurred while establishing connection."
                );
            } else {
                appActions.pushError("An unexpected error occurred.");
            }
        } finally {
            isStoppingRef.current = false;
            loadSensors();
        }
    }

    async function saveSnapshot() {
        if (!image_data || !sensor_selected) {
            return;
        }

        appActions.setLoading();

        const count = await ssdb.snapshots.count();

        if (count > MAX_SNAPSHOT_COUNT) {
            const oldest = await ssdb.snapshots.orderBy("timestamp").first();

            if (oldest) {
                await ssdb.snapshots.delete(oldest.id);
            }
        }

        // Always save the clean raw camera frame (without overlay pixels)
        await ssdb.snapshots.add(
            createSnapshot(image_data.image_blob, sensor_selected)
        );

        appActions.setReady();
    }

    useEffect(() => {
        setSensorIdSelected(null);
    }, [sensors]); // sensor selection determinism

    useEffect(() => {
        setProfileIdxSelected(null);
    }, [sensor_id_selected]); // profile selection determinism

    const active_entry =
        profile_selected !== undefined && is_selected_sensor_streaming()
            ? sensor_selected?.config.entries.find((entry) =>
                  profilesEquivalent(profile_selected, entry.profile)
              )
            : undefined;
    const active_stream_id = active_entry?.stream.id ?? null;

    // Raw camera WebSocket stream
    useEffect(() => {
        if (!active_stream_id) return;

        let disposed = false;
        let hasOpened = false;

        const params = new URLSearchParams({
            id: active_stream_id,
        }).toString();

        const ws = (socket.current = new WebSocket(
            getBackendWsUrl(`/stream/consume?${params}`)
        ));
        ws.binaryType = "blob";

        ws.onclose = () => {
            if (disposed) return;

            setImageData((prev) => {
                if (prev) {
                    URL.revokeObjectURL(prev.image_url);
                }
                return undefined;
            });

            if (hasOpened && !isStoppingRef.current) {
                appActions.pushNotification(
                    "Connection with the stream provider has been closed."
                );
            }
        };

        ws.onerror = () => {
            if (disposed || isStoppingRef.current) return;
            appActions.pushError(
                "An error occured while communicating with the stream provider."
            );
        };

        ws.onopen = () => {
            if (disposed) return;
            hasOpened = true;
            appActions.pushNotification(
                "Connection established with the stream provider."
            );
        };

        ws.onmessage = (event) => {
            if (disposed) return;
            const url = URL.createObjectURL(event.data);
            setImageData((prev) => {
                if (prev) {
                    URL.revokeObjectURL(prev.image_url);
                }
                return {
                    image_url: url,
                    image_blob: event.data,
                };
            });
        };

        return () => {
            disposed = true;
            closeSocketQuietly(ws);
            if (socket.current === ws) {
                socket.current = null;
            }
        };
    }, [active_stream_id]);

    // Live U-Net prediction overlay WebSocket stream
    useEffect(() => {
        if (!active_stream_id || overlay_model_id === NO_OVERLAY_VALUE) {
            setOverlayState((prev) => {
                if (prev) URL.revokeObjectURL(prev.mask_url);
                return null;
            });
            return;
        }

        let disposed = false;

        const initialThreshold =
            (Array.isArray(overlay_threshold)
                ? overlay_threshold[0]
                : overlay_threshold) / 100;

        const params = new URLSearchParams({
            stream_id: active_stream_id,
            threshold: initialThreshold.toFixed(2),
            max_fps: "15",
        }).toString();

        const ws = (overlaySocket.current = new WebSocket(
            getBackendWsUrl(`/models/${overlay_model_id}/stream?${params}`)
        ));

        ws.onmessage = (event) => {
            if (disposed) return;
            try {
                const payload = JSON.parse(event.data) as LiveStreamPredictionFrame;
                const maskBlob = base64ToBlob(payload.mask_base64, "image/png");
                const maskUrl = URL.createObjectURL(maskBlob);

                setOverlayState((prev) => {
                    if (prev) URL.revokeObjectURL(prev.mask_url);
                    return {
                        mask_url: maskUrl,
                        model_name: payload.model_name,
                        model_version: payload.model_version,
                        coverage_ratio: payload.coverage_ratio,
                        inference_ms: payload.inference_ms,
                    };
                });
            } catch {
                // Ignore malformed frame
            }
        };

        ws.onerror = () => {
            if (disposed || isStoppingRef.current) return;
            appActions.pushError("Live U-Net overlay stream encountered an error.");
        };

        ws.onclose = () => {
            if (disposed) return;
            setOverlayState((prev) => {
                if (prev) URL.revokeObjectURL(prev.mask_url);
                return null;
            });
        };

        return () => {
            disposed = true;
            closeSocketQuietly(ws);
            if (overlaySocket.current === ws) {
                overlaySocket.current = null;
            }
        };
    }, [active_stream_id, overlay_model_id]);

    // Push live threshold changes over the open overlay WebSocket without reconnecting
    useEffect(() => {
        const ws = overlaySocket.current;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;

        const val =
            (Array.isArray(overlay_threshold)
                ? overlay_threshold[0]
                : overlay_threshold) / 100;
        ws.send(JSON.stringify({ threshold: Number(val.toFixed(2)) }));
    }, [overlay_threshold]);

    const thresholdPercent = Array.isArray(overlay_threshold)
        ? overlay_threshold[0]
        : overlay_threshold;

    const selectedOverlayModel = models.find((m) => m.id === overlay_model_id);

    return (
        <div className="flex flex-col h-full w-full">
            <div className="flex-1 w-full flex flex-col p-5">
                <AspectRatio ratio={16 / 9} className="bg-muted w-full relative overflow-hidden rounded-md">
                    {profile_selected && is_profile_active(profile_selected) && socket.current ? (
                        socket.current.readyState === WebSocket.CONNECTING || !image_data ? (
                            <div className="absolute inset-0 flex items-center justify-center">
                                <CgSpinnerTwoAlt className="animate-spin" size="2.5rem" />
                            </div>
                        ) : socket.current.readyState > WebSocket.CLOSING ? (
                            <div className="absolute inset-0 flex items-center justify-center">
                                <AiOutlineDisconnect size="2.5rem" />
                            </div>
                        ) : (
                            <>
                                <img
                                    src={image_data.image_url}
                                    alt="Live stream"
                                    className="w-full h-full object-contain"
                                />
                                {overlay_state && overlay_visible ? (
                                    <img
                                        src={overlay_state.mask_url}
                                        alt="Live U-Net prediction mask"
                                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                                    />
                                ) : null}
                                {overlay_state ? (
                                    <div className="absolute top-2.5 left-2.5 flex items-center gap-2 rounded-md bg-black/75 backdrop-blur-xs border border-green-700/60 px-2.5 py-1 text-xs text-green-100 pointer-events-none">
                                        <FaCircle className="size-2 text-green-400" />
                                        <span className="font-medium">
                                            {overlay_state.model_name} v{overlay_state.model_version}
                                        </span>
                                        <span className="text-green-300">
                                            Coverage: {(overlay_state.coverage_ratio * 100).toFixed(1)}%
                                        </span>
                                        <span className="text-white/60">
                                            {overlay_state.inference_ms.toFixed(0)}ms
                                        </span>
                                    </div>
                                ) : null}
                            </>
                        )
                    ) : null}
                </AspectRatio>

                <div className="mt-3 flex flex-col gap-3">
                    <div className="flex flex-col lg:flex-row gap-3">
                        <Select value={sensor_id_selected} onValueChange={setSensorIdSelected}>
                            <SelectTrigger className="lg:flex-1 w-full">
                                <SelectValue placeholder="Select Sensor">
                                    {sensor_selected ? (
                                        <>
                                            {is_selected_sensor_streaming() ? (
                                                <div className="flex justify-center items-center">
                                                    <FaCircle className="!w-2 text-green-500" />
                                                </div>
                                            ) : null}

                                            {sensor_selected.device_name}
                                        </>
                                    ) : undefined}
                                </SelectValue>
                            </SelectTrigger>
                            <SelectContent>
                                <SelectGroup>
                                    {sensors?.map((sensor) => (
                                        <SelectItem key={sensor.id} value={sensor.id}>
                                            {sensor.state === SensorState.STREAMING ? (
                                                <div className="flex justify-center items-center">
                                                    <FaCircle className="!w-2 text-green-500" />
                                                </div>
                                            ) : null}

                                            {sensor.device_name}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                            </SelectContent>
                        </Select>

                        <Separator orientation="vertical" />
                        <Select value={profile_idx_selected} onValueChange={setProfileIdxSelected}>
                            <SelectTrigger className="lg:flex-1 w-full">
                                <SelectValue placeholder="Select Profile">
                                    {profile_selected ? (
                                        <>
                                            {is_profile_active(profile_selected) ? (
                                                <div className="flex justify-center items-center">
                                                    <FaCircle className="!w-2 text-green-500" />
                                                </div>
                                            ) : null}

                                            {getStreamProfileLabel(profile_selected)}
                                        </>
                                    ) : undefined}
                                </SelectValue>
                            </SelectTrigger>
                            <SelectContent>
                                <SelectGroup>
                                    {encodable_profiles.map((profile, idx) => (
                                        <SelectItem
                                            key={idx}
                                            value={idx}
                                            disabled={
                                                is_selected_sensor_streaming() &&
                                                !is_profile_active(profile)
                                            }
                                        >
                                            {is_selected_sensor_streaming() &&
                                            is_profile_active(profile) ? (
                                                <div className="flex justify-center items-center">
                                                    <FaCircle className="!w-2 text-green-500" />
                                                </div>
                                            ) : null}

                                            {getStreamProfileLabel(profile)}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                            </SelectContent>
                        </Select>
                    </div>

                    {/* Live U-Net Overlay Controls */}
                    <div className="flex flex-wrap items-center gap-2.5 rounded-md border bg-muted/20 p-2.5">
                        <span className="text-xs font-medium text-muted-foreground whitespace-nowrap">
                            Live U-Net Overlay
                        </span>
                        <Select
                            value={overlay_model_id}
                            onValueChange={(val) => setOverlayModelId(val ?? NO_OVERLAY_VALUE)}
                        >
                            <SelectTrigger className="flex-1 min-w-[180px] h-8 bg-background text-xs">
                                <SelectValue placeholder="None (Raw Stream)">
                                    {selectedOverlayModel
                                        ? `${selectedOverlayModel.name} (v${selectedOverlayModel.version})`
                                        : "None (Raw Stream)"}
                                </SelectValue>
                            </SelectTrigger>
                            <SelectContent>
                                <SelectGroup>
                                    <SelectItem value={NO_OVERLAY_VALUE}>
                                        None (Raw Stream)
                                    </SelectItem>
                                    {models.map((m) => (
                                        <SelectItem key={m.id} value={m.id}>
                                            {m.name} (v{m.version})
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                            </SelectContent>
                        </Select>

                        <Button
                            type="button"
                            variant="outline"
                            size="icon-sm"
                            onClick={loadModels}
                            title="Refresh available U-Net models"
                        >
                            <FaSync className="size-3" />
                        </Button>

                        {overlay_model_id !== NO_OVERLAY_VALUE ? (
                            <>
                                <div className="flex items-center gap-2 min-w-[150px]">
                                    <span className="text-xs text-muted-foreground whitespace-nowrap">
                                        Thr: {(thresholdPercent / 100).toFixed(2)}
                                    </span>
                                    <Slider
                                        className="w-24"
                                        min={10}
                                        max={90}
                                        step={5}
                                        value={overlay_threshold}
                                        onValueChange={setOverlayThreshold}
                                    />
                                </div>
                                <Button
                                    type="button"
                                    variant="outline"
                                    size="icon-sm"
                                    onClick={() => setOverlayVisible((prev) => !prev)}
                                    title={overlay_visible ? "Hide overlay" : "Show overlay"}
                                >
                                    {overlay_visible ? (
                                        <FaEye className="size-3.5" />
                                    ) : (
                                        <FaEyeSlash className="size-3.5" />
                                    )}
                                </Button>
                            </>
                        ) : null}
                    </div>

                    <Separator orientation="horizontal" />

                    <div className="flex flex-row justify-end items-center gap-5">
                        {sensor_selected ? (
                            is_selected_sensor_streaming() ? (
                                <div className="flex flex-row items-center gap-2 text-green-500 py-2">
                                    <FaCircle /> Streaming
                                </div>
                            ) : (
                                <div className="flex flex-row items-center gap-2 text-red-500 py-2">
                                    <FaCircle /> Not Streaming
                                </div>
                            )
                        ) : null}

                        {sensor_selected?.state != SensorState.STREAMING ? (
                            profile_selected ? (
                                <Button
                                    size="lg"
                                    onClick={startStream}
                                    className="bg-green-700 text-white hover:bg-green-500"
                                >
                                    Start Stream
                                </Button>
                            ) : null
                        ) : (
                            <Button
                                size="lg"
                                onClick={stopStream}
                                className="bg-red-700 text-white hover:bg-red-500"
                            >
                                Stop Stream
                            </Button>
                        )}
                    </div>
                </div>
            </div>

            <div className="p-5 flex justify-end gap-3">
                <Button
                    className="relative"
                    size="lg"
                    onClick={() => {
                        loadSensors();
                        loadModels();
                    }}
                >
                    Refresh
                </Button>
                <Button className="relative" size="lg" onClick={saveSnapshot}>
                    Snapshot
                </Button>
            </div>
        </div>
    );
}
