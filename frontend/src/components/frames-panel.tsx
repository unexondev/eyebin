import axios from "axios";
import React, { useEffect, useRef, useState } from "react";
import { useLiveQuery } from "dexie-react-hooks";

import { api } from "@/lib/api";
import {
    base64ToBlob,
    createAnnotatedSample,
    createDataset,
    createSnapshot,
    ssdb,
} from "@/lib/db";
import type { Snapshot } from "@/lib/db";
import type { AppActions, MaskGenerationResponse, Point } from "@/lib/defs";

import {
    Attachment,
    AttachmentAction,
    AttachmentActions,
    AttachmentContent,
    AttachmentDescription,
    AttachmentMedia,
    AttachmentTitle,
    AttachmentTrigger,
} from "@/components/ui/attachment";
import { Button } from "@/components/ui/button";
import {
    Dialog,
    DialogClose,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from "@/components/ui/dialog";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
    Select,
    SelectContent,
    SelectGroup,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";

import AnnotationPanel from "@/components/annotation-panel";

import { MdDeleteOutline } from "react-icons/md";
import { RiImageUploadLine } from "react-icons/ri";
import { LuMousePointerClick } from "react-icons/lu";
import { FaMagic, FaSave, FaUndo } from "react-icons/fa";

interface FramesPanelProps {
    appActions: AppActions;
}

const SnapshotGrid = React.memo(function SnapshotGrid({
    snapshots,
    imageUrls,
    onSelect,
}: {
    snapshots: Snapshot[];
    imageUrls: string[];
    onSelect: (idx: number) => void;
}) {
    return (
        <div className="grid grid-cols-1 @md:grid-cols-2 gap-4">
            {snapshots.map((snapshot, idx) => (
                <Attachment
                    key={snapshot.id}
                    orientation="horizontal"
                    className="w-full"
                >
                    <AttachmentMedia variant="image">
                        <img
                            src={imageUrls[idx]}
                            alt={`${snapshot.sensor.device_name} - ${snapshot.sensor.device_serial_number}`}
                        />
                    </AttachmentMedia>

                    <AttachmentContent>
                        <AttachmentTitle>
                            {snapshot.sensor.device_name}
                        </AttachmentTitle>
                        <AttachmentDescription>
                            {new Date(snapshot.timestamp).toLocaleString()}
                        </AttachmentDescription>
                    </AttachmentContent>

                    <AttachmentActions>
                        <AttachmentAction
                            aria-label={`Remove ${snapshot.id}`}
                            onClick={() => {
                                ssdb.snapshots.delete(snapshot.id);
                            }}
                        >
                            <MdDeleteOutline />
                        </AttachmentAction>
                    </AttachmentActions>

                    <AttachmentTrigger
                        render={
                            <a
                                href=""
                                onClick={(e) => {
                                    e.preventDefault();
                                    onSelect(idx);
                                }}
                            />
                        }
                    />
                </Attachment>
            ))}
        </div>
    );
});

export default function FramesPanel({ appActions }: FramesPanelProps) {
    const snapshots = useLiveQuery(() =>
        ssdb.snapshots.orderBy("timestamp").reverse().toArray()
    );
    const datasets = useLiveQuery(() =>
        ssdb.datasets.orderBy("updated_at").reverse().toArray()
    );

    const fileInputRef = useRef<HTMLInputElement | null>(null);

    const [image_urls, setImageUrls] = useState<string[]>([]);
    const [image_idx_selected, setImageIdxSelected] = useState<number | null>(null);

    // Annotation modal state
    const [points, setPoints] = useState<Point[]>([]);
    const [session_id, setSessionId] = useState<string | null>(null);
    const [mask_blob, setMaskBlob] = useState<Blob | null>(null);
    const [mask_preview_url, setMaskPreviewUrl] = useState<string | null>(null);
    const [mask_score, setMaskScore] = useState<number | null>(null);
    const [mask_coverage, setMaskCoverage] = useState<number | null>(null);
    const [mask_generator, setMaskGenerator] = useState<"sam2" | "mock" | null>(null);
    const [is_generating_mask, setIsGeneratingMask] = useState<boolean>(false);

    // Target dataset selection inside annotation modal
    const [target_dataset_id, setTargetDatasetId] = useState<string | null>(null);
    const [quick_dataset_name, setQuickDatasetName] = useState<string>("");

    useEffect(() => {
        const urls = snapshots?.map((snapshot) => URL.createObjectURL(snapshot.image)) ?? [];
        setImageUrls(urls);

        return () => {
            urls.forEach(URL.revokeObjectURL);
        };
    }, [snapshots]);

    useEffect(() => {
        if (!mask_blob) {
            setMaskPreviewUrl(null);
            return;
        }
        const url = URL.createObjectURL(mask_blob);
        setMaskPreviewUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [mask_blob]);

    useEffect(() => {
        if (!target_dataset_id && datasets && datasets.length > 0) {
            setTargetDatasetId(datasets[0].id);
        }
    }, [datasets, target_dataset_id]);

    function resetAnnotationState() {
        if (session_id) {
            api.delete(`/annotation/session/${session_id}`).catch(() => {});
        }
        setPoints([]);
        setSessionId(null);
        setMaskBlob(null);
        setMaskScore(null);
        setMaskCoverage(null);
        setMaskGenerator(null);
        setQuickDatasetName("");
    }

    function closeDialog() {
        resetAnnotationState();
        setImageIdxSelected(null);
    }

    function handleSelectSnapshot(idx: number) {
        resetAnnotationState();
        setImageIdxSelected(idx);
    }

    async function handleUploadImage(event: React.ChangeEvent<HTMLInputElement>) {
        const files = event.target.files;
        if (!files || files.length === 0) return;

        try {
            for (const file of Array.from(files)) {
                await ssdb.snapshots.add(
                    createSnapshot(file, {
                        device_name: "Uploaded Image",
                        device_serial_number: file.name,
                    })
                );
            }
            appActions.pushNotification(
                `${files.length} image(s) added to snapshots.`
            );
        } catch {
            appActions.pushError("Failed to upload image(s) to snapshots.");
        } finally {
            event.target.value = "";
        }
    }

    async function handleGenerateMask(resetLogits = false) {
        if (image_idx_selected === null || !snapshots) return;
        const snapshot = snapshots[image_idx_selected];
        if (!snapshot) return;

        if (points.length === 0) {
            appActions.pushError("Place at least one positive or negative point first.");
            return;
        }

        setIsGeneratingMask(true);
        try {
            const formData = new FormData();
            formData.append("image", snapshot.image, `${snapshot.id}.jpg`);
            formData.append("points", JSON.stringify(points));
            if (session_id && !resetLogits) {
                formData.append("session_id", session_id);
            }
            formData.append("reset_logits", String(resetLogits));

            const res = await api.post<MaskGenerationResponse>(
                "/annotation/mask",
                formData,
                {
                    headers: { "Content-Type": "multipart/form-data" },
                }
            );

            setSessionId(res.data.session_id);
            setMaskBlob(base64ToBlob(res.data.mask_base64, "image/png"));
            setMaskScore(res.data.score);
            setMaskCoverage(res.data.coverage_ratio);
            setMaskGenerator(res.data.generator ?? "sam2");
            appActions.pushNotification(
                `Mask generated via ${(res.data.generator ?? "sam2").toUpperCase()} (coverage: ${(res.data.coverage_ratio * 100).toFixed(1)}%).`
            );
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to generate segmentation mask."
                );
            } else {
                appActions.pushError("Unexpected error while generating mask.");
            }
        } finally {
            setIsGeneratingMask(false);
        }
    }

    async function handleCreateQuickDataset() {
        const clean = quick_dataset_name.trim();
        if (!clean) return;
        const ds = createDataset(clean);
        await ssdb.datasets.add(ds);
        setTargetDatasetId(ds.id);
        setQuickDatasetName("");
        appActions.pushNotification(`Dataset "${ds.name}" created.`);
    }

    async function handleSaveToDataset() {
        if (image_idx_selected === null || !snapshots) return;
        const snapshot = snapshots[image_idx_selected];
        if (!snapshot || !mask_blob) {
            appActions.pushError("Generate a mask before saving to a dataset.");
            return;
        }

        let resolvedDatasetId = target_dataset_id;
        if (!resolvedDatasetId) {
            const fallbackName = quick_dataset_name.trim() || "Default Dataset";
            const ds = createDataset(fallbackName);
            await ssdb.datasets.add(ds);
            resolvedDatasetId = ds.id;
            setTargetDatasetId(ds.id);
            setQuickDatasetName("");
        }

        const sample = createAnnotatedSample({
            dataset_id: resolvedDatasetId,
            snapshot_id: snapshot.id,
            sensor: snapshot.sensor,
            image: snapshot.image,
            mask: mask_blob,
            points,
            coverage_ratio: mask_coverage ?? 0,
        });

        await ssdb.annotations.add(sample);
        await ssdb.datasets.update(resolvedDatasetId, { updated_at: Date.now() });

        const targetDs = datasets?.find((d) => d.id === resolvedDatasetId);
        appActions.pushNotification(
            `Annotated snapshot saved to "${targetDs?.name ?? "Dataset"}".`
        );
        closeDialog();
    }

    const selectedSnapshot =
        image_idx_selected !== null && snapshots
            ? snapshots[image_idx_selected]
            : null;
    const selectedDataset = datasets?.find((d) => d.id === target_dataset_id);

    return (
        <div className="@container flex flex-col h-full w-full gap-5 p-3">
            <div className="flex flex-row items-center justify-center gap-3 text-primary/50 text-lg">
                <LuMousePointerClick size="1.5rem" />
                Click on a snapshot to annotate with positive/negative points
            </div>

            <ScrollArea className="flex-1 min-h-0 px-5">
                {snapshots && snapshots.length > 0 ? (
                    <SnapshotGrid
                        snapshots={snapshots}
                        imageUrls={image_urls}
                        onSelect={handleSelectSnapshot}
                    />
                ) : (
                    <div className="flex flex-col items-center justify-center h-48 text-muted-foreground text-sm">
                        No snapshots captured yet. Capture a frame from the active sensor or upload an image below.
                    </div>
                )}
            </ScrollArea>

            <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={handleUploadImage}
            />
            <Button
                className="py-5"
                variant="outline"
                onClick={() => fileInputRef.current?.click()}
            >
                <RiImageUploadLine /> Upload an image
            </Button>

            <Dialog
                open={image_idx_selected !== null}
                onOpenChange={(open_state) => !open_state && closeDialog()}
            >
                <DialogContent className="w-[92vw] h-full max-h-[92vh] max-w-none sm:max-w-none flex flex-col">
                    <DialogHeader>
                        <DialogTitle>
                            Annotate Snapshot
                            {selectedSnapshot
                                ? ` — ${selectedSnapshot.sensor.device_name}`
                                : ""}
                        </DialogTitle>
                        <DialogDescription>
                            Place positive and negative points, generate a segmentation mask, and save it to any dataset for U-Net training.
                        </DialogDescription>
                    </DialogHeader>

                    <div className="w-full flex-1 min-h-0">
                        {image_idx_selected !== null && image_urls[image_idx_selected] ? (
                            <AnnotationPanel
                                image_url={image_urls[image_idx_selected]}
                                points={points}
                                onPointsChange={setPoints}
                                mask_url={mask_preview_url}
                            />
                        ) : null}
                    </div>

                    <DialogFooter className="flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                        <div className="flex flex-wrap items-center gap-2">
                            <Select
                                value={target_dataset_id}
                                onValueChange={setTargetDatasetId}
                            >
                                <SelectTrigger className="w-48 bg-background">
                                    <SelectValue placeholder="Target Dataset">
                                        {selectedDataset?.name}
                                    </SelectValue>
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectGroup>
                                        {datasets?.map((ds) => (
                                            <SelectItem key={ds.id} value={ds.id}>
                                                {ds.name}
                                            </SelectItem>
                                        ))}
                                    </SelectGroup>
                                </SelectContent>
                            </Select>

                            <div className="flex items-center gap-1.5">
                                <input
                                    type="text"
                                    value={quick_dataset_name}
                                    onChange={(e) => setQuickDatasetName(e.target.value)}
                                    placeholder="New dataset name..."
                                    className="h-9 px-3 rounded-md border bg-background text-sm w-44"
                                />
                                <Button
                                    type="button"
                                    variant="outline"
                                    size="sm"
                                    onClick={handleCreateQuickDataset}
                                    disabled={!quick_dataset_name.trim()}
                                >
                                    + Add
                                </Button>
                            </div>

                            {mask_score !== null && mask_coverage !== null ? (
                                <span
                                    className={`text-xs px-2.5 py-1 rounded border ${
                                        mask_generator === "mock"
                                            ? "bg-amber-950/60 border-amber-800 text-amber-200"
                                            : "bg-green-950/60 border-green-800 text-green-200"
                                    }`}
                                >
                                    {mask_generator === "mock" ? "MOCK MASK" : "SAM-2"} • Score:{" "}
                                    {(mask_score * 100).toFixed(0)}% • Coverage:{" "}
                                    {(mask_coverage * 100).toFixed(1)}%
                                </span>
                            ) : null}
                        </div>

                        <div className="flex flex-wrap items-center justify-end gap-2">
                            <DialogClose
                                render={
                                    <Button variant="outline" onClick={closeDialog}>
                                        Cancel
                                    </Button>
                                }
                            />
                            {mask_blob ? (
                                <Button
                                    type="button"
                                    variant="outline"
                                    onClick={() => handleGenerateMask(true)}
                                    disabled={is_generating_mask || points.length === 0}
                                >
                                    <FaUndo /> Reset &amp; Regenerate
                                </Button>
                            ) : null}
                            <Button
                                type="button"
                                onClick={() => handleGenerateMask(false)}
                                disabled={is_generating_mask || points.length === 0}
                            >
                                <FaMagic />{" "}
                                {is_generating_mask
                                    ? "Generating..."
                                    : mask_blob
                                      ? "Refine Mask"
                                      : "Create Mask"}
                            </Button>
                            <Button
                                type="button"
                                className="bg-green-700 text-white hover:bg-green-600"
                                onClick={handleSaveToDataset}
                                disabled={!mask_blob || is_generating_mask}
                            >
                                <FaSave /> Save to Dataset
                            </Button>
                        </div>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    );
}
