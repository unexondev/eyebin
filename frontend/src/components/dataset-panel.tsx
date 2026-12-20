import axios from "axios";
import { useEffect, useState } from "react";
import { useLiveQuery } from "dexie-react-hooks";

import { api } from "@/lib/api";
import {
    base64ToBlob,
    createDataset,
    deleteDatasetWithSamples,
    ssdb,
} from "@/lib/db";
import type { AnnotatedSample } from "@/lib/db";
import type { AppActions, MaskGenerationResponse, Point } from "@/lib/defs";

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
import { Separator } from "@/components/ui/separator";

import AnnotationPanel from "@/components/annotation-panel";

import { MdDeleteOutline } from "react-icons/md";
import { FaMagic, FaPlay, FaPlus, FaSave } from "react-icons/fa";

interface DatasetPanelProps {
    appActions: AppActions;
    onTrainDataset?: (datasetId: string) => void;
}

export default function DatasetPanel({
    appActions,
    onTrainDataset,
}: DatasetPanelProps) {
    const datasets = useLiveQuery(() =>
        ssdb.datasets.orderBy("updated_at").reverse().toArray()
    );
    const allAnnotations = useLiveQuery(() =>
        ssdb.annotations.orderBy("timestamp").reverse().toArray()
    );

    const [selected_dataset_id, setSelectedDatasetId] = useState<string | null>(null);
    const [new_name, setNewName] = useState<string>("");
    const [new_desc, setNewDesc] = useState<string>("");

    // Edit/Re-annotate modal state
    const [editing_sample, setEditingSample] = useState<AnnotatedSample | null>(null);
    const [edit_points, setEditPoints] = useState<Point[]>([]);
    const [edit_mask_blob, setEditMaskBlob] = useState<Blob | null>(null);
    const [edit_coverage, setEditCoverage] = useState<number>(0);
    const [edit_session_id, setEditSessionId] = useState<string | null>(null);
    const [is_refining, setIsRefining] = useState<boolean>(false);

    // Object URLs for previews
    const [sample_urls, setSampleUrls] = useState<
        Record<string, { image: string; mask: string }>
    >({});
    const [edit_image_url, setEditImageUrl] = useState<string | null>(null);
    const [edit_mask_url, setEditMaskUrl] = useState<string | null>(null);

    useEffect(() => {
        if (!datasets || datasets.length === 0) {
            setSelectedDatasetId(null);
            return;
        }
        if (
            !selected_dataset_id ||
            !datasets.some((d) => d.id === selected_dataset_id)
        ) {
            setSelectedDatasetId(datasets[0].id);
        }
    }, [datasets, selected_dataset_id]);

    const selectedSamples = (allAnnotations ?? []).filter(
        (s) => s.dataset_id === selected_dataset_id
    );

    useEffect(() => {
        const next: Record<string, { image: string; mask: string }> = {};
        for (const s of selectedSamples) {
            next[s.id] = {
                image: URL.createObjectURL(s.image),
                mask: URL.createObjectURL(s.mask),
            };
        }
        setSampleUrls(next);
        return () => {
            Object.values(next).forEach((entry) => {
                URL.revokeObjectURL(entry.image);
                URL.revokeObjectURL(entry.mask);
            });
        };
    }, [allAnnotations, selected_dataset_id]);

    useEffect(() => {
        if (!editing_sample) {
            setEditImageUrl(null);
            return;
        }
        const url = URL.createObjectURL(editing_sample.image);
        setEditImageUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [editing_sample]);

    useEffect(() => {
        if (!edit_mask_blob) {
            setEditMaskUrl(null);
            return;
        }
        const url = URL.createObjectURL(edit_mask_blob);
        setEditMaskUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [edit_mask_blob]);

    const sampleCountByDataset = (allAnnotations ?? []).reduce<Record<string, number>>(
        (acc, item) => {
            acc[item.dataset_id] = (acc[item.dataset_id] ?? 0) + 1;
            return acc;
        },
        {}
    );

    async function handleCreateDataset(e: React.FormEvent) {
        e.preventDefault();
        const clean = new_name.trim();
        if (!clean) return;

        const ds = createDataset(clean, new_desc);
        await ssdb.datasets.add(ds);
        setSelectedDatasetId(ds.id);
        setNewName("");
        setNewDesc("");
        appActions.pushNotification(`Dataset "${ds.name}" created.`);
    }

    async function handleDeleteDataset(datasetId: string, name: string) {
        await deleteDatasetWithSamples(datasetId);
        appActions.pushNotification(`Dataset "${name}" and its annotations deleted.`);
    }

    function openEditSample(sample: AnnotatedSample) {
        setEditingSample(sample);
        setEditPoints(sample.points);
        setEditMaskBlob(sample.mask);
        setEditCoverage(sample.coverage_ratio);
        setEditSessionId(null);
    }

    function closeEditDialog() {
        if (edit_session_id) {
            api.delete(`/annotation/session/${edit_session_id}`).catch(() => {});
        }
        setEditingSample(null);
        setEditSessionId(null);
    }

    async function handleRefineMask() {
        if (!editing_sample) return;
        if (edit_points.length === 0) {
            appActions.pushError("Add at least one positive or negative point.");
            return;
        }

        setIsRefining(true);
        try {
            const formData = new FormData();
            formData.append("image", editing_sample.image, `${editing_sample.id}.jpg`);
            formData.append("points", JSON.stringify(edit_points));
            if (edit_session_id) {
                formData.append("session_id", edit_session_id);
            }

            const res = await api.post<MaskGenerationResponse>(
                "/annotation/mask",
                formData,
                { headers: { "Content-Type": "multipart/form-data" } }
            );
            setEditSessionId(res.data.session_id);
            setEditMaskBlob(base64ToBlob(res.data.mask_base64, "image/png"));
            setEditCoverage(res.data.coverage_ratio);
            appActions.pushNotification("Annotation mask updated.");
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to regenerate mask."
                );
            } else {
                appActions.pushError("Unexpected error while regenerating mask.");
            }
        } finally {
            setIsRefining(false);
        }
    }

    async function handleSaveEditedSample() {
        if (!editing_sample || !edit_mask_blob) return;
        await ssdb.annotations.update(editing_sample.id, {
            points: edit_points,
            mask: edit_mask_blob,
            coverage_ratio: edit_coverage,
            timestamp: Date.now(),
        });
        await ssdb.datasets.update(editing_sample.dataset_id, {
            updated_at: Date.now(),
        });
        appActions.pushNotification("Annotation changes saved.");
        closeEditDialog();
    }

    const activeDataset = datasets?.find((d) => d.id === selected_dataset_id);

    return (
        <div className="@container flex flex-col h-full w-full gap-4 p-4">
            {/* Create portable dataset */}
            <form
                onSubmit={handleCreateDataset}
                className="flex flex-wrap items-center gap-2 border rounded-lg p-3 bg-muted/20"
            >
                <input
                    type="text"
                    value={new_name}
                    onChange={(e) => setNewName(e.target.value)}
                    placeholder="New dataset name (e.g. Morning Bins)"
                    className="h-9 px-3 rounded-md border bg-background text-sm flex-1 min-w-[180px]"
                />
                <input
                    type="text"
                    value={new_desc}
                    onChange={(e) => setNewDesc(e.target.value)}
                    placeholder="Description (optional)"
                    className="h-9 px-3 rounded-md border bg-background text-sm flex-1 min-w-[160px]"
                />
                <Button type="submit" disabled={!new_name.trim()}>
                    <FaPlus /> Create Dataset
                </Button>
            </form>

            {/* Dataset chips */}
            <div className="flex flex-wrap items-center gap-2">
                {datasets && datasets.length > 0 ? (
                    datasets.map((ds) => {
                        const count = sampleCountByDataset[ds.id] ?? 0;
                        const active = ds.id === selected_dataset_id;
                        return (
                            <Button
                                key={ds.id}
                                type="button"
                                variant={active ? "default" : "outline"}
                                size="sm"
                                onClick={() => setSelectedDatasetId(ds.id)}
                                className="gap-2"
                            >
                                <span>{ds.name}</span>
                                <span className="text-xs opacity-75">({count})</span>
                            </Button>
                        );
                    })
                ) : (
                    <span className="text-sm text-muted-foreground">
                        No datasets yet. Create one above or annotate a snapshot in Frames.
                    </span>
                )}
            </div>

            {activeDataset ? (
                <>
                    <Separator />
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-col">
                            <span className="font-semibold text-base">
                                {activeDataset.name}
                            </span>
                            <span className="text-xs text-muted-foreground">
                                {activeDataset.description || "No description"} •{" "}
                                {selectedSamples.length} annotated sample(s)
                            </span>
                        </div>

                        <div className="flex items-center gap-2">
                            {onTrainDataset ? (
                                <Button
                                    type="button"
                                    size="sm"
                                    className="bg-green-700 text-white hover:bg-green-600"
                                    disabled={selectedSamples.length === 0}
                                    onClick={() => onTrainDataset(activeDataset.id)}
                                >
                                    <FaPlay /> Train a Model
                                </Button>
                            ) : null}
                            <Button
                                type="button"
                                size="sm"
                                variant="outline"
                                onClick={() =>
                                    handleDeleteDataset(
                                        activeDataset.id,
                                        activeDataset.name
                                    )
                                }
                            >
                                <MdDeleteOutline /> Delete Dataset
                            </Button>
                        </div>
                    </div>

                    <ScrollArea className="flex-1 min-h-0">
                        {selectedSamples.length > 0 ? (
                            <div className="grid grid-cols-1 @md:grid-cols-2 gap-4 pr-3">
                                {selectedSamples.map((sample) => {
                                    const urls = sample_urls[sample.id];
                                    const pos = sample.points.filter(
                                        (p) => p.type === "positive"
                                    ).length;
                                    const neg = sample.points.filter(
                                        (p) => p.type === "negative"
                                    ).length;

                                    return (
                                        <div
                                            key={sample.id}
                                            className="border rounded-lg overflow-hidden bg-card flex flex-col"
                                        >
                                            <div
                                                className="grid grid-cols-2 gap-1 bg-black p-1 cursor-pointer"
                                                onClick={() => openEditSample(sample)}
                                                title="Click to inspect or refine annotation"
                                            >
                                                {urls ? (
                                                    <>
                                                        <img
                                                            src={urls.image}
                                                            alt="Snapshot"
                                                            className="w-full h-28 object-cover rounded-sm"
                                                        />
                                                        <img
                                                            src={urls.mask}
                                                            alt="Mask"
                                                            className="w-full h-28 object-cover rounded-sm"
                                                        />
                                                    </>
                                                ) : null}
                                            </div>
                                            <div className="p-2.5 flex items-center justify-between gap-2 text-xs">
                                                <div className="flex flex-col min-w-0">
                                                    <span className="font-medium truncate">
                                                        {sample.sensor.device_name}
                                                    </span>
                                                    <span className="text-muted-foreground">
                                                        +{pos}/-{neg} pts •{" "}
                                                        {(sample.coverage_ratio * 100).toFixed(1)}%
                                                        mask
                                                    </span>
                                                    <span className="text-muted-foreground/70">
                                                        {new Date(sample.timestamp).toLocaleString()}
                                                    </span>
                                                </div>
                                                <Button
                                                    type="button"
                                                    variant="ghost"
                                                    size="icon"
                                                    onClick={() =>
                                                        ssdb.annotations.delete(sample.id)
                                                    }
                                                    title="Remove sample from dataset"
                                                >
                                                    <MdDeleteOutline className="size-4" />
                                                </Button>
                                            </div>
                                        </div>
                                    );
                                })}
                            </div>
                        ) : (
                            <div className="flex items-center justify-center h-40 text-sm text-muted-foreground">
                                This dataset is empty. Go to Frames, annotate a snapshot, and save it here.
                            </div>
                        )}
                    </ScrollArea>
                </>
            ) : null}

            <Dialog
                open={editing_sample !== null}
                onOpenChange={(open) => !open && closeEditDialog()}
            >
                <DialogContent className="w-[92vw] h-full max-h-[92vh] max-w-none sm:max-w-none flex flex-col">
                    <DialogHeader>
                        <DialogTitle>Edit Annotated Sample</DialogTitle>
                        <DialogDescription>
                            Refine points, regenerate the mask, and update this sample in the dataset.
                        </DialogDescription>
                    </DialogHeader>

                    <div className="w-full flex-1 min-h-0">
                        {edit_image_url ? (
                            <AnnotationPanel
                                image_url={edit_image_url}
                                points={edit_points}
                                onPointsChange={setEditPoints}
                                mask_url={edit_mask_url}
                            />
                        ) : null}
                    </div>

                    <DialogFooter className="gap-2">
                        <DialogClose
                            render={
                                <Button variant="outline" onClick={closeEditDialog}>
                                    Cancel
                                </Button>
                            }
                        />
                        <Button
                            type="button"
                            onClick={handleRefineMask}
                            disabled={is_refining || edit_points.length === 0}
                        >
                            <FaMagic /> {is_refining ? "Refining..." : "Regenerate Mask"}
                        </Button>
                        <Button
                            type="button"
                            className="bg-green-700 text-white hover:bg-green-600"
                            onClick={handleSaveEditedSample}
                            disabled={!edit_mask_blob || is_refining}
                        >
                            <FaSave /> Save Changes
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    );
}
