import axios from "axios";
import { useEffect, useRef, useState } from "react";
import { useLiveQuery } from "dexie-react-hooks";

import { api, getBackendWsUrl } from "@/lib/api";
import { base64ToBlob, ssdb } from "@/lib/db";
import type {
    AppActions,
    ModelPredictionResponse,
    SegmentationModelResponse,
    TrainingJobResponse,
} from "@/lib/defs";

import { Button } from "@/components/ui/button";
import { Progress, ProgressLabel, ProgressValue } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
    Select,
    SelectContent,
    SelectGroup,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";

import { FaCircle, FaPlay, FaPlus, FaStop, FaSync, FaVial } from "react-icons/fa";
import { MdDeleteOutline } from "react-icons/md";

interface ModelsPanelProps {
    appActions: AppActions;
    preselectedDatasetId?: string | null;
}

export default function ModelsPanel({
    appActions,
    preselectedDatasetId = null,
}: ModelsPanelProps) {
    const datasets = useLiveQuery(() =>
        ssdb.datasets.orderBy("updated_at").reverse().toArray()
    );
    const allAnnotations = useLiveQuery(() => ssdb.annotations.toArray());
    const snapshots = useLiveQuery(() =>
        ssdb.snapshots.orderBy("timestamp").reverse().toArray()
    );

    // Backend models state
    const [models, setModels] = useState<SegmentationModelResponse[]>([]);
    const [selected_model_id, setSelectedModelId] = useState<string | null>(null);

    // New UNet creation form
    const [create_open, setCreateOpen] = useState<boolean>(false);
    const [new_name, setNewName] = useState<string>("");
    const [new_desc, setNewDesc] = useState<string>("");
    const [new_base_channels, setNewBaseChannels] = useState<number>(32);
    const [new_input_size, setNewInputSize] = useState<number>(256);

    // Live-training configuration
    const [selected_dataset_id, setSelectedDatasetId] = useState<string | null>(
        preselectedDatasetId
    );
    const [epochs, setEpochs] = useState<number>(10);
    const [batch_size, setBatchSize] = useState<number>(4);
    const [learning_rate, setLearningRate] = useState<number>(0.0003);
    const [val_split, setValSplit] = useState<number>(0.2);
    const [reset_weights, setResetWeights] = useState<boolean>(false);

    // Active training job & WebSocket
    const [active_job, setActiveJob] = useState<TrainingJobResponse | null>(null);
    const jobSocketRef = useRef<WebSocket | null>(null);

    // Quick inference preview
    const [test_snapshot_id, setTestSnapshotId] = useState<string | null>(null);
    const [prediction_mask_url, setPredictionMaskUrl] = useState<string | null>(null);
    const [prediction_snapshot_url, setPredictionSnapshotUrl] = useState<string | null>(null);
    const [prediction_coverage, setPredictionCoverage] = useState<number | null>(null);
    const [is_predicting, setIsPredicting] = useState<boolean>(false);

    useEffect(() => {
        if (preselectedDatasetId) {
            setSelectedDatasetId(preselectedDatasetId);
        }
    }, [preselectedDatasetId]);

    useEffect(() => {
        if (!selected_dataset_id && datasets && datasets.length > 0) {
            setSelectedDatasetId(datasets[0].id);
        }
    }, [datasets, selected_dataset_id]);

    useEffect(() => {
        if (!test_snapshot_id && snapshots && snapshots.length > 0) {
            setTestSnapshotId(snapshots[0].id);
        }
    }, [snapshots, test_snapshot_id]);

    async function loadModels() {
        try {
            const res = await api.get<SegmentationModelResponse[]>("/models");
            setModels(res.data);
            setSelectedModelId((prev) => {
                if (prev && res.data.some((m) => m.id === prev)) return prev;
                return res.data[0]?.id ?? null;
            });
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to fetch backend models."
                );
            } else {
                appActions.pushError("Unexpected error fetching backend models.");
            }
        }
    }

    useEffect(() => {
        loadModels();
        return () => {
            if (jobSocketRef.current && jobSocketRef.current.readyState < WebSocket.CLOSING) {
                jobSocketRef.current.close();
            }
        };
    }, []);

    // Re-attach to any running job for the selected model
    useEffect(() => {
        setPredictionMaskUrl(null);
        setPredictionSnapshotUrl(null);
        setPredictionCoverage(null);

        if (!selected_model_id) {
            setActiveJob(null);
            return;
        }

        let cancelled = false;
        api.get<TrainingJobResponse[]>("/training/jobs", {
            params: { model_id: selected_model_id },
        })
            .then((res) => {
                if (cancelled) return;
                const latest = res.data[0] ?? null;
                setActiveJob(latest);
                if (
                    latest &&
                    (latest.status === "pending" || latest.status === "running")
                ) {
                    subscribeToJob(latest.job_id);
                }
            })
            .catch(() => {});

        return () => {
            cancelled = true;
        };
    }, [selected_model_id]);

    function subscribeToJob(jobId: string) {
        if (jobSocketRef.current && jobSocketRef.current.readyState < WebSocket.CLOSING) {
            jobSocketRef.current.close();
        }

        const ws = new WebSocket(getBackendWsUrl(`/training/jobs/${jobId}/ws`));
        jobSocketRef.current = ws;

        ws.onmessage = (event) => {
            try {
                const payload = JSON.parse(event.data) as TrainingJobResponse;
                setActiveJob(payload);

                if (
                    payload.status === "completed" ||
                    payload.status === "cancelled" ||
                    payload.status === "failed"
                ) {
                    loadModels();
                    if (payload.status === "completed") {
                        appActions.pushNotification(
                            `Live training completed for "${payload.model_name}".`
                        );
                    } else if (payload.status === "cancelled") {
                        appActions.pushNotification(
                            `Training cancelled for "${payload.model_name}".`
                        );
                    } else if (payload.status === "failed") {
                        appActions.pushError(
                            payload.error ?? `Training failed for "${payload.model_name}".`
                        );
                    }
                }
            } catch {
                // Ignore malformed messages
            }
        };

        ws.onerror = () => {
            appActions.pushError("Lost connection to training progress stream.");
        };
    }

    async function handleCreateModel(e: React.FormEvent) {
        e.preventDefault();
        const clean = new_name.trim();
        if (!clean) return;

        try {
            const res = await api.post<SegmentationModelResponse>("/models", {
                name: clean,
                description: new_desc.trim(),
                architecture: "unet",
                config: {
                    in_channels: 3,
                    out_channels: 1,
                    base_channels: new_base_channels,
                    input_size: new_input_size,
                },
                tags: ["unet", "live-training"],
            });
            setNewName("");
            setNewDesc("");
            setCreateOpen(false);
            await loadModels();
            setSelectedModelId(res.data.id);
            appActions.pushNotification(`U-Net model "${res.data.name}" created.`);
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to create model."
                );
            } else {
                appActions.pushError("Unexpected error creating model.");
            }
        }
    }

    async function handleDeleteModel(model: SegmentationModelResponse) {
        try {
            await api.delete(`/models/${model.id}`);
            appActions.pushNotification(`Model "${model.name}" deleted.`);
            await loadModels();
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to delete model."
                );
            } else {
                appActions.pushError("Unexpected error deleting model.");
            }
        }
    }

    async function handleStartLiveTraining() {
        if (!selected_model_id || !selected_dataset_id) {
            appActions.pushError("Select both a target model and a dataset.");
            return;
        }

        const samples = await ssdb.annotations
            .where("dataset_id")
            .equals(selected_dataset_id)
            .toArray();

        if (samples.length === 0) {
            appActions.pushError(
                "Selected dataset has no annotated images. Annotate snapshots first."
            );
            return;
        }

        const ds = datasets?.find((d) => d.id === selected_dataset_id);
        const formData = new FormData();
        formData.append("model_id", selected_model_id);
        formData.append("epochs", String(epochs));
        formData.append("batch_size", String(batch_size));
        formData.append("learning_rate", String(learning_rate));
        formData.append("val_split", String(val_split));
        formData.append("reset_weights", String(reset_weights));
        if (ds) {
            formData.append("dataset_id", ds.id);
            formData.append("dataset_name", ds.name);
        }

        samples.forEach((sample, idx) => {
            formData.append("images", sample.image, `sample_${idx}.jpg`);
            formData.append("masks", sample.mask, `mask_${idx}.png`);
        });

        try {
            const res = await api.post<TrainingJobResponse>(
                "/training/jobs",
                formData,
                { headers: { "Content-Type": "multipart/form-data" } }
            );
            setActiveJob(res.data);
            subscribeToJob(res.data.job_id);
            await loadModels();
            appActions.pushNotification(
                `Live training started (${samples.length} samples, ${epochs} epochs).`
            );
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to start live training."
                );
            } else {
                appActions.pushError("Unexpected error starting training.");
            }
        }
    }

    async function handleCancelTraining() {
        if (!active_job) return;
        try {
            const res = await api.post<TrainingJobResponse>(
                `/training/jobs/${active_job.job_id}/cancel`
            );
            setActiveJob(res.data);
            appActions.pushNotification("Cancellation requested.");
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Failed to cancel training."
                );
            }
        }
    }

    async function handleTestPrediction() {
        if (!selected_model_id || !test_snapshot_id || !snapshots) return;
        const snap = snapshots.find((s) => s.id === test_snapshot_id);
        if (!snap) return;

        setIsPredicting(true);
        try {
            const formData = new FormData();
            formData.append("image", snap.image, `${snap.id}.jpg`);
            formData.append("threshold", "0.5");

            const res = await api.post<ModelPredictionResponse>(
                `/models/${selected_model_id}/predict`,
                formData,
                { headers: { "Content-Type": "multipart/form-data" } }
            );

            setPredictionSnapshotUrl((prev) => {
                if (prev) URL.revokeObjectURL(prev);
                return URL.createObjectURL(snap.image);
            });
            setPredictionMaskUrl((prev) => {
                if (prev) URL.revokeObjectURL(prev);
                return URL.createObjectURL(base64ToBlob(res.data.mask_base64, "image/png"));
            });
            setPredictionCoverage(res.data.coverage_ratio);
        } catch (error: unknown) {
            if (axios.isAxiosError(error)) {
                appActions.pushError(
                    error.response?.data?.detail ?? "Prediction failed."
                );
            } else {
                appActions.pushError("Unexpected error running model prediction.");
            }
        } finally {
            setIsPredicting(false);
        }
    }

    const selectedModel = models.find((m) => m.id === selected_model_id) ?? null;
    const selectedDataset = datasets?.find((d) => d.id === selected_dataset_id) ?? null;
    const sampleCountByDataset = (allAnnotations ?? []).reduce<Record<string, number>>(
        (acc, a) => {
            acc[a.dataset_id] = (acc[a.dataset_id] ?? 0) + 1;
            return acc;
        },
        {}
    );
    const selectedDatasetCount = selected_dataset_id
        ? (sampleCountByDataset[selected_dataset_id] ?? 0)
        : 0;

    const isJobActive =
        active_job !== null &&
        active_job.model_id === selected_model_id &&
        (active_job.status === "pending" || active_job.status === "running");

    const latestMetrics =
        active_job && active_job.history.length > 0
            ? active_job.history[active_job.history.length - 1]
            : null;

    const progressPercent =
        active_job && active_job.total_epochs > 0
            ? Math.round((active_job.current_epoch / active_job.total_epochs) * 100)
            : 0;

    return (
        <ScrollArea className="h-full w-full">
            <div className="@container flex flex-col gap-5 p-4">
                {/* Top bar */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                        <h2 className="text-lg font-semibold">Backend U-Net Models</h2>
                        <p className="text-xs text-muted-foreground">
                            Create isolated models on the backend and live-train them with frontend datasets while sensors stream.
                        </p>
                    </div>
                    <div className="flex items-center gap-2">
                        <Button variant="outline" size="sm" onClick={loadModels}>
                            <FaSync /> Refresh
                        </Button>
                        <Button
                            size="sm"
                            onClick={() => setCreateOpen((prev) => !prev)}
                        >
                            <FaPlus /> New U-Net Model
                        </Button>
                    </div>
                </div>

                {/* Create model form */}
                {create_open ? (
                    <form
                        onSubmit={handleCreateModel}
                        className="border rounded-lg p-4 bg-muted/20 flex flex-col gap-3"
                    >
                        <span className="font-medium text-sm">
                            Create New Backend U-Net Model
                        </span>
                        <div className="grid grid-cols-1 @md:grid-cols-2 gap-3">
                            <input
                                type="text"
                                value={new_name}
                                onChange={(e) => setNewName(e.target.value)}
                                placeholder="Model name (e.g. Bin-Morning-UNet)"
                                className="h-9 px-3 rounded-md border bg-background text-sm"
                                required
                            />
                            <input
                                type="text"
                                value={new_desc}
                                onChange={(e) => setNewDesc(e.target.value)}
                                placeholder="Description (optional)"
                                className="h-9 px-3 rounded-md border bg-background text-sm"
                            />
                            <label className="flex flex-col gap-1 text-xs">
                                <span className="text-muted-foreground">
                                    Base Channels (16=fast edge, 64=full capacity)
                                </span>
                                <select
                                    value={new_base_channels}
                                    onChange={(e) => setNewBaseChannels(Number(e.target.value))}
                                    className="h-9 px-2 rounded-md border bg-background text-sm"
                                >
                                    <option value={16}>16 (Lightweight / Fast Live-Train)</option>
                                    <option value={32}>32 (Balanced)</option>
                                    <option value={64}>64 (Standard EyeBin U-Net)</option>
                                </select>
                            </label>
                            <label className="flex flex-col gap-1 text-xs">
                                <span className="text-muted-foreground">Input Resolution</span>
                                <select
                                    value={new_input_size}
                                    onChange={(e) => setNewInputSize(Number(e.target.value))}
                                    className="h-9 px-2 rounded-md border bg-background text-sm"
                                >
                                    <option value={128}>128 × 128</option>
                                    <option value={256}>256 × 256</option>
                                    <option value={512}>512 × 512</option>
                                </select>
                            </label>
                        </div>
                        <div className="flex justify-end gap-2">
                            <Button
                                type="button"
                                variant="outline"
                                size="sm"
                                onClick={() => setCreateOpen(false)}
                            >
                                Cancel
                            </Button>
                            <Button type="submit" size="sm" disabled={!new_name.trim()}>
                                Create Model
                            </Button>
                        </div>
                    </form>
                ) : null}

                {/* Models list */}
                <div className="grid grid-cols-1 @md:grid-cols-2 gap-3">
                    {models.length > 0 ? (
                        models.map((model) => {
                            const selected = model.id === selected_model_id;
                            const lastRun =
                                model.training_history[model.training_history.length - 1];
                            return (
                                <div
                                    key={model.id}
                                    onClick={() => setSelectedModelId(model.id)}
                                    className={`border rounded-lg p-3 cursor-pointer transition-colors ${
                                        selected
                                            ? "border-primary bg-primary/5"
                                            : "hover:bg-muted/30"
                                    }`}
                                >
                                    <div className="flex items-start justify-between gap-2">
                                        <div className="min-w-0">
                                            <div className="flex items-center gap-2">
                                                <span className="font-semibold text-sm truncate">
                                                    {model.name}
                                                </span>
                                                <span className="text-[11px] px-1.5 py-0.5 rounded bg-muted">
                                                    v{model.version}
                                                </span>
                                                {model.is_training ? (
                                                    <span className="flex items-center gap-1 text-[11px] text-amber-400">
                                                        <FaCircle className="size-2 animate-pulse" />
                                                        Training
                                                    </span>
                                                ) : null}
                                            </div>
                                            <p className="text-xs text-muted-foreground truncate mt-0.5">
                                                {model.description || "U-Net segmentation model"}
                                            </p>
                                        </div>
                                        <Button
                                            type="button"
                                            variant="ghost"
                                            size="icon"
                                            disabled={model.is_training}
                                            onClick={(e) => {
                                                e.stopPropagation();
                                                handleDeleteModel(model);
                                            }}
                                            title="Delete model"
                                        >
                                            <MdDeleteOutline className="size-4" />
                                        </Button>
                                    </div>
                                    <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-muted-foreground">
                                        <span>
                                            {model.config.input_size}px • ch={model.config.base_channels}
                                        </span>
                                        <span>• {model.training_history.length} run(s)</span>
                                        {lastRun ? (
                                            <span>
                                                • Dice:{" "}
                                                {(
                                                    (lastRun.final_val_dice ??
                                                        lastRun.final_train_dice) * 100
                                                ).toFixed(1)}
                                                %
                                            </span>
                                        ) : null}
                                    </div>
                                </div>
                            );
                        })
                    ) : (
                        <div className="col-span-full border border-dashed rounded-lg p-6 text-center text-sm text-muted-foreground">
                            No backend models created yet. Click &quot;New U-Net Model&quot; to create one.
                        </div>
                    )}
                </div>

                {/* Selected model live-training & inference */}
                {selectedModel ? (
                    <>
                        <Separator />
                        <div className="border rounded-lg p-4 flex flex-col gap-4">
                            <div className="flex items-center justify-between">
                                <div>
                                    <h3 className="font-semibold text-base">
                                        Live Training — {selectedModel.name}
                                    </h3>
                                    <p className="text-xs text-muted-foreground">
                                        Trains asynchronously on the backend while active camera streams keep running.
                                    </p>
                                </div>
                            </div>

                            <div className="grid grid-cols-1 @md:grid-cols-2 gap-3">
                                <div className="flex flex-col gap-1">
                                    <span className="text-xs text-muted-foreground">
                                        Frontend Dataset ({selectedDatasetCount} samples)
                                    </span>
                                    <Select
                                        value={selected_dataset_id}
                                        onValueChange={setSelectedDatasetId}
                                    >
                                        <SelectTrigger className="w-full">
                                            <SelectValue placeholder="Select Dataset">
                                                {selectedDataset
                                                    ? `${selectedDataset.name} (${selectedDatasetCount})`
                                                    : undefined}
                                            </SelectValue>
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectGroup>
                                                {datasets?.map((ds) => (
                                                    <SelectItem key={ds.id} value={ds.id}>
                                                        {ds.name} ({sampleCountByDataset[ds.id] ?? 0})
                                                    </SelectItem>
                                                ))}
                                            </SelectGroup>
                                        </SelectContent>
                                    </Select>
                                </div>

                                <div className="grid grid-cols-2 gap-2">
                                    <label className="flex flex-col gap-1 text-xs">
                                        <span className="text-muted-foreground">Epochs</span>
                                        <input
                                            type="number"
                                            min={1}
                                            max={500}
                                            value={epochs}
                                            onChange={(e) => setEpochs(Number(e.target.value))}
                                            className="h-9 px-2 rounded-md border bg-background text-sm"
                                        />
                                    </label>
                                    <label className="flex flex-col gap-1 text-xs">
                                        <span className="text-muted-foreground">Batch Size</span>
                                        <input
                                            type="number"
                                            min={1}
                                            max={64}
                                            value={batch_size}
                                            onChange={(e) => setBatchSize(Number(e.target.value))}
                                            className="h-9 px-2 rounded-md border bg-background text-sm"
                                        />
                                    </label>
                                </div>

                                <div className="grid grid-cols-2 gap-2">
                                    <label className="flex flex-col gap-1 text-xs">
                                        <span className="text-muted-foreground">Learning Rate</span>
                                        <input
                                            type="number"
                                            step={0.0001}
                                            min={0.00001}
                                            max={0.1}
                                            value={learning_rate}
                                            onChange={(e) =>
                                                setLearningRate(Number(e.target.value))
                                            }
                                            className="h-9 px-2 rounded-md border bg-background text-sm"
                                        />
                                    </label>
                                    <label className="flex flex-col gap-1 text-xs">
                                        <span className="text-muted-foreground">Val Split</span>
                                        <input
                                            type="number"
                                            step={0.05}
                                            min={0}
                                            max={0.8}
                                            value={val_split}
                                            onChange={(e) => setValSplit(Number(e.target.value))}
                                            className="h-9 px-2 rounded-md border bg-background text-sm"
                                        />
                                    </label>
                                </div>

                                <label className="flex items-center gap-2 text-xs self-end pb-2 cursor-pointer">
                                    <input
                                        type="checkbox"
                                        checked={reset_weights}
                                        onChange={(e) => setResetWeights(e.target.checked)}
                                    />
                                    <span>
                                        Reset weights (train from scratch instead of continuing live weights)
                                    </span>
                                </label>
                            </div>

                            <div className="flex items-center gap-2">
                                {!isJobActive ? (
                                    <Button
                                        type="button"
                                        className="bg-green-700 text-white hover:bg-green-600"
                                        onClick={handleStartLiveTraining}
                                        disabled={!selected_dataset_id || selectedDatasetCount === 0}
                                    >
                                        <FaPlay /> Start Live Training
                                    </Button>
                                ) : (
                                    <Button
                                        type="button"
                                        variant="destructive"
                                        onClick={handleCancelTraining}
                                    >
                                        <FaStop /> Cancel Training
                                    </Button>
                                )}
                            </div>

                            {/* Live Job Progress */}
                            {active_job && active_job.model_id === selectedModel.id ? (
                                <div className="border rounded-md p-3 bg-muted/20 flex flex-col gap-2">
                                    <div className="flex items-center justify-between text-xs">
                                        <span className="font-medium uppercase">
                                            Status: {active_job.status}
                                            {active_job.dataset_name
                                                ? ` (${active_job.dataset_name})`
                                                : ""}
                                        </span>
                                        <span>
                                            Epoch {active_job.current_epoch} /{" "}
                                            {active_job.total_epochs}
                                        </span>
                                    </div>
                                    <Progress value={progressPercent} className="w-full">
                                        <ProgressLabel>
                                            {latestMetrics
                                                ? `Loss: ${latestMetrics.train_loss.toFixed(4)} • Train Dice: ${(latestMetrics.train_dice * 100).toFixed(1)}%${
                                                      latestMetrics.val_dice !== null
                                                          ? ` • Val Dice: ${(latestMetrics.val_dice * 100).toFixed(1)}%`
                                                          : ""
                                                  }`
                                                : "Preparing tensors..."}
                                        </ProgressLabel>
                                        <ProgressValue />
                                    </Progress>
                                    {active_job.error ? (
                                        <span className="text-xs text-red-400">
                                            {active_job.error}
                                        </span>
                                    ) : null}
                                </div>
                            ) : null}

                            {/* Training history */}
                            {selectedModel.training_history.length > 0 ? (
                                <div className="flex flex-col gap-2">
                                    <span className="text-xs font-medium text-muted-foreground">
                                        Training History
                                    </span>
                                    <div className="flex flex-col gap-1.5 max-h-36 overflow-y-auto text-xs">
                                        {[...selectedModel.training_history]
                                            .reverse()
                                            .map((run) => (
                                                <div
                                                    key={run.job_id}
                                                    className="flex flex-wrap justify-between gap-2 border rounded px-2.5 py-1.5 bg-background/60"
                                                >
                                                    <span>
                                                        {run.dataset_name || "Ad-hoc"} •{" "}
                                                        {run.sample_count} samples • {run.epochs} ep
                                                    </span>
                                                    <span className="text-muted-foreground">
                                                        Loss {run.final_train_loss.toFixed(3)} • Dice{" "}
                                                        {(
                                                            (run.final_val_dice ??
                                                                run.final_train_dice) * 100
                                                        ).toFixed(1)}
                                                        %
                                                    </span>
                                                </div>
                                            ))}
                                    </div>
                                </div>
                            ) : null}
                        </div>

                        {/* Quick Inference Preview */}
                        <div className="border rounded-lg p-4 flex flex-col gap-3">
                            <span className="font-semibold text-sm">
                                Test Model Inference on Snapshot
                            </span>
                            <div className="flex flex-wrap items-center gap-2">
                                <Select
                                    value={test_snapshot_id}
                                    onValueChange={setTestSnapshotId}
                                >
                                    <SelectTrigger className="flex-1 min-w-[200px]">
                                        <SelectValue placeholder="Select Snapshot">
                                            {snapshots?.find((s) => s.id === test_snapshot_id)
                                                ? `${snapshots.find((s) => s.id === test_snapshot_id)?.sensor.device_name} — ${new Date(
                                                      snapshots.find((s) => s.id === test_snapshot_id)!.timestamp
                                                  ).toLocaleTimeString()}`
                                                : undefined}
                                        </SelectValue>
                                    </SelectTrigger>
                                    <SelectContent>
                                        <SelectGroup>
                                            {snapshots?.map((snap) => (
                                                <SelectItem key={snap.id} value={snap.id}>
                                                    {snap.sensor.device_name} —{" "}
                                                    {new Date(snap.timestamp).toLocaleTimeString()}
                                                </SelectItem>
                                            ))}
                                        </SelectGroup>
                                    </SelectContent>
                                </Select>
                                <Button
                                    type="button"
                                    variant="outline"
                                    onClick={handleTestPrediction}
                                    disabled={!test_snapshot_id || is_predicting}
                                >
                                    <FaVial />{" "}
                                    {is_predicting ? "Running..." : "Run Prediction"}
                                </Button>
                            </div>

                            {prediction_snapshot_url && prediction_mask_url ? (
                                <div className="flex flex-col gap-2">
                                    <div className="grid grid-cols-2 gap-2 bg-black p-2 rounded-md">
                                        <img
                                            src={prediction_snapshot_url}
                                            alt="Input Snapshot"
                                            className="w-full h-36 object-contain"
                                        />
                                        <img
                                            src={prediction_mask_url}
                                            alt="Predicted Mask"
                                            className="w-full h-36 object-contain"
                                        />
                                    </div>
                                    {prediction_coverage !== null ? (
                                        <span className="text-xs text-muted-foreground">
                                            Predicted foreground coverage:{" "}
                                            <strong>
                                                {(prediction_coverage * 100).toFixed(1)}%
                                            </strong>
                                        </span>
                                    ) : null}
                                </div>
                            ) : null}
                        </div>
                    </>
                ) : null}
            </div>
        </ScrollArea>
    );
}
